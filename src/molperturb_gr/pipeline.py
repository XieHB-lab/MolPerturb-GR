"""Five-fold training, global-model training and external validation."""
import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from .config import Config
from .utils import seed_everything, get_device
from .encoder import load_pretrained_encoder
from .dataset import PairDataset, extract_pairs_from_list
from .training import train_one_fold
from .metrics import compute_metrics

META_COLS = ["Sample_id", "Batch_id", "Condition_id", "Replicate_id", "Molecule_id", "Treatment_status"]

def load_molecule_mapping(path):
    mapping = {}
    if path.exists():
        df = pd.read_csv(path)
        id_cols = [c for c in df.columns if any(k in c.lower() for k in ["molecule", "chembl", "id", "compound"])]
        smiles_cols = [c for c in df.columns if "smiles" in c.lower()]
        if id_cols and smiles_cols:
            for mid, sm in zip(df[id_cols[0]], df[smiles_cols[0]]):
                if pd.notna(sm):
                    key, value = str(mid).strip(), str(sm).strip()
                    mapping[mid] = value; mapping[key] = value; mapping[key.upper()] = value
    return mapping

def run_training(config=None, run_global=True, run_external=True):
    config = config or Config()
    config.save_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(config.seed)
    device = get_device()
    print(f"[Device] {device}\n[Output] {config.save_dir}")
    mol_to_smiles = load_molecule_mapping(config.molecules_path)
    if not mol_to_smiles:
        raise FileNotFoundError(f"Could not build molecule-to-SMILES mapping from {config.molecules_path}")
    encoder, vocab, _ = load_pretrained_encoder(config.encoder_weights, device)

    folds_data = []
    for fold in range(5):
        path = config.root / f"pairs_fold{fold}.pkl"
        if not path.exists(): raise FileNotFoundError(path)
        with open(path, "rb") as f: data = pickle.load(f)
        tr = extract_pairs_from_list(data.get("train_pairs", []), mol_to_smiles)
        va = extract_pairs_from_list(data.get("val_pairs", []), mol_to_smiles)
        if len(tr[2]) == 0 or len(va[2]) == 0:
            raise ValueError(f"Fold {fold}: empty matched train/validation set; check molecule IDs.")
        folds_data.append(dict(tr_gpre=tr[0], tr_smiles=tr[1], tr_delta=tr[2],
                               val_gpre=va[0], val_smiles=va[1], val_delta=va[2]))
        print(f"[Fold {fold}] train={len(tr[2]):,}; validation={len(va[2]):,}")

    gene_dim = folds_data[0]["tr_gpre"].shape[1]
    models, metrics_by_fold = [], []
    for i, d in enumerate(folds_data):
        print(f"\n===== Fold {i+1}/5 =====")
        train_ds = PairDataset(d["tr_gpre"], d["tr_smiles"], d["tr_delta"], vocab)
        val_ds = PairDataset(d["val_gpre"], d["val_smiles"], d["val_delta"], vocab)
        train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers)
        val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)
        model = train_one_fold(train_loader, val_loader, d["val_gpre"], d["val_delta"],
                               encoder, gene_dim, config.mol_dim, device,
                               config.save_dir / f"best_GatedResidual_fold{i}.pt", config)
        models.append(model)
        model.eval(); preds = []
        with torch.no_grad():
            for gp, st, _ in val_loader:
                preds.append(model(gp.to(device), st.to(device)).cpu().numpy())
        metrics_by_fold.append(compute_metrics(d["val_gpre"], d["val_delta"], np.vstack(preds)))

    keys = ["Top20_Δ_PCC", "Top50_Δ_PCC", "All_Δ_PCC", "Recall@50", "Direction@50",
            "Δ_MSE", "Δ_RMSE", "Gpost_MSE", "Gpost_PCC"]
    summary = []
    print("\n===== Five-fold CV summary (mean ± SD) =====")
    for k in keys:
        vals = [m[k] for m in metrics_by_fold]
        summary.append({"metric": k, "mean": float(np.mean(vals)), "sd": float(np.std(vals))})
        print(f"{k:15s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")
    pd.DataFrame(summary).to_csv(config.save_dir / "fivefold_cv_summary.csv", index=False)

    if run_global:
        print("\n===== Global model on all available pairs =====")
        all_gpre = np.vstack([np.vstack([d["tr_gpre"], d["val_gpre"]]) for d in folds_data])
        all_smiles = [s for d in folds_data for s in d["tr_smiles"]] + [s for d in folds_data for s in d["val_smiles"]]
        all_delta = np.vstack([np.vstack([d["tr_delta"], d["val_delta"]]) for d in folds_data])
        ds = PairDataset(all_gpre, all_smiles, all_delta, vocab)
        loader = DataLoader(ds, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers)
        gm = train_one_fold(loader, loader, all_gpre, all_delta, encoder, gene_dim, config.mol_dim,
                            device, config.save_dir / "best_GatedResidual_GLOBAL.pt", config)
        gm.eval(); pp = []
        with torch.no_grad():
            for gp, st, _ in DataLoader(ds, batch_size=config.batch_size, shuffle=False):
                pp.append(gm(gp.to(device), st.to(device)).cpu().numpy())
        gm_metrics = compute_metrics(all_gpre, all_delta, np.vstack(pp))
        pd.DataFrame([{"metric": k, "value": v} for k, v in gm_metrics.items()]).to_csv(
            config.save_dir / "global_in_sample_metrics.csv", index=False)
        print("[Note] Global metrics are in-sample, not independent validation.")

    if run_external:
        evaluate_external(config, mol_to_smiles, models, vocab, device)
    return models, metrics_by_fold

def evaluate_external(config, mol_to_smiles, models, vocab, device):
    vdir = config.validation_dir
    if not vdir.exists():
        print(f"[Warning] Validation directory not found: {vdir}"); return
    all_results = []
    for post_path in sorted(vdir.glob("*-expression-post.csv")):
        cell = post_path.name.replace("-expression-post.csv", "")
        pre_path = vdir / f"{cell}-expression-pre.csv"
        if not pre_path.exists(): continue
        post, pre = pd.read_csv(post_path), pd.read_csv(pre_path)
        genes = [c for c in post.columns if c not in META_COLS]
        control = pre["Treatment_status"].astype(str).str.lower().str.contains("control|dmso|vehicle", na=False)
        gpre_cell = (pre.loc[control, genes] if control.sum() else pre[genes]).values.astype(np.float32).mean(0)
        ypost = post[genes].values.astype(np.float32)
        gpre_rows, smiles_rows, delta_rows, kept = [], [], [], []
        missing = 0
        for row, mid in enumerate(post["Molecule_id"].astype(str)):
            sm = mol_to_smiles.get(mid.strip(), mol_to_smiles.get(mid.strip().upper()))
            if sm is None: missing += 1; continue
            gpre_rows.append(gpre_cell); smiles_rows.append(sm); delta_rows.append(ypost[row] - gpre_cell); kept.append(row)
        if not delta_rows: continue
        gp = np.asarray(gpre_rows, np.float32); dt = np.asarray(delta_rows, np.float32)
        ds = PairDataset(gp, smiles_rows, dt, vocab)
        loader = DataLoader(ds, batch_size=config.batch_size, shuffle=False)
        fold_preds = []
        for model in models:
            model.eval(); batches = []
            with torch.no_grad():
                for x, st, _ in loader: batches.append(model(x.to(device), st.to(device)).cpu().numpy())
            fold_preds.append(np.vstack(batches))
        dp = np.mean(fold_preds, axis=0)
        m = compute_metrics(gp, dt, dp)
        print(f"\n[{cell}] matched={len(dt)}; unmatched={missing}")
        for k, v in m.items(): print(f"{k:15s}: {v:.4f}")
        all_results.append({"cell_line": cell, "matched_samples": len(dt), "unmatched_samples": missing, **m})
        if cell.upper() == "JURKAT":
            out = post.copy()
            pred_post = gp + dp
            for j, gene in enumerate(genes): out.loc[kept, gene] = pred_post[:, j]
            out.to_csv(config.save_dir / "JURKAT-expression-post-predict.csv", index=False)
    if all_results:
        pd.DataFrame(all_results).to_csv(config.save_dir / "external_cell_line_metrics.csv", index=False)
