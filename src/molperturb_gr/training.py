"""Three-stage training routine matching the reference notebook."""
import copy
import numpy as np
import torch
import torch.nn.functional as F
from .model import ResidualHybridModel
from .losses import hybrid_loss
from .metrics import compute_metrics
# ============================================================
# 5. 三阶段训练主函数 (Fold)
# ============================================================
def train_one_fold(train_loader, val_loader, val_gpre, val_delta, smiles_encoder, gene_dim, mol_dim, device, ckpt_path, config):
    model = ResidualHybridModel(
        smiles_encoder=smiles_encoder,
        gene_dim=gene_dim,
        mol_dim=mol_dim,
        hidden_dim=config.hidden_dim,
        residual_scale=config.residual_scale
    ).to(device)

    # 阶段 1: Train Backbone
    print("  [Stage 1] Training Backbone...")
    optimizer_bb = torch.optim.AdamW(model.backbone.parameters(), lr=1e-3, weight_decay=1e-4)

    for epoch in range(1, config.backbone_epochs + 1):
        model.train()
        for gpre, smiles_tensor, delta in train_loader:
            gpre, smiles_tensor, delta = gpre.to(device), smiles_tensor.to(device), delta.to(device)
            optimizer_bb.zero_grad()
            mol_emb = model.smiles_encoder(smiles_tensor)
            x = torch.cat([gpre, mol_emb], dim=-1)
            pred = model.backbone(x)
            loss = F.mse_loss(pred, delta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.backbone.parameters(), 1.0)
            optimizer_bb.step()

    reference_backbone = copy.deepcopy(model.backbone).to(device)
    for p in reference_backbone.parameters():
        p.requires_grad = False
    reference_backbone.eval()

    # 阶段 2: Train Experts + Gates
    print("  [Stage 2] Freeze Backbone, training Experts + Gates...")
    for p in model.backbone.parameters():
        p.requires_grad = False

    expert_params = (
        list(model.drug_expert.parameters()) +
        list(model.context_expert.parameters()) +
        list(model.gate_module.parameters())
    )
    optimizer_exp = torch.optim.AdamW(expert_params, lr=1e-3, weight_decay=1e-4)

    for epoch in range(1, config.expert_epochs + 1):
        model.train()
        for gpre, smiles_tensor, delta in train_loader:
            gpre, smiles_tensor, delta = gpre.to(device), smiles_tensor.to(device), delta.to(device)
            with torch.no_grad():
                mol_emb = model.smiles_encoder(smiles_tensor)
                x = torch.cat([gpre, mol_emb], dim=-1)
                delta_base = reference_backbone(x)
            
            residual_target = (delta - delta_base) / model.residual_scale
            optimizer_exp.zero_grad()
            
            out = model(gpre, smiles_tensor, return_components=True)
            loss = F.smooth_l1_loss(out["residual"], residual_target, beta=0.2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(expert_params, 1.0)
            optimizer_exp.step()

    # 阶段 3: Joint Fine-tuning
    print("  [Stage 3] Joint fine-tuning...")
    for p in model.backbone.parameters():
        p.requires_grad = True

    optimizer_joint = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 1e-4},
        {"params": expert_params, "lr": 3e-4}
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_joint, T_max=config.finetune_epochs, eta_min=1e-5)

    best_pcc = -np.inf
    best_state = None
    no_improve = 0

    for epoch in range(1, config.finetune_epochs + 1):
        model.train()
        for gpre, smiles_tensor, delta in train_loader:
            gpre, smiles_tensor, delta = gpre.to(device), smiles_tensor.to(device), delta.to(device)
            optimizer_joint.zero_grad()

            out = model(gpre, smiles_tensor, return_components=True)
            with torch.no_grad():
                mol_emb = model.smiles_encoder(smiles_tensor)
                x = torch.cat([gpre, mol_emb], dim=-1)
                delta_base_ref = reference_backbone(x)

            loss = hybrid_loss(
                pred=out["delta_pred"],
                target=delta,
                delta_base_current=out["delta_base"],
                delta_base_ref=delta_base_ref
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer_joint.step()

        scheduler.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for gpre, smiles_tensor, _ in val_loader:
                gpre, smiles_tensor = gpre.to(device), smiles_tensor.to(device)
                out = model(gpre, smiles_tensor)
                preds.append(out.cpu().numpy())

        preds = np.vstack(preds)
        metrics = compute_metrics(val_gpre, val_delta, preds)

        current_pcc = metrics["All_Δ_PCC"]
        print(f"    Epoch {epoch:02d} | All PCC={metrics['All_Δ_PCC']:.4f} | Top50 PCC={metrics['Top50_Δ_PCC']:.4f}")

        if current_pcc > best_pcc:
            best_pcc = current_pcc
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= config.patience:
            print(f"    Early stopping at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    torch.save(model.state_dict(), ckpt_path)
    print(f"  ✅ 模型权重已成功保存至: {ckpt_path}")
    return model
