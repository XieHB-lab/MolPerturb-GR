"""Prediction from a CSV containing SMILES and the 977 genes in training order."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from .encoder import load_pretrained_encoder, smiles_to_tensor
from .model import ResidualHybridModel

class QueryDataset(Dataset):
    def __init__(self, frame, smiles_col, genes, vocab):
        self.gpre = torch.tensor(frame[genes].to_numpy(dtype=np.float32), dtype=torch.float32)
        self.smiles = torch.stack([smiles_to_tensor(s, vocab) for s in frame[smiles_col].astype(str)])
    def __len__(self): return len(self.gpre)
    def __getitem__(self, i): return self.gpre[i], self.smiles[i]

def predict_csv(input_csv, output_prefix, encoder_checkpoint, model_checkpoint,
                smiles_col="SMILES", gene_order_file=None, batch_size=256, residual_scale=0.7):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame = pd.read_csv(input_csv)
    if smiles_col not in frame: raise ValueError(f"Missing SMILES column: {smiles_col}")
    genes = ([x.strip() for x in open(gene_order_file, encoding="utf-8") if x.strip()]
             if gene_order_file else [c for c in frame.columns if c != smiles_col])
    missing = [g for g in genes if g not in frame]
    if missing: raise ValueError(f"Missing gene columns: {missing[:5]}")
    if len(genes) != 977: raise ValueError(f"Expected 977 genes, got {len(genes)}.")
    encoder, vocab, _ = load_pretrained_encoder(encoder_checkpoint, device)
    model = ResidualHybridModel(encoder, len(genes), 2048, hidden_dim=256,
                                residual_scale=residual_scale).to(device)
    model.load_state_dict(torch.load(model_checkpoint, map_location=device), strict=True)
    model.eval()
    loader = DataLoader(QueryDataset(frame, smiles_col, genes, vocab), batch_size=batch_size, shuffle=False)
    parts = []
    with torch.no_grad():
        for gp, st in loader: parts.append(model(gp.to(device), st.to(device)).cpu().numpy())
    delta = np.vstack(parts)
    gpost = frame[genes].to_numpy(dtype=np.float32) + delta
    ddf = pd.DataFrame(delta, columns=genes); ddf.insert(0, smiles_col, frame[smiles_col].values)
    pdf = pd.DataFrame(gpost, columns=genes); pdf.insert(0, smiles_col, frame[smiles_col].values)
    prefix = str(output_prefix)
    dpath, ppath = prefix + "_predicted_delta.csv", prefix + "_predicted_gpost.csv"
    ddf.to_csv(dpath, index=False); pdf.to_csv(ppath, index=False)
    return dpath, ppath
