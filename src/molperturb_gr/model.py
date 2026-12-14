"""MolPerturb-GR gated residual hybrid model."""
import torch
import torch.nn as nn
import torch.nn.functional as F
# ============================================================
# 3. Model Architecture (Gated Residual Hybrid Model with SMILES Encoder)
# ============================================================
class Backbone(nn.Module):
    def __init__(self, in_dim, gene_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, gene_dim)
        )

    def forward(self, x):
        return self.net(x)

class Expert(nn.Module):
    def __init__(self, in_dim, gene_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, gene_dim)
        )

    def forward(self, x):
        return self.net(x)

class GeneWiseDualGate(nn.Module):
    def __init__(self, in_dim, gene_dim, hidden_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
        )
        self.gate_drug = nn.Linear(hidden_dim, gene_dim)
        self.gate_context = nn.Linear(hidden_dim, gene_dim)

    def forward(self, x):
        h = self.mlp(x)
        g_drug = torch.sigmoid(self.gate_drug(h))
        g_context = torch.sigmoid(self.gate_context(h))
        return g_drug, g_context

class ResidualHybridModel(nn.Module):
    def __init__(self, smiles_encoder, gene_dim, mol_dim, hidden_dim=256, residual_scale=0.2):
        super().__init__()
        self.smiles_encoder = smiles_encoder
        self.gene_dim = gene_dim
        self.mol_dim = mol_dim
        self.residual_scale = residual_scale

        self.backbone = Backbone(gene_dim + mol_dim, gene_dim, hidden_dim)
        self.drug_expert = Expert(mol_dim, gene_dim, hidden_dim)
        self.context_expert = Expert(gene_dim, gene_dim, hidden_dim)
        self.gate_module = GeneWiseDualGate(gene_dim + mol_dim, gene_dim, hidden_dim)

    def forward(self, gpre, smiles_tensor, return_components=False):
        # 实时通过预训练编码器获得分子 2048 维稠密嵌入
        mol_emb = self.smiles_encoder(smiles_tensor)
        x_concat = torch.cat([gpre, mol_emb], dim=-1)
        
        delta_base = self.backbone(x_concat)
        delta_drug = self.drug_expert(mol_emb)
        delta_context = self.context_expert(gpre)
        
        g_drug, g_context = self.gate_module(x_concat)
        
        residual = g_drug * delta_drug + g_context * delta_context
        delta_pred = delta_base + self.residual_scale * residual

        if return_components:
            return {
                "delta_pred": delta_pred,
                "delta_base": delta_base,
                "residual": residual,
                "delta_drug": delta_drug,
                "delta_context": delta_context,
                "gate_drug": g_drug,
                "gate_context": g_context
            }
        return delta_pred
