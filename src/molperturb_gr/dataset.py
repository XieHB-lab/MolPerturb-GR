"""Pair dataset and pair-file parsing."""
import numpy as np
import torch
from torch.utils.data import Dataset
from .encoder import smiles_to_tensor
# ============================================================
# 2. Dataset & 精确解析加载 pairs_fold*.pkl (集成实时 SMILES 向量化)
# ============================================================
class PairDataset(Dataset):
    def __init__(self, gpre, smiles_list, delta, vocab):
        self.gpre = torch.tensor(gpre, dtype=torch.float32)
        self.delta = torch.tensor(delta, dtype=torch.float32)
        
        # 预先将 SMILES 转换为 Tensor 矩阵
        smiles_tensors = [smiles_to_tensor(s, vocab) for s in smiles_list]
        self.smiles_tensors = torch.stack(smiles_tensors)

    def __len__(self):
        return len(self.delta)

    def __getitem__(self, idx):
        return self.gpre[idx], self.smiles_tensors[idx], self.delta[idx]

def extract_pairs_from_list(pair_list, mol_to_smiles_dict):
    """提取单组 pairs 并匹配 SMILES 字符串"""
    gpre_list, smiles_list, delta_list = [], [], []
    
    for p in pair_list:
        if not isinstance(p, dict):
            continue
        mol_id = str(p.get("Molecule_id", "")).strip()
        sm = mol_to_smiles_dict.get(mol_id, mol_to_smiles_dict.get(mol_id.upper(), None))
        
        if sm is not None and "G_pre" in p and "Δ" in p:
            gpre_list.append(p["G_pre"])
            smiles_list.append(sm)
            delta_list.append(p["Δ"])

    if len(delta_list) == 0:
        return np.empty((0, 0), dtype=np.float32), [], np.empty((0, 0), dtype=np.float32)

    return (
        np.array(gpre_list, dtype=np.float32),
        smiles_list,
        np.array(delta_list, dtype=np.float32)
    )
