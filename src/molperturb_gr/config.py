"""Defaults matching Structure_Gated_SMILES_20261024 (residual0.7).ipynb."""
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    root: Path = Path(r"E:\diffusion")
    seed: int = 42
    batch_size: int = 128
    backbone_epochs: int = 15
    expert_epochs: int = 15
    finetune_epochs: int = 25
    patience: int = 7
    residual_scale: float = 0.7
    num_workers: int = 0
    hidden_dim: int = 256
    mol_dim: int = 2048
    max_smiles_len: int = 128
    @property
    def validation_dir(self): return self.root / "validation"
    @property
    def save_dir(self): return self.root / "checkpoints_baseline" / "Structure+SMILES"
    @property
    def molecules_path(self):
        p = self.root / "molecules.csv"
        return p if p.exists() else self.validation_dir / "molecules.csv"
    @property
    def encoder_weights(self):
        p = self.root / "encoder_pretrain_contrastive.pt"
        return p if p.exists() else Path("encoder_pretrain_contrastive.pt")
