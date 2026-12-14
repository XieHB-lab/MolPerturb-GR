"""Character-level SMILES tokenizer and pretrained encoder.

The architecture and tensorization logic match the reference training notebook.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_IDX = 0

def smiles_to_tensor(smiles, vocab, max_len=128):
    idxs = [vocab.get(c, 2) for c in str(smiles)[:max_len]]
    if len(idxs) < max_len:
        idxs += [PAD_IDX] * (max_len - len(idxs))
    return torch.LongTensor(idxs)

class SMILESEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=256, out_dim=2048):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.cnn1 = nn.Conv1d(embed_dim, embed_dim, 3, padding=1)
        self.cnn2 = nn.Conv1d(embed_dim, embed_dim, 3, padding=1)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, out_dim)
        )

    def forward(self, x):
        emb = self.embed(x)
        mask = (x != PAD_IDX).unsqueeze(-1).float()
        emb = emb * mask
        h = emb.transpose(1, 2)
        h = F.relu(self.cnn1(h))
        h = F.relu(self.cnn2(h))
        h = (h * mask.transpose(1, 2)).sum(2) / mask.sum(1).clamp(min=1)
        return F.normalize(self.fc(h), dim=1)

def load_pretrained_encoder(checkpoint_path, device):
    """Load vocab and encoder weights from encoder_pretrain_contrastive.pt."""
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    vocab = ckpt["vocab"]
    encoder = SMILESEncoder(vocab_size=ckpt["vocab_size"], embed_dim=256, out_dim=2048).to(device)
    encoder.load_state_dict(ckpt["encoder_state"])
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    return encoder, vocab, ckpt
