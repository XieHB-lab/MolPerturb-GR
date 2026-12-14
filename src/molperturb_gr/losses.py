"""Loss functions used in the reference notebook."""
import torch
import torch.nn.functional as F
# ============================================================
# 4. Loss & Evaluation Metrics (包含全量 9 大指标)
# ============================================================
def differentiable_cosine_similarity(p, t, dim=-1, eps=1e-8):
    p_centered = p - p.mean(dim=dim, keepdim=True)
    t_centered = t - t.mean(dim=dim, keepdim=True)
    p_norm = torch.sqrt(torch.sum(p_centered ** 2, dim=dim, keepdim=True) + eps)
    t_norm = torch.sqrt(torch.sum(t_centered ** 2, dim=dim, keepdim=True) + eps)
    return torch.mean(torch.sum((p_centered / p_norm) * (t_centered / t_norm), dim=dim))

def hybrid_loss(pred, target, delta_base_current, delta_base_ref, w_huber=1.0, w_dir=0.2, w_top50=0.3, w_top20=0.3, w_anchor=0.5):
    loss_huber = F.smooth_l1_loss(pred, target, beta=0.2)
    loss_global_dir = 1.0 - differentiable_cosine_similarity(pred, target, dim=-1)
    
    abs_target = torch.abs(target)
    
    _, top50_idx = torch.topk(abs_target, k=min(50, target.size(-1)), dim=-1)
    pred_top50 = torch.gather(pred, -1, top50_idx)
    target_top50 = torch.gather(target, -1, top50_idx)
    loss_top50_dir = 1.0 - differentiable_cosine_similarity(pred_top50, target_top50, dim=-1)

    _, top20_idx = torch.topk(abs_target, k=min(20, target.size(-1)), dim=-1)
    pred_top20 = torch.gather(pred, -1, top20_idx)
    target_top20 = torch.gather(target, -1, top20_idx)
    loss_top20_dir = 1.0 - differentiable_cosine_similarity(pred_top20, target_top20, dim=-1)

    loss_anchor = F.mse_loss(delta_base_current, delta_base_ref)

    return (
        w_huber * loss_huber +
        w_dir * loss_global_dir +
        w_top50 * loss_top50_dir +
        w_top20 * loss_top20_dir +
        w_anchor * loss_anchor
    )
