"""Debiasing (AQF) and contrastive learning (notebook cell 11).

B2 fixed (T5). Faithful port otherwise: bugs still present —
  B3: alpha_pos is computed but unused, and alpha_neg also covers the positive pair
      on the diagonal of alpha_mat[:B, B:] (fixed in T6);
  S1: goaa() runs model.trm without a padding mask (fixed in T7).
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from simdcl.models import last_nonzero


def adaptive_phi(sims: Tensor, base_phi: float, quantile: float) -> float:
    """Per-batch quantile threshold; falls back to base_phi when empty or not finite."""
    if sims.numel() == 0:
        return base_phi
    try:
        phi = torch.quantile(sims.detach(), quantile).item()
        if not np.isfinite(phi):
            return base_phi
        return float(phi)
    except Exception:
        return base_phi


def object_filtering(orig: Tensor, aug: Tensor, phi: float, adaptive: bool,
                     quantile: float) -> tuple[Tensor, Tensor, float]:
    """= object_filtering_pos_neg. Returns (alpha_pos, alpha_neg, threshold)."""
    o = F.normalize(orig, dim=1)
    a = F.normalize(aug, dim=1)
    sim_matrix = torch.mm(a, o.t())  # [B_aug, B_orig]
    avg_sim = sim_matrix.mean(dim=1)  # [B_aug]
    thr = adaptive_phi(avg_sim, base_phi=phi, quantile=quantile) if adaptive else phi
    alpha_pos = (avg_sim >= thr).float()
    alpha_neg = (avg_sim < thr).float()
    return alpha_pos, alpha_neg, float(thr)


def projected_adv_update(opt_emb: Tensor, grad: Tensor, base_emb: Tensor,
                         lr: float, eps: float) -> Tensor:
    """Projected gradient step on the L2 ball of radius eps around base_emb."""
    grad_view = grad.view(grad.size(0), -1)
    grad_norm = torch.norm(grad_view, p=2, dim=1).view(-1, 1, 1).clamp(min=1e-8)
    step = (grad / grad_norm) * lr
    updated = opt_emb + step
    delta = updated - base_emb
    delta_view = delta.view(delta.size(0), -1)
    delta_norm = torch.norm(delta_view, p=2, dim=1).view(-1, 1, 1).clamp(min=1e-8)
    factor = torch.clamp(eps / delta_norm, max=1.0)
    projected = base_emb + delta * factor
    return projected.detach().requires_grad_(True)


def goaa(model, original_seq: Tensor, augmented_seq: Tensor,
         steps: int, lr: float, eps: float) -> Tensor:
    """= gradient_optimization_embedding (GOAA). Runs in eval mode and restores the caller's
    mode afterwards, also on error (B2). Legacy: S1 present."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            base_emb = model.item_emb(augmented_seq)  # start point
            original_repr = model.forward_trm(original_seq)  # anchor
        optimized = base_emb.clone().detach().requires_grad_(True)
        B, L, _ = optimized.shape
        pos_ids = torch.arange(L, device=optimized.device).unsqueeze(0).expand(B, -1)
        for _ in range(steps):
            x_opt = optimized + model.pos_emb(pos_ids)
            x_opt = model.dropout(x_opt)
            hidden = model.trm(x_opt)
            opt_repr = last_nonzero(hidden, augmented_seq)
            loss = -F.cosine_similarity(original_repr, opt_repr, dim=1).mean()  # cosine ascent
            grad = torch.autograd.grad(loss, optimized, retain_graph=False)[0]
            optimized = projected_adv_update(optimized, grad, base_emb, lr=lr, eps=eps)
        return optimized.detach()
    finally:
        model.train(was_training)


def debiased_info_nce(z_i: Tensor, z_j: Tensor, tau: float,
                      alpha_pos=None, alpha_neg=None,
                      alpha_pos2=None, alpha_neg2=None) -> Tensor:
    """= debiased_contrastive_loss_2b (SimCLR 2B InfoNCE with per-anchor alpha). Legacy: B3 present."""
    B = z_i.size(0)
    z = torch.cat([z_i, z_j], dim=0)  # [2B, D]
    z = F.normalize(z, dim=1)
    sim = torch.mm(z, z.t())  # [2B, 2B]
    logits = sim / tau
    mask = torch.eye(2 * B, device=z.device, dtype=torch.bool)
    logits = logits.masked_fill(mask, -1e4)

    pos_scores = torch.sum(z[:B] * z[B:], dim=-1)  # [B]
    pos_scores = torch.cat([pos_scores, pos_scores], dim=0)  # [2B]
    pos_exp = torch.exp(pos_scores / tau).clamp_min(1e-12)

    alpha_mat = torch.ones((2 * B, 2 * B), device=z.device)
    if (alpha_neg is not None) and (alpha_neg2 is not None):
        alpha_mat[:B, B:] = alpha_neg.view(1, -1).expand(B, -1)
        alpha_mat[B:, :B] = alpha_neg2.view(1, -1).expand(B, -1)

    exp_logits = torch.exp(logits).clamp_min(1e-12)
    denom = (exp_logits * alpha_mat).sum(dim=1).clamp_min(1e-12)
    loss = -torch.log(pos_exp / denom)
    return loss.mean()
