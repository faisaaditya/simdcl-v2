"""Debiasing (AQF) and contrastive learning (notebook cell 11).

B2 fixed (T5), B3 fixed (T6). Faithful port otherwise: bug still present —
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
                     quantile: float, pos_quantile: float) -> tuple[Tensor, Tensor, float]:
    """= object_filtering_pos_neg (AQF, B3 fixed, PLAN D4/D9). Returns (alpha_pos, alpha_neg, thr).

    alpha_neg[k] = avg_k cos(aug_k, orig) < thr, thr = quantile of avg_sim (adaptive) or phi:
        candidate aug_k is a valid cross-view negative.
    alpha_pos[i] = cos(orig_i, aug_i) >= quantile(cos(orig, aug), pos_quantile), always
        quantile-based (D9): anchor i keeps its positive. pos_quantile=0 keeps every anchor.
    """
    o = F.normalize(orig, dim=1)
    a = F.normalize(aug, dim=1)
    avg_sim = (a @ o.t()).mean(dim=1)  # [B_aug], as legacy
    thr = adaptive_phi(avg_sim, base_phi=phi, quantile=quantile) if adaptive else phi
    alpha_neg = (avg_sim < thr).float()
    s_pos = (a * o).sum(dim=1)  # [B] cos(z_i, z~_i)
    thr_pos = adaptive_phi(s_pos, base_phi=-1.0, quantile=pos_quantile)
    alpha_pos = (s_pos >= thr_pos).float()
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
    """= debiased_contrastive_loss_2b, SimCLR 2B InfoNCE with AQF weights (B3 fixed, PLAN D4).

    l_i = -log( e^{s(i,i+)/t} / ( e^{s(i,i+)/t} + sum_{k!=i, same view} e^{s(i,k)/t}
                                 + sum_{k!=i+, other view} alpha_neg[k] e^{s(i,k)/t} ) )
    L   = sum_i alpha_pos[i] l_i / max(1, sum_i alpha_pos[i])

    alpha_neg (z_i anchors) / alpha_neg2 (z_j anchors) only filter cross-view negatives; the
    positive pair and intra-view negatives always stay in the denominator, so l_i >= 0.
    alpha_pos / alpha_pos2 drop anchors from the mean; no active anchor gives 0.
    """
    B = z_i.size(0)
    z = F.normalize(torch.cat([z_i, z_j], dim=0), dim=1)  # [2B, D]
    logits = (z @ z.t()) / tau
    eye = torch.eye(2 * B, dtype=torch.bool, device=z.device)
    w = torch.ones(2 * B, 2 * B, device=z.device, dtype=logits.dtype)  # intra-view: weight 1
    if alpha_neg is not None and alpha_neg2 is not None:
        w[:B, B:] = alpha_neg.view(1, -1).expand(B, -1)  # cross-view candidates only
        w[B:, :B] = alpha_neg2.view(1, -1).expand(B, -1)
    idx = torch.arange(B, device=z.device)
    w[idx, idx + B] = 1.0  # positive pair always in the denominator
    w[idx + B, idx] = 1.0
    w = w.masked_fill(eye, 0.0)  # never include self
    pos = torch.cat([logits[idx, idx + B], logits[idx + B, idx]])
    masked = logits.masked_fill(w == 0, float("-inf")) + torch.log(w.clamp_min(1e-12))
    per_anchor = torch.logsumexp(masked, dim=1) - pos  # >= 0: pos is a term of the denominator
    a = torch.ones(2 * B, device=z.device, dtype=logits.dtype)
    if alpha_pos is not None and alpha_pos2 is not None:
        a = torch.cat([alpha_pos, alpha_pos2]).to(logits.dtype)
    return (a * per_anchor).sum() / a.sum().clamp_min(1.0)
