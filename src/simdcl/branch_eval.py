"""Phase C2 branch diagnosis: score a trained dual-view model with each branch alone or zeroed.

Every representation comes from model.forward / model.fuse, never from a copy of the fusion
formula (PLAN D13), so `fused` is exactly what training evaluated.
"""

import pandas as pd
import torch
from torch import Tensor

from simdcl.config import Config
from simdcl.evaluate import _eval_sequences

MODES = ("fused", "zero_gnn", "zero_trm", "trm_direct", "gnn_direct")


def branch_repr(model, seq: Tensor, mode: str) -> Tensor:
    """seq [B, L] -> representation [B, D] for one MODES entry: fused = forward()[0]; zero_gnn /
    zero_trm = fuse with that branch's output replaced by zeros (bias kept); trm_direct /
    gnn_direct = the branch output itself, bypassing combine. Dual-branch models only."""
    if not (model.use_trm and model.use_gnn):
        raise ValueError(f"variant {model.variant} has one branch; branch_eval needs dualview_full")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    _, z_trm, z_gnn = model.forward(seq)
    if mode == "trm_direct":
        return z_trm
    if mode == "gnn_direct":
        return z_gnn
    if mode == "zero_gnn":
        return model.fuse(z_trm, torch.zeros_like(z_gnn))
    if mode == "zero_trm":
        return model.fuse(torch.zeros_like(z_trm), z_gnn)
    return model.fuse(z_trm, z_gnn)


def _combine_blocks(model) -> tuple[Tensor, Tensor, Tensor]:
    """-> (W_trm = W[:, :d], W_gnn = W[:, d:], b) of the combine layer; concat order [TRM, GNN]."""
    d = model.d_model
    W, b = model.combine.weight, model.combine.bias
    return W[:, :d], W[:, d:], b


CONCAT_PROBE_SEED = 0
CONCAT_PROBE_ROWS = 64
CONCAT_ORDER_TOLERANCE = 0.01


@torch.no_grad()
def check_concat_order(model) -> None:
    """Assert fuse concatenates [z_trm, z_gnn] (PLAN D14). A probe z from a local CPU generator
    (global RNG untouched) goes into the TRM slot; the result must sit much closer to the TRM block's
    output than to the GNN block's: ||a - t|| < 0.01 ||a - g||. Relative, so TF32 on GPU passes."""
    W_trm, W_gnn, b = _combine_blocks(model)
    gen = torch.Generator().manual_seed(CONCAT_PROBE_SEED)
    z = torch.randn(CONCAT_PROBE_ROWS, model.d_model, generator=gen).to(W_trm.device, W_trm.dtype)
    a = model.fuse(z, torch.zeros_like(z))
    t = torch.relu(z @ W_trm.T + b)
    g = torch.relu(z @ W_gnn.T + b)
    if not (a - t).norm() < CONCAT_ORDER_TOLERANCE * (a - g).norm():
        raise AssertionError("combine concat order changed: expected [z_trm, z_gnn]")


@torch.no_grad()
def combine_weight_norms(model) -> dict[str, float]:
    """Frobenius norms of the combine weight's TRM and GNN blocks."""
    check_concat_order(model)
    W_trm, W_gnn, _ = _combine_blocks(model)
    return {"w_combine_trm": W_trm.norm().item(), "w_combine_gnn": W_gnn.norm().item()}


@torch.no_grad()
def representation_stats(model, split_df: pd.DataFrame, history_df: pd.DataFrame, cfg: Config,
                         device: torch.device) -> dict[str, float]:
    """Means over the split's users that have an input (same inputs as evaluate_fullsort):
    norm_trm / norm_gnn = ||z||, cos_trm_gnn = cosine(z_trm, z_gnn), contrib_trm / contrib_gnn =
    ||W_trm z_trm|| / ||W_gnn z_gnn||, the combine blocks' outputs without bias (PLAN D14)."""
    model.eval()
    check_concat_order(model)
    user_hist_full = history_df.groupby("user_idx")["item_idx"].apply(list).to_dict()
    users = list(split_df.groupby("user_idx")["item_idx"].apply(list).to_dict())
    z_trm_parts, z_gnn_parts = [], []
    for i in range(0, len(users), cfg.eval_batch_users):
        seq_batch, targets, _ = _eval_sequences(users[i:i + cfg.eval_batch_users], user_hist_full, cfg)
        rows = [seq for seq, target in zip(seq_batch, targets) if target is not None]
        if not rows:
            continue
        _, z_trm, z_gnn = model.forward(torch.tensor(rows, dtype=torch.long, device=device))
        z_trm_parts.append(z_trm.float())
        z_gnn_parts.append(z_gnn.float())
    z_trm, z_gnn = torch.cat(z_trm_parts), torch.cat(z_gnn_parts)
    W_trm, W_gnn, _ = _combine_blocks(model)
    return {
        "norm_trm": z_trm.norm(dim=1).mean().item(),
        "norm_gnn": z_gnn.norm(dim=1).mean().item(),
        "cos_trm_gnn": torch.cosine_similarity(z_trm, z_gnn, dim=1).mean().item(),
        "contrib_trm": (z_trm @ W_trm.float().T).norm(dim=1).mean().item(),
        "contrib_gnn": (z_gnn @ W_gnn.float().T).norm(dim=1).mean().item(),
    }
