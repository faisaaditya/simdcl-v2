"""Full-sort evaluation (notebook cell 15).

S4 (T10): seen items hist[:-1] are blocked only when cfg.exclude_seen (default True = thesis);
PAD is always blocked through model.rec_logits.
Added vs. the notebook: per-user rank / NDCG rows (for paired tests in phase B).
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from simdcl.config import Config

BLOCKED_SCORE = -1e4


@dataclass
class EvalResult:
    hr: dict[int, float]
    ndcg: dict[int, float]
    per_user: pd.DataFrame  # columns: user_idx, rank, ndcg@{k} for every k in cfg.topks


def _eval_sequences(batch_users, user_hist_full: dict, cfg: Config) -> tuple[list, list, list]:
    """-> (seq_batch, targets, masks) per user: the left-padded input hist[-(L+1):-1], the target
    hist[-1] and the blocked seen items. Users with <= 1 interaction get an all-PAD row and target
    None (not counted). Shared with branch_eval so both use the same inputs."""
    seq_len = cfg.seq_len
    seq_batch, targets, masks = [], [], []
    for u in batch_users:
        hist = user_hist_full.get(u, [])
        if len(hist) <= 1:
            seq_batch.append([0] * seq_len)
            targets.append(None)
            masks.append(set())
            continue
        seq = hist[-(seq_len + 1):-1]
        seq_batch.append([0] * (seq_len - len(seq)) + seq[-seq_len:] if len(seq) > 0 else [0] * seq_len)
        targets.append(hist[-1])
        masks.append(set(hist[:-1]) if cfg.exclude_seen else set())  # S4; PAD blocked by rec_logits
    return seq_batch, targets, masks


@torch.no_grad()
def evaluate_fullsort(model, split_df: pd.DataFrame, history_df: pd.DataFrame,
                      cfg: Config, device: torch.device, repr_fn=None) -> EvalResult:
    """repr_fn(model, seq) -> seq_repr [B, D] replaces model.forward(seq)[0] (phase C2 branch_eval);
    None = the trained model's own representation. Masking and ranking are the same either way."""
    model.eval()
    topks = cfg.topks
    user_hist_full = history_df.groupby("user_idx")["item_idx"].apply(list).to_dict()
    split_user_targets = split_df.groupby("user_idx")["item_idx"].apply(list).to_dict()
    users = list(split_user_targets.keys())
    hits = {k: 0 for k in topks}
    ndcgs = {k: 0.0 for k in topks}
    rows = []
    for i in range(0, len(users), cfg.eval_batch_users):
        batch_users_list = users[i:i + cfg.eval_batch_users]
        seq_batch, targets, masks = _eval_sequences(batch_users_list, user_hist_full, cfg)
        if not batch_users_list:
            continue
        seq_tensor = torch.tensor(seq_batch, dtype=torch.long, device=device)
        seq_repr = repr_fn(model, seq_tensor) if repr_fn is not None else model.forward(seq_tensor)[0]
        scores_batch = model.rec_logits(seq_repr).cpu().numpy()
        for bi, u in enumerate(batch_users_list):
            target = targets[bi]
            if target is None:
                continue
            scores = scores_batch[bi]
            for s in masks[bi]:
                if s < len(scores):
                    scores[s] = BLOCKED_SCORE
            ranked = np.argsort(-scores)
            pos = np.where(ranked == target)[0]
            if len(pos) == 0:
                continue
            rank = int(pos[0]) + 1
            row = {"user_idx": u, "rank": rank}
            for k in topks:
                gain = 1.0 / math.log2(rank + 1) if rank <= k else 0.0
                if rank <= k:
                    hits[k] += 1
                    ndcgs[k] += gain
                row[f"ndcg@{k}"] = gain
            rows.append(row)
    per_user = pd.DataFrame(rows, columns=["user_idx", "rank"] + [f"ndcg@{k}" for k in topks])
    cases = len(rows)
    if cases == 0:
        return EvalResult({k: 0.0 for k in topks}, {k: 0.0 for k in topks}, per_user)
    return EvalResult({k: hits[k] / cases for k in topks},
                      {k: ndcgs[k] / cases for k in topks}, per_user)
