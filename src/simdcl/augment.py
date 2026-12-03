"""Sequence augmentation (notebook cell 12).

Faithful port: S2 is still present (crop and reorder build items + pad, i.e. right
padding). Fixed in T8. crop/reorder use Python `random`; nd/mask use torch RNG.
"""

import random

import torch
from torch import Tensor

from simdcl.config import Config

REORDER_MAX_WINDOW = 5


def augment(seq: Tensor, cfg: Config) -> Tensor:
    seq_da = seq.clone()
    B, L = seq_da.size()
    if "nd" in cfg.da_methods:
        drop_mask = (torch.rand_like(seq_da, dtype=torch.float32) < cfg.nd_rate) & (seq_da != 0)
        seq_da[drop_mask] = 0
    if "mask" in cfg.da_methods:
        mask_mask = (torch.rand_like(seq_da, dtype=torch.float32) < cfg.mask_rate) & (seq_da != 0)
        seq_da[mask_mask] = 0
    if "crop" in cfg.da_methods:
        for i in range(B):
            nonzeros = seq_da[i][seq_da[i] != 0].tolist()
            if len(nonzeros) == 0:
                continue
            c_len = max(1, int(len(nonzeros) * random.uniform(cfg.crop_min, 1.0)))
            if c_len >= len(nonzeros):
                continue
            start = random.randint(0, len(nonzeros) - c_len)
            cropped = nonzeros[start:start + c_len]
            pad = [0] * (L - len(cropped))
            seq_da[i] = torch.tensor(cropped + pad, device=seq_da.device, dtype=seq_da.dtype)
    if "reorder" in cfg.da_methods:
        for i in range(B):
            nonzeros = seq_da[i][seq_da[i] != 0].clone()
            if len(nonzeros) > 2:
                win = random.randint(2, min(REORDER_MAX_WINDOW, len(nonzeros)))
                start = random.randint(0, len(nonzeros) - win)
                win_slice = nonzeros[start:start + win].clone()
                perm = torch.randperm(win, device=seq_da.device)
                nonzeros[start:start + win] = win_slice[perm]
                pad = [0] * (L - len(nonzeros))
                seq_da[i] = torch.cat([nonzeros, torch.tensor(pad, device=seq_da.device, dtype=seq_da.dtype)])
    return seq_da
