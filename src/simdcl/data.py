"""Data loading and splitting (notebook cell 5).

S3 fixed (T9): .inter files are read as tab-separated (RecBole format, PLAN D11), without the
notebook's python-engine sniffer and its pandas-3-incompatible whitespace fallback.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, default_collate

from simdcl.graph import batch_graph

DEBUG_MAX_USERS = 1000
DEBUG_MAX_INTERACTIONS = 20000


def load_interactions(path: Path, debug: bool = False) -> pd.DataFrame:
    """Return columns user_idx, item_idx (PAD=0, items 1..N), timestamp, sorted by (user_idx, timestamp)."""
    df = pd.read_csv(path, sep="\t")  # RecBole format (S3, PLAN D11)

    df.columns = [c.strip().lower().replace(":", "").replace("-", "_") for c in df.columns]
    user_col = next((c for c in df.columns if "user" in c), None)
    item_col = next((c for c in df.columns if "item" in c), None)
    time_col = next((c for c in df.columns if "time" in c or "timestamp" in c or "date" in c), None)
    if user_col is None or item_col is None:
        raise ValueError(f"Cannot find user/item columns. Found: {list(df.columns)}")

    if time_col is None:
        df["timestamp"] = np.arange(len(df))
        time_col = "timestamp"

    df[user_col] = df[user_col].astype(str)
    df[item_col] = df[item_col].astype(str)
    df["user_idx"] = pd.Categorical(df[user_col]).codes
    df["item_idx"] = pd.Categorical(df[item_col]).codes
    df["item_idx"] = df["item_idx"].astype(int) + 1  # PAD=0
    df = df.sort_values(["user_idx", time_col]).reset_index(drop=True)

    if debug:
        n_users = df["user_idx"].nunique()
        keep_users = df["user_idx"].unique()[:min(DEBUG_MAX_USERS, n_users)]
        df = df[df["user_idx"].isin(keep_users)].iloc[:DEBUG_MAX_INTERACTIONS].reset_index(drop=True)

    out = df[["user_idx", "item_idx", time_col]]
    return out.rename(columns={time_col: "timestamp"})


def leave_last_2_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_rows, val_rows, test_rows = [], [], []
    for _, g in df.groupby("user_idx", sort=True):
        if len(g) < 3:  # at least 3 interactions
            continue
        train_rows.append(g.iloc[:-2])
        val_rows.append(g.iloc[-2:-1])
        test_rows.append(g.iloc[-1:])

    def _cat(rows):
        return pd.concat(rows).reset_index(drop=True) if rows else pd.DataFrame(columns=df.columns)

    return _cat(train_rows), _cat(val_rows), _cat(test_rows)


class SeqDataset(Dataset):
    """= PaperSeqDataset. Item -> (user, left-padded prefix of length seq_len, next item)."""

    def __init__(self, df: pd.DataFrame, seq_len: int):
        self.seq_len = seq_len
        self.samples = []
        for u, g in df.groupby("user_idx", sort=False):
            items = g["item_idx"].tolist()
            for i in range(1, len(items)):
                start = max(0, i - seq_len)
                self.samples.append((u, items[start:i], items[i]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        u, seq, tgt = self.samples[idx]
        pad = [0] * max(0, self.seq_len - len(seq))
        seq_padded = pad + seq[-self.seq_len:]
        return (torch.tensor(u, dtype=torch.long),
                torch.tensor(seq_padded, dtype=torch.long),
                torch.tensor(tgt, dtype=torch.long))


def collate_with_graph(samples) -> tuple:
    """Default collate plus batch_graph(seq) -> (u, seq, tgt, (alias, A, nodes)), all on the CPU.
    Used by DataLoader workers (loader_workers > 0, phase B T11); forked workers must not touch
    CUDA, so the graph is moved to the device in the main process."""
    u, seq, tgt = default_collate(samples)
    # Always the python builder, whatever cfg.graph_backend says (phase E PLAN D2): this runs in
    # DataLoader worker processes; both builders are bit-identical.
    return u, seq, tgt, batch_graph(seq, backend="python")


def make_loader(ds: Dataset, batch_size: int, device: torch.device, workers: int = 0) -> DataLoader:
    """workers = 0: batches (u, seq, tgt), graph built later in the train step (phase A behavior).
    workers > 0: worker processes also build the seq graph -> (u, seq, tgt, graph) (phase B T11).
    persistent_workers stays False: every epoch must create a new iterator, which draws _base_seed
    from the global torch RNG exactly like the single-process path; persistent workers skip that
    draw from epoch 2 on and shift the augmentation/dropout RNG stream."""
    if workers == 0:
        return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0,
                          pin_memory=(device.type == "cuda"), drop_last=True)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=workers,
                      persistent_workers=False, collate_fn=collate_with_graph,
                      pin_memory=(device.type == "cuda"), drop_last=True)
