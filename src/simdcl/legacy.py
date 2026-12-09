"""Notebook (thesis) code paths behind graph_impl / last_index_impl = "legacy" (phase C2 P3).

legacy = B1 + B4 verbatim dari notebook; guard D14 untuk baris all-PAD dipertahankan (bukan bagian dari B1/B4).

Sources in legacy/fullcodeskripso.ipynb (0-based cell indices):
  - legacy_last_nonzero        = last_nonzero (cells 5 and 8, identical): B4, idx = #non-PAD − 1,
                                 wrong for left padding and PAD holes;
  - legacy_session_graph       = SimDCLPaper._cached_graph (cell 10): B1, A [L, 2L] over unique items
                                 but no alias, so the GNN reads it against positions; A = 0 for
                                 <= 1 unique item;
  - legacy_build_session_graph = SimDCLPaper.build_session_graph (cell 10).
The bodies are copied unchanged; the only edits are the function names, the dropped
@staticmethod / self, and self._cached_graph(key) -> legacy_session_graph(key). Do not "fix" them:
tests/test_legacy.py checks them against the notebook functions.
"""

from functools import lru_cache

import numpy as np
import torch


def legacy_last_nonzero(hidden, seq):
    """
    hidden: [B, L, D]
    seq   : [B, L]  (0 = PAD)
    return: [B, D]
    """
    B, L, D = hidden.size()
    mask = (seq != 0).long()
    idx = mask.sum(dim=1) - 1
    idx = idx.clamp(min=0)
    idx = idx.view(B, 1, 1).expand(-1, 1, D)
    return hidden.gather(1, idx).squeeze(1)


@lru_cache(maxsize=50000)
def legacy_session_graph(seq_tuple):
    # seq_tuple: tuple ints (panjang L)
    seq = list(seq_tuple)
    nodes = []
    for it in seq:
        if it != 0 and it not in nodes:
            nodes.append(it)
    L = len(seq)
    if len(nodes) <= 1:
        return np.zeros((L, 2*L), dtype=np.float32)
    node_pos = {n: i for i, n in enumerate(nodes)}
    nnode = len(nodes)
    uA = np.zeros((nnode, nnode), dtype=np.float32)
    seq_no_pad = [i for i in seq if i != 0]
    for i in range(len(seq_no_pad) - 1):
        u = node_pos[seq_no_pad[i]]
        v = node_pos[seq_no_pad[i + 1]]
        uA[u, v] += 1.0
    sum_in = uA.sum(axis=0); sum_in[sum_in == 0] = 1
    uA_in = uA / sum_in
    sum_out = uA.sum(axis=1); sum_out[sum_out == 0] = 1
    uA_out = (uA.T / sum_out).T
    A_b = np.zeros((L, 2*L), dtype=np.float32)
    A_b[:nnode, :nnode] = uA_in
    A_b[:nnode, L:L+nnode] = uA_out
    return A_b


def legacy_build_session_graph(seq_batch):
    device = seq_batch.device
    B, L = seq_batch.size()
    A = torch.zeros((B, L, 2*L), device=device, dtype=torch.float32)
    seq_np = seq_batch.detach().cpu().numpy()
    for b in range(B):
        key = tuple(seq_np[b].tolist())
        A_b = legacy_session_graph(key)
        A[b] = torch.from_numpy(A_b).to(device)
    return A
