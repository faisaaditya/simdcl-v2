"""SR-GNN session graph for the GNN branch (notebook cell 10, fixed for B1).

The GNN propagates over unique items (nodes); `alias` maps every sequence position back
to its node, so the representation at the last position can be read after propagation.
"""

from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=50000)
def session_graph(seq: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (alias[L] int64, A[L, 2L] float32, nodes[L] int64) for one sequence (0 = PAD).

    nodes = [i_1..i_nnode (unique, in order of first appearance), 0, ..., 0]
    alias[p] = index of seq[p] in nodes if seq[p] != 0; = nnode if seq[p] == 0 (padding slot, item 0).
    nnode == L  -> no PAD positions, alias = arange(L).
    nnode == 0  -> alias = 0, nodes = 0, A = 0.
    uA[u, v] += 1 for every transition u -> v between consecutive non-PAD items (self-loops included).
    A[:nnode, :nnode]    = u_A_in.T  where u_A_in = uA / colsum(uA)   (row i = incoming neighbours of i)
    A[:nnode, L:L+nnode] = uA / rowsum(uA)[:, None]                  (row i = outgoing neighbours of i)
    Zero sums are replaced by 1 before dividing.

    Differences from SR-GNN (PLAN D10):
      - edge weights are transition counts, not binary edges (thesis Pers. 2-15);
      - items are linked across PAD holes left by nd/mask, because PAD is dropped before
        building transitions (thesis Pers. 2-31);
      - like SR-GNN (and unlike the notebook, which returned A = 0 for <= 1 unique item),
        a repeated single item gets a self-loop.

    Cached: callers must not mutate the returned arrays (batch_graph copies them).
    """
    L = len(seq)
    unique = list(dict.fromkeys(it for it in seq if it != 0))
    nnode = len(unique)
    node_of = {item: i for i, item in enumerate(unique)}

    nodes = np.zeros(L, dtype=np.int64)
    nodes[:nnode] = unique
    alias = np.array([node_of[it] if it != 0 else nnode for it in seq], dtype=np.int64)
    if nnode == 0:
        alias[:] = 0

    uA = np.zeros((nnode, nnode), dtype=np.float32)
    seq_no_pad = [it for it in seq if it != 0]
    for u, v in zip(seq_no_pad[:-1], seq_no_pad[1:]):
        uA[node_of[u], node_of[v]] += 1.0

    sum_in = uA.sum(axis=0)
    sum_in[sum_in == 0] = 1
    sum_out = uA.sum(axis=1)
    sum_out[sum_out == 0] = 1

    A = np.zeros((L, 2 * L), dtype=np.float32)
    A[:nnode, :nnode] = (uA / sum_in).T
    A[:nnode, L:L + nnode] = uA / sum_out[:, None]
    return alias, A, nodes


def batch_graph(seq: torch.LongTensor) -> tuple[torch.LongTensor, torch.FloatTensor, torch.LongTensor]:
    """Stack session_graph over the batch -> (alias[B, L], A[B, L, 2L], nodes[B, L]) on seq.device."""
    graphs = [session_graph(tuple(row)) for row in seq.detach().cpu().tolist()]
    alias, A, nodes = (np.stack(parts) for parts in zip(*graphs))
    return (torch.from_numpy(alias).to(seq.device),
            torch.from_numpy(A).to(seq.device),
            torch.from_numpy(nodes).to(seq.device))
