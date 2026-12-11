"""SR-GNN session graph for the GNN branch (notebook cell 10, fixed for B1).

The GNN propagates over unique items (nodes); `alias` maps every sequence position back
to its node, so the representation at the last position can be read after propagation.
"""

from functools import lru_cache

import numpy as np
import torch

from simdcl.config import GRAPH_BACKENDS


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


def batch_graph_torch(seq: torch.LongTensor) -> tuple[torch.LongTensor, torch.FloatTensor, torch.LongTensor]:
    """Vectorized batch_graph on seq.device, bit-identical to session_graph row by row (phase E, D1).

    No per-row Python loop. Node order = first occurrence; alias of PAD = nnode; nodes padded with 0;
    transitions link non-PAD items across PAD holes (self-loops kept). Arithmetic in float32 like
    session_graph: counts are integers < 2^24, so every sum (also scatter_add_ on CUDA) is exact,
    and the one division per entry is IEEE float32 with zero sums replaced by 1.
    """
    B, L = seq.shape
    dev = seq.device
    nonpad = seq != 0
    same = (seq.unsqueeze(2) == seq.unsqueeze(1)) & nonpad.unsqueeze(2) & nonpad.unsqueeze(1)  # [B, L, L]
    pos = torch.arange(L, device=dev)
    first = nonpad & ~(same & (pos.view(1, 1, L) < pos.view(1, L, 1))).any(2)  # first occurrence
    node_at = first.long().cumsum(1) - 1
    nnode = first.sum(1, keepdim=True)
    first_pos = torch.where(same, pos.view(1, 1, L), L).min(2).values.clamp(max=L - 1)
    alias = torch.where(nonpad, node_at.gather(1, first_pos), nnode)  # PAD -> nnode
    nodes = torch.zeros(B, L + 1, dtype=torch.long, device=dev)
    nodes.scatter_(1, torch.where(first, node_at, L), seq * first)  # column L is discarded
    nodes = nodes[:, :L]  # padded with 0
    order = torch.sort((~nonpad).int(), dim=1, stable=True).indices  # non-PAD first, order kept
    c = alias.gather(1, order)
    n_np = nonpad.sum(1, keepdim=True)
    valid = pos[:-1].view(1, -1) < n_np - 1  # consecutive non-PAD items, across PAD holes
    flat = torch.where(valid, c[:, :-1] * L + c[:, 1:], L * L)
    uA = (torch.zeros(B, L * L + 1, dtype=torch.float32, device=dev)
          .scatter_add_(1, flat, valid.to(torch.float32))[:, :L * L].view(B, L, L))
    sum_in = uA.sum(1)
    sum_in[sum_in == 0] = 1  # 0, not NaN/inf
    sum_out = uA.sum(2)
    sum_out[sum_out == 0] = 1
    A = torch.zeros(B, L, 2 * L, dtype=torch.float32, device=dev)
    A[:, :, :L] = (uA / sum_in.unsqueeze(1)).transpose(1, 2)
    A[:, :, L:] = uA / sum_out.unsqueeze(2)
    return alias, A, nodes


def batch_graph(seq: torch.LongTensor, backend: str = "python") -> tuple[torch.LongTensor, torch.FloatTensor,
                                                                          torch.LongTensor]:
    """(alias[B, L], A[B, L, 2L], nodes[B, L]) on seq.device. backend = Config.graph_backend (phase E,
    the single dispatch point): "python" stacks session_graph per row, "torch" = batch_graph_torch;
    both are bit-identical."""
    if backend == "torch":
        return batch_graph_torch(seq)
    if backend != "python":
        raise ValueError(f"Unknown graph_backend {backend!r}; allowed: {GRAPH_BACKENDS}")
    graphs = [session_graph(tuple(row)) for row in seq.detach().cpu().tolist()]
    alias, A, nodes = (np.stack(parts) for parts in zip(*graphs))
    return (torch.from_numpy(alias).to(seq.device),
            torch.from_numpy(A).to(seq.device),
            torch.from_numpy(nodes).to(seq.device))
