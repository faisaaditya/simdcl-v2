"""Session graph for the GNN branch (notebook cell 10: SimDCLPaper._cached_graph, build_session_graph).

Faithful port: B1 is still present (A rows indexed by node while hidden is indexed by
position; A_in not transposed; A = 0 when there is <= 1 unique item). Fixed in T4.
"""

from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=50000)
def session_graph(seq: tuple[int, ...]) -> np.ndarray:
    """Legacy A[L, 2L] for one sequence (0 = PAD). Callers must not mutate the result."""
    seq = list(seq)
    nodes = []
    for it in seq:
        if it != 0 and it not in nodes:
            nodes.append(it)
    L = len(seq)
    if len(nodes) <= 1:
        return np.zeros((L, 2 * L), dtype=np.float32)
    node_pos = {n: i for i, n in enumerate(nodes)}
    nnode = len(nodes)
    uA = np.zeros((nnode, nnode), dtype=np.float32)
    seq_no_pad = [i for i in seq if i != 0]
    for i in range(len(seq_no_pad) - 1):
        u = node_pos[seq_no_pad[i]]
        v = node_pos[seq_no_pad[i + 1]]
        uA[u, v] += 1.0
    sum_in = uA.sum(axis=0)
    sum_in[sum_in == 0] = 1
    uA_in = uA / sum_in
    sum_out = uA.sum(axis=1)
    sum_out[sum_out == 0] = 1
    uA_out = (uA.T / sum_out).T
    A_b = np.zeros((L, 2 * L), dtype=np.float32)
    A_b[:nnode, :nnode] = uA_in
    A_b[:nnode, L:L + nnode] = uA_out
    return A_b


def batch_graph(seq: torch.LongTensor) -> torch.FloatTensor:
    """Legacy A[B, L, 2L] on seq.device."""
    device = seq.device
    B, L = seq.size()
    A = torch.zeros((B, L, 2 * L), device=device, dtype=torch.float32)
    seq_np = seq.detach().cpu().numpy()
    for b in range(B):
        A[b] = torch.from_numpy(session_graph(tuple(seq_np[b].tolist()))).to(device)
    return A
