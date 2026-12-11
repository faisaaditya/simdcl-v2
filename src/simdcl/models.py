"""Dual-view model: Transformer (SASRec-style) + SR-GNN (notebook cells 5 and 10).

B4 fixed (T3), B1 fixed (T4).
Phase C2: cfg.graph_impl / cfg.last_index_impl = "legacy" switch back to the notebook's B1 / B4
code (simdcl.legacy) for diagnosis runs; the default "fixed" is unchanged.
Attribute names match the notebook so state_dict keys are identical.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from simdcl.config import Config
from simdcl.graph import batch_graph
from simdcl.legacy import legacy_build_session_graph, legacy_last_nonzero


def last_nonzero(hidden: Tensor, seq: Tensor) -> Tensor:
    """hidden [B, L, D], seq [B, L] (0 = PAD) -> hidden at the last non-PAD position, [B, D].

    Works for left padding and holes (B4); an all-PAD row picks position 0.
    """
    B, L, D = hidden.shape
    pos = torch.arange(L, device=seq.device).expand(B, -1)
    idx = ((seq != 0).long() * pos).argmax(dim=1)
    return hidden.gather(1, idx.view(B, 1, 1).expand(-1, 1, D)).squeeze(1)


class TransformerEncoder(nn.Module):
    """= PaperTransformerEncoder."""

    def __init__(self, d_model=64, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(self, x, src_key_padding_mask=None):
        return self.encoder(x, src_key_padding_mask=src_key_padding_mask)


class SRGNN(nn.Module):
    """= PaperGNN (GNNCell unchanged)."""

    def __init__(self, embedding_size, step=1):
        super().__init__()
        self.step = step
        self.embedding_size = embedding_size
        self.input_size = embedding_size * 2
        self.gate_size = embedding_size * 3
        self.w_ih = nn.Parameter(torch.Tensor(self.gate_size, self.input_size))
        self.w_hh = nn.Parameter(torch.Tensor(self.gate_size, self.embedding_size))
        self.b_ih = nn.Parameter(torch.Tensor(self.gate_size))
        self.b_hh = nn.Parameter(torch.Tensor(self.gate_size))
        self.linear_edge_in = nn.Linear(self.embedding_size, self.embedding_size, bias=True)
        self.linear_edge_out = nn.Linear(self.embedding_size, self.embedding_size, bias=True)
        self._reset_parameters()

    def _reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.embedding_size)
        for p in self.parameters():
            p.data.uniform_(-stdv, stdv)

    def GNNCell(self, A, hidden):
        B, L, D = hidden.size()
        A_in = A[:, :, :L]
        A_out = A[:, :, L:2 * L]
        hidden_in = torch.bmm(A_in, self.linear_edge_in(hidden))
        hidden_out = torch.bmm(A_out, self.linear_edge_out(hidden))
        inputs = torch.cat([hidden_in, hidden_out], dim=2)
        gi = F.linear(inputs, self.w_ih, self.b_ih)
        gh = F.linear(hidden, self.w_hh, self.b_hh)
        i_r, i_i, i_n = gi.chunk(3, dim=2)
        h_r, h_i, h_n = gh.chunk(3, dim=2)
        reset_gate = torch.sigmoid(i_r + h_r)
        input_gate = torch.sigmoid(i_i + h_i)
        new_gate = torch.tanh(i_n + reset_gate * h_n)
        return (1 - input_gate) * hidden + input_gate * new_gate

    def forward(self, A, hidden):
        for _ in range(self.step):
            hidden = self.GNNCell(A, hidden)
        return hidden


class SimDCLDualView(nn.Module):
    """= SimDCLPaper. n_items is passed by the caller (item_idx.max() + 1).

    Phase B variants (cfg.variant, PLAN D1): only the branches a variant uses are created, so
    parameter counts are honest. dualview_full = TRM + GNN + combine (phase A, same creation
    order); trm_only / simdcl_single = TRM only; gnn_only = GNN only. With one branch, forward's
    seq_repr is that branch's output and the absent slot is None.

    trm_only is not canonical SASRec: it has no causal mask and the cross-entropy loss is applied
    at the last position only.
    """

    def __init__(self, n_items: int, cfg: Config):
        super().__init__()
        self.n_items = n_items
        self.seq_len = cfg.seq_len
        self.d_model = cfg.d_model
        self.variant = cfg.variant
        self.use_trm = cfg.variant != "gnn_only"
        self.use_gnn = cfg.variant in ("dualview_full", "gnn_only")
        # Every last-index lookup goes through self._last (phase C2 PLAN D12); no RNG use here.
        self.graph_impl = cfg.graph_impl
        self.graph_backend = cfg.graph_backend  # phase E: fixed path only; legacy ignores it (D7)
        self._last = legacy_last_nonzero if cfg.last_index_impl == "legacy" else last_nonzero
        # Same creation order as phase A for dualview_full (= RNG init order, PLAN D1).
        self.item_emb = nn.Embedding(n_items, cfg.d_model, padding_idx=0)
        if self.use_trm:
            self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model)
            self.trm = TransformerEncoder(cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.dropout)
        if self.use_gnn:
            self.gnn = SRGNN(cfg.d_model, step=cfg.gnn_step)
        if self.use_trm and self.use_gnn:
            self.combine = nn.Linear(cfg.d_model * 2, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)  # no parameters
        self._init_weights()

    def _init_weights(self):
        std = 0.02
        nn.init.normal_(self.item_emb.weight, mean=0.0, std=std)
        if self.use_trm:
            nn.init.normal_(self.pos_emb.weight, mean=0.0, std=std)
        if self.use_trm and self.use_gnn:
            nn.init.xavier_uniform_(self.combine.weight)
            if self.combine.bias is not None:
                nn.init.zeros_(self.combine.bias)

    def encode_trm_from_emb(self, emb: Tensor, seq: Tensor) -> Tensor:
        """Item embeddings [B, L, D] -> TRM representation [B, D] (legacy forward_trm body)."""
        if not self.use_trm:
            raise RuntimeError(f"variant {self.variant} has no TRM branch")
        B, L = seq.size()
        pos_ids = torch.arange(L, device=seq.device).unsqueeze(0).expand(B, -1)
        x = emb + self.pos_emb(pos_ids)
        pad_mask = seq == 0  # True for PAD
        pad_mask[pad_mask.all(dim=1), -1] = False  # D14: all-PAD rows only, avoids NaN / RuntimeError
        x = self.dropout(x)
        out = self.trm(x, src_key_padding_mask=pad_mask)
        return self._last(out, seq)

    def forward_trm(self, seq: Tensor) -> Tensor:
        return self.encode_trm_from_emb(self.item_emb(seq), seq)

    def forward_gnn(self, seq: Tensor, graph=None) -> Tensor:
        """SR-GNN over unique items, mapped back to positions via alias (B1). graph = precomputed
        (alias, A, nodes) of seq, e.g. from collate_with_graph (phase B T11); None -> batch_graph."""
        if not self.use_gnn:
            raise RuntimeError(f"variant {self.variant} has no GNN branch")
        if self.graph_impl == "legacy":  # B1 verbatim: graph over positions, no alias (phase C2 spec T2)
            if graph is not None:
                raise ValueError("graph_impl='legacy' cannot use a precomputed graph")
            A = legacy_build_session_graph(seq)
            return self._last(self.gnn(A, self.item_emb(seq)), seq)
        alias, A, nodes = (batch_graph(seq, backend=self.graph_backend) if graph is None
                           else (t.to(seq.device) for t in graph))
        h = self.gnn(A, self.item_emb(nodes))  # per node
        h_pos = h.gather(1, alias.unsqueeze(-1).expand(-1, -1, h.size(-1)))  # back to positions
        return self._last(h_pos, seq)

    def fuse(self, z_trm: Tensor, z_gnn: Tensor) -> Tensor:
        """The only fusion formula: relu(combine(cat[z_trm, z_gnn])). Concat order is [TRM, GNN]."""
        return F.relu(self.combine(torch.cat([z_trm, z_gnn], dim=1)))

    def forward(self, seq: Tensor, graph=None) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """-> (seq_repr, trm_out or None, gnn_out or None). With one branch, seq_repr is its output.
        graph: optional precomputed graph of seq, passed to forward_gnn."""
        trm_out = self.forward_trm(seq) if self.use_trm else None
        gnn_out = self.forward_gnn(seq, graph) if self.use_gnn else None
        if trm_out is None:
            return gnn_out, None, gnn_out
        if gnn_out is None:
            return trm_out, trm_out, None
        return self.fuse(trm_out, gnn_out), trm_out, gnn_out

    def rec_logits(self, seq_repr: Tensor) -> Tensor:
        """Scores for all items; PAD (index 0) is masked to -1e4."""
        logits = torch.matmul(seq_repr, self.item_emb.weight.t())
        logits[:, 0] = -1e4
        return logits
