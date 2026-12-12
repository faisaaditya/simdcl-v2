"""SimDCLDualView (notebook cell 10)."""

import contextlib
import re
from pathlib import Path

import pytest
import torch

from simdcl.graph import batch_graph
from simdcl.legacy import legacy_build_session_graph, legacy_last_nonzero
from simdcl.models import SimDCLDualView, last_nonzero

N_ITEMS = 41  # matches tiny_model: 40 items + PAD
D_MODEL = 16  # tiny_cfg.d_model
PAD_LOGIT = -1e4
LEFT_PADDED_BATCH = [
    [0, 0, 0, 7, 9],
    [0, 0, 3, 4, 5],
    [1, 2, 3, 4, 5],
    [0, 0, 0, 0, 12],
]
MIXED_ALL_PAD_BATCH = [[0, 0, 0, 0, 0], [0, 0, 1, 2, 3]]


def test_forward_shapes(tiny_model):
    # Arrange
    seq = torch.tensor(LEFT_PADDED_BATCH)
    batch = len(LEFT_PADDED_BATCH)

    # Act
    outputs = tiny_model(seq)
    logits = tiny_model.rec_logits(outputs[0])

    # Assert
    assert len(outputs) == 3
    assert all(o.shape == (batch, D_MODEL) for o in outputs)
    assert logits.shape == (batch, N_ITEMS)
    assert torch.all(logits[:, 0] == PAD_LOGIT)


@pytest.mark.parametrize(
    ("train_mode", "grad_context"),
    [
        (True, contextlib.nullcontext),
        (False, contextlib.nullcontext),
        (False, torch.no_grad),
    ],
    ids=["train", "eval", "eval_no_grad"],
)
def test_encode_all_pad_is_finite(tiny_model, train_mode, grad_context):
    """
    Given a batch mixing an all-PAD row with a normal row
    When forward_trm runs
    Then every value is finite — in eval + no_grad torch's nested-tensor fast path turned
    the all-PAD row into NaN (D14).
    """
    # Arrange
    tiny_model.train(train_mode)
    seq = torch.tensor(MIXED_ALL_PAD_BATCH)

    # Act
    with grad_context():
        out = tiny_model.forward_trm(seq)

    # Assert
    assert torch.isfinite(out).all()


def test_encode_whole_batch_all_pad(tiny_model):
    # Arrange
    tiny_model.eval()
    seq = torch.zeros((2, 5), dtype=torch.long)

    # Act
    with torch.no_grad():
        out = tiny_model.forward_trm(seq)

    # Assert
    assert torch.isfinite(out).all()


LAST_ITEM = 5
REPLACEMENT_ITEM = 6
PAD_INVARIANCE_ATOL = 1e-6


@pytest.mark.parametrize("branch", ["forward_trm", "forward_gnn"])
@pytest.mark.parametrize("seq_row", [[0, 0, 3, 4, 5], [0, 3, 0, 5, 0]], ids=["left_padded", "with_holes"])
def test_last_position_ignores_padding_embedding(tiny_model, branch, seq_row):
    """
    Given an eval model and a left-padded / holed sequence
    When the PAD embedding is randomized, the representation does not change;
    and when the last real item is replaced, it does — i.e. the branch reads the last
    real position, not a PAD slot (B4).
    """
    # Arrange
    tiny_model.eval()
    encode = getattr(tiny_model, branch)
    seq = torch.tensor([seq_row])
    changed = seq.clone()
    changed[seq == LAST_ITEM] = REPLACEMENT_ITEM

    # Act
    with torch.no_grad():
        before = encode(seq)
        tiny_model.item_emb.weight[0] = torch.randn_like(tiny_model.item_emb.weight[0])
        after_pad_change = encode(seq)
        after_item_change = encode(changed)

    # Assert
    assert torch.allclose(before, after_pad_change, atol=PAD_INVARIANCE_ATOL)
    assert not torch.allclose(after_pad_change, after_item_change, atol=PAD_INVARIANCE_ATOL)


VARIANT_OVERRIDES = {
    "dualview_full": {},
    "trm_only": {"variant": "trm_only", "cl_weight": 0, "lambda_gnn": 0},
    "gnn_only": {"variant": "gnn_only", "cl_weight": 0, "lambda_trm": 0},
    "simdcl_single": {"variant": "simdcl_single", "lambda_trm": 1.0, "lambda_gnn": 0},
}
EXPECTED_PREFIXES = {
    "dualview_full": {"item_emb", "pos_emb", "trm", "gnn", "combine"},  # phase A set
    "trm_only": {"item_emb", "pos_emb", "trm"},
    "gnn_only": {"item_emb", "gnn"},
    "simdcl_single": {"item_emb", "pos_emb", "trm"},
}


def _variant_model(tiny_cfg, variant):
    torch.manual_seed(0)
    return SimDCLDualView(n_items=N_ITEMS, cfg=tiny_cfg.with_overrides(**VARIANT_OVERRIDES[variant]))


@pytest.mark.parametrize("variant", list(VARIANT_OVERRIDES))
def test_state_dict_keys_per_variant(tiny_cfg, variant):
    """
    Given a model per variant
    When its state_dict keys are grouped by top-level module
    Then only the branches the variant uses exist — unused branches would inflate n_params,
    and dualview_full must keep the phase A keys (checkpoint compatibility, PLAN D1).
    """
    # Act
    prefixes = {key.split(".")[0] for key in _variant_model(tiny_cfg, variant).state_dict()}

    # Assert
    assert prefixes == EXPECTED_PREFIXES[variant]


def _n_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def test_param_count_decomposes(tiny_cfg):
    """
    Given the four variant models
    When trainable parameters are counted
    Then n(full) == n(trm_only) + n(gnn_only) − n(item_emb) + n(combine) and simdcl_single has the
    trm_only count — the baselines report honest parameter counts (SPEC §1, PLAN D10).
    """
    # Arrange
    models = {v: _variant_model(tiny_cfg, v) for v in VARIANT_OVERRIDES}
    full = models["dualview_full"]

    # Act
    n = {v: _n_params(m) for v, m in models.items()}

    # Assert
    assert n["dualview_full"] == (n["trm_only"] + n["gnn_only"]
                                  - _n_params(full.item_emb) + _n_params(full.combine))
    assert n["simdcl_single"] == n["trm_only"]


@pytest.mark.parametrize("variant", list(VARIANT_OVERRIDES))
def test_forward_outputs_per_variant(tiny_cfg, variant):
    """
    Given a left-padded batch and a model per variant in eval mode
    When forward
    Then seq_repr is [B, D], the slot of an absent branch is None, and a single-branch seq_repr
    equals that branch's output (PLAN D1: no combine layer without two branches).
    """
    # Arrange
    model = _variant_model(tiny_cfg, variant).eval()
    seq = torch.tensor(LEFT_PADDED_BATCH)

    # Act
    seq_repr, trm_out, gnn_out = model(seq)

    # Assert
    assert seq_repr.shape == (len(LEFT_PADDED_BATCH), D_MODEL)
    assert (trm_out is None) == (variant == "gnn_only")
    assert (gnn_out is None) == (variant in ("trm_only", "simdcl_single"))
    if variant != "dualview_full":
        branch_out = trm_out if trm_out is not None else gnn_out
        assert torch.equal(seq_repr, branch_out)


def test_rec_logits_single_branch(tiny_cfg):
    # Arrange
    model = _variant_model(tiny_cfg, "gnn_only").eval()
    seq = torch.tensor(LEFT_PADDED_BATCH)

    # Act
    logits = model.rec_logits(model(seq)[0])

    # Assert
    assert logits.shape == (len(LEFT_PADDED_BATCH), N_ITEMS)
    assert (logits[:, 0] == PAD_LOGIT).all()


@pytest.mark.parametrize(
    ("variant", "method", "branch"),
    [("trm_only", "forward_gnn", "GNN"), ("gnn_only", "forward_trm", "TRM")],
)
def test_missing_branch_raises(tiny_cfg, variant, method, branch):
    """
    Given a variant without the requested branch
    When its forward_trm / forward_gnn is called (e.g. by GOAA or the CL terms)
    Then RuntimeError names the variant — not an AttributeError deep inside the model.
    """
    # Arrange
    model = _variant_model(tiny_cfg, variant)

    # Act / Assert
    with pytest.raises(RuntimeError, match=f"variant {variant} has no {branch} branch"):
        getattr(model, method)(torch.tensor(LEFT_PADDED_BATCH))


def test_forward_with_precomputed_graph_matches(tiny_model):
    """
    Given tiny_model in eval mode and a left-padded batch
    When forward gets the graph precomputed by batch_graph (as from a DataLoader worker)
    Then all three outputs are bitwise equal to forward building the graph itself (phase B T11).
    """
    # Arrange
    tiny_model.eval()
    seq = torch.tensor(LEFT_PADDED_BATCH)

    # Act
    with torch.no_grad():
        reference = tiny_model(seq)
        precomputed = tiny_model(seq, graph=batch_graph(seq))

    # Assert
    assert all(torch.equal(a, b) for a, b in zip(reference, precomputed))


REPEATS_AND_HOLES_BATCH = [  # width 6: forward_gnn builds the graph over any width
    [1, 3, 1, 3, 2, 3],  # node 3 has in-edges 1->3 (count 2) and 2->3: weights 2/3 and 1/3, not 1/2
    [5, 5, 0, 5, 6, 6],  # link across a PAD hole; the read-out node 6 has in-edges 5->6 and 6->6
    [0, 1, 2, 3, 4, 5],
    [0, 0, 0, 0, 0, 12],
]


def test_forward_gnn_same_for_both_graph_backends(tiny_cfg):
    """
    Given two dualview_full models with identical weights, differing only in graph_backend
    When forward_gnn runs in eval mode on a batch with repeated transitions, self-loops and PAD holes
    Then the outputs are bitwise equal — graph_backend is a speed setting only (phase E PLAN D1).
    """
    # Arrange
    seq = torch.tensor(REPEATS_AND_HOLES_BATCH)
    models = {}
    for backend in ("python", "torch"):
        torch.manual_seed(0)
        models[backend] = SimDCLDualView(n_items=N_ITEMS, cfg=tiny_cfg.with_overrides(graph_backend=backend)).eval()

    # Act
    with torch.no_grad():
        outputs = {backend: model.forward_gnn(seq) for backend, model in models.items()}

    # Assert
    assert torch.equal(outputs["python"], outputs["torch"])


SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "simdcl"
DIRECT_LAST_NONZERO_CALL = re.compile(r"(?<![\w.])last_nonzero\(")
LAST_NONZERO_DEF = "def last_nonzero(hidden: Tensor, seq: Tensor) -> Tensor:"


def test_no_direct_last_nonzero_calls_in_src():
    """
    Given every module under src/simdcl
    When searched for a bare last_nonzero( call
    Then the only hit is its definition in models.py — every caller goes through model._last,
    so last_index_impl="legacy" reaches both branches (PLAN D12).
    """
    # Act
    hits = [
        (path.name, line.strip())
        for path in sorted(SRC_DIR.glob("*.py"))
        for line in path.read_text().splitlines()
        if DIRECT_LAST_NONZERO_CALL.search(line)
    ]

    # Assert
    assert hits == [("models.py", LAST_NONZERO_DEF)]


SHORT_LEFT_PADDED_SEQ = [[0, 0, 3, 4, 5]]
FULL_SEQ = [[1, 2, 3, 4, 5]]  # length == tiny_cfg.seq_len
LAST_INDEX_ENCODERS = {
    "forward_trm": lambda model, seq: model.forward_trm(seq),
    "encode_trm_from_emb": lambda model, seq: model.encode_trm_from_emb(model.item_emb(seq), seq),
    "forward_gnn": lambda model, seq: model.forward_gnn(seq),
}


def _impl_model(tiny_cfg, **impl_flags):
    torch.manual_seed(0)
    model = SimDCLDualView(n_items=N_ITEMS, cfg=tiny_cfg.with_overrides(**impl_flags))
    return model.eval()


@pytest.mark.parametrize("encoder", list(LAST_INDEX_ENCODERS))
def test_last_index_impl_legacy_differs_on_short_session_graph_fixed(tiny_cfg, encoder):
    """
    Given two same-seed models with graph_impl="fixed" that differ only in last_index_impl
    When a left-padded session shorter than seq_len is encoded
    Then the outputs differ — legacy reads position mask.sum()-1 (B4), which is a PAD slot here.
    """
    # Arrange
    fixed = _impl_model(tiny_cfg, last_index_impl="fixed")
    legacy = _impl_model(tiny_cfg, last_index_impl="legacy")
    seq = torch.tensor(SHORT_LEFT_PADDED_SEQ)

    # Act
    with torch.no_grad():
        out_fixed = LAST_INDEX_ENCODERS[encoder](fixed, seq)
        out_legacy = LAST_INDEX_ENCODERS[encoder](legacy, seq)

    # Assert
    assert not torch.allclose(out_fixed, out_legacy)


@pytest.mark.parametrize("encoder", list(LAST_INDEX_ENCODERS))
def test_last_index_impl_legacy_equal_on_full_session_graph_fixed(tiny_cfg, encoder):
    """
    Given the same pair of models
    When a full-length session (no PAD) is encoded
    Then the outputs are bitwise equal — B4 only bites when there is padding.
    """
    # Arrange
    fixed = _impl_model(tiny_cfg, last_index_impl="fixed")
    legacy = _impl_model(tiny_cfg, last_index_impl="legacy")
    seq = torch.tensor(FULL_SEQ)

    # Act
    with torch.no_grad():
        out_fixed = LAST_INDEX_ENCODERS[encoder](fixed, seq)
        out_legacy = LAST_INDEX_ENCODERS[encoder](legacy, seq)

    # Assert
    assert torch.equal(out_fixed, out_legacy)


GRAPH_SENSITIVE_BATCH = [[0, 0, 3, 4, 5], [5, 6, 5, 7, 8]]  # left padding; repeated item


def test_graph_impl_legacy_changes_gnn_not_trm(tiny_cfg):
    """
    Given two same-seed models with last_index_impl="fixed" that differ only in graph_impl
    When a batch with left padding and a repeated item is encoded
    Then forward_gnn differs (B1: graph over positions, no alias) and forward_trm is bitwise equal.
    """
    # Arrange
    fixed = _impl_model(tiny_cfg, graph_impl="fixed")
    legacy = _impl_model(tiny_cfg, graph_impl="legacy")
    seq = torch.tensor(GRAPH_SENSITIVE_BATCH)

    # Act
    with torch.no_grad():
        gnn_fixed, gnn_legacy = fixed.forward_gnn(seq), legacy.forward_gnn(seq)
        trm_fixed, trm_legacy = fixed.forward_trm(seq), legacy.forward_trm(seq)

    # Assert
    assert not torch.allclose(gnn_fixed, gnn_legacy)
    assert torch.equal(trm_fixed, trm_legacy)


def test_graph_impl_legacy_rejects_precomputed_graph(tiny_cfg):
    """
    Given a graph_impl="legacy" model and a graph precomputed by batch_graph (the fixed format)
    When forward_gnn is called with it
    Then ValueError — silently ignoring the graph would hide a misconfigured loader.
    """
    # Arrange
    legacy = _impl_model(tiny_cfg, graph_impl="legacy")
    seq = torch.tensor(GRAPH_SENSITIVE_BATCH)

    # Act / Assert
    with pytest.raises(ValueError, match="precomputed graph"):
        legacy.forward_gnn(seq, graph=batch_graph(seq))


IMPL_FLAG_COMBOS = [
    {"graph_impl": g, "last_index_impl": l} for g in ("fixed", "legacy") for l in ("fixed", "legacy")
]


@pytest.mark.parametrize("impl_flags", IMPL_FLAG_COMBOS, ids=lambda f: f"{f['graph_impl']}-{f['last_index_impl']}")
def test_impl_flags_keep_state_dict(tiny_cfg, impl_flags):
    """
    Given a same-seed model per impl flag combination
    When its state_dict is compared with the default model's
    Then keys, shapes and values are identical — the flags add no parameters and do not shift the
    RNG init order, so phase A/B checkpoints load into legacy models and back.
    """
    # Arrange
    reference = _impl_model(tiny_cfg).state_dict()

    # Act
    state = _impl_model(tiny_cfg, **impl_flags).state_dict()

    # Assert
    assert list(state) == list(reference)
    assert all(torch.equal(state[k], reference[k]) for k in reference)


FUSE_ATOL = 1e-5
FUSE_PROBE_ROWS = 3


def test_fuse_concat_order(tiny_model):
    """
    Given a probe z and the combine layer's weight split into its TRM half W[:, :d] and GNN half W[:, d:]
    When fuse gets z in one slot and zeros in the other
    Then fuse(z, 0) = relu(z W_trm^T + b) and fuse(0, z) = relu(z W_gnn^T + b) — the concat order is
    [TRM, GNN], which branch_eval's zero_* modes and weight norms rely on.
    """
    # Arrange
    torch.manual_seed(1)
    z = torch.randn(FUSE_PROBE_ROWS, D_MODEL)
    zeros = torch.zeros_like(z)
    W, b = tiny_model.combine.weight, tiny_model.combine.bias

    # Act
    with torch.no_grad():
        trm_slot = tiny_model.fuse(z, zeros)
        gnn_slot = tiny_model.fuse(zeros, z)
        expected_trm = torch.relu(z @ W[:, :D_MODEL].T + b)
        expected_gnn = torch.relu(z @ W[:, D_MODEL:].T + b)

    # Assert
    assert torch.allclose(trm_slot, expected_trm, atol=FUSE_ATOL)
    assert torch.allclose(gnn_slot, expected_gnn, atol=FUSE_ATOL)


def test_forward_uses_fuse(tiny_model):
    """
    Given tiny_model in eval mode
    When forward's seq_repr is compared with fuse applied to forward's own branch outputs
    Then they are bitwise equal — forward and branch_eval share one fusion code path.
    """
    # Arrange
    tiny_model.eval()
    seq = torch.tensor(LEFT_PADDED_BATCH)

    # Act
    with torch.no_grad():
        seq_repr, z_trm, z_gnn = tiny_model(seq)
        fused = tiny_model.fuse(z_trm, z_gnn)

    # Assert
    assert torch.equal(seq_repr, fused)


LAST_INDEX_FUNCTIONS = {"fixed": last_nonzero, "legacy": legacy_last_nonzero}


@pytest.mark.parametrize("last_index_impl", list(LAST_INDEX_FUNCTIONS))
def test_graph_impl_legacy_forward_gnn_is_notebook_composition(tiny_cfg, last_index_impl):
    """
    Given a graph_impl="legacy" model with either last_index_impl
    When forward_gnn encodes a batch with left padding and a repeated item
    Then it is bitwise equal to last(gnn(legacy_build_session_graph(seq), item_emb(seq)), seq) built
    from the notebook-verified port — "differs from fixed" alone would also accept a legacy path
    that ignores last_index_impl (code review T2). Dropping the graph cannot be caught through the
    output: see test_graph_impl_legacy_readout_independent_of_graph.
    """
    # Arrange
    model = _impl_model(tiny_cfg, graph_impl="legacy", last_index_impl=last_index_impl)
    seq = torch.tensor(GRAPH_SENSITIVE_BATCH)
    last = LAST_INDEX_FUNCTIONS[last_index_impl]

    # Act
    with torch.no_grad():
        out = model.forward_gnn(seq)
        expected = last(model.gnn(legacy_build_session_graph(seq), model.item_emb(seq)), seq)

    # Assert
    assert torch.equal(out, expected)


READOUT_SESSIONS = [  # left padding, repeated items, a PAD hole, a full session
    [0, 0, 3, 4, 5], [5, 6, 5, 7, 8], [0, 3, 0, 5, 6], [1, 2, 3, 4, 5], [7, 7, 8, 7, 9],
]


@pytest.mark.parametrize("last_index_impl", list(LAST_INDEX_FUNCTIONS))
def test_graph_impl_legacy_readout_independent_of_graph(tiny_cfg, last_index_impl):
    """
    Given a graph_impl="legacy" model
    When forward_gnn's read-out is compared with the same GNN run on an all-zero adjacency
    Then they are bitwise equal — B1 property: a row of the legacy A is indexed by node and is non-zero
    only for nodes with an outgoing edge, while the read-out position p >= n_nodes - 1, so A[p] = 0
    and the read-out depends on one item embedding only, under both last-index rules (RESULTS-NOTES §3).
    """
    # Arrange
    model = _impl_model(tiny_cfg, graph_impl="legacy", last_index_impl=last_index_impl)
    seq = torch.tensor(READOUT_SESSIONS)
    last = LAST_INDEX_FUNCTIONS[last_index_impl]

    # Act
    with torch.no_grad():
        out = model.forward_gnn(seq)
        no_graph = last(model.gnn(torch.zeros_like(legacy_build_session_graph(seq)), model.item_emb(seq)), seq)

    # Assert
    assert torch.equal(out, no_graph)
