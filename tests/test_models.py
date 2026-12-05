"""SimDCLDualView (notebook cell 10)."""

import contextlib

import pytest
import torch

from simdcl.graph import batch_graph
from simdcl.models import SimDCLDualView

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
