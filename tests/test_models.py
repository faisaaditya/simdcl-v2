"""SimDCLDualView (notebook cell 10)."""

import contextlib

import pytest
import torch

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
