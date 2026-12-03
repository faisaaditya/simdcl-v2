"""SimDCLDualView (notebook cell 10)."""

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
