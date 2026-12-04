"""last_nonzero picks the last non-PAD position of a left-padded sequence (B4)."""

import torch

from simdcl.models import last_nonzero

SEQ_LEN = 5
DIM = 3


def _position_coded_hidden(batch: int) -> torch.Tensor:
    """hidden[b, p, :] = p, so the selected row equals the selected position."""
    return torch.arange(SEQ_LEN, dtype=torch.float32).view(1, SEQ_LEN, 1).expand(batch, SEQ_LEN, DIM)


def _picked_position(seq_row: list[int]) -> int:
    seq = torch.tensor([seq_row])
    out = last_nonzero(_position_coded_hidden(1), seq)
    return int(out[0, 0].item())


def test_left_padded():
    # Arrange
    LAST_REAL_POSITION = 4

    # Act / Assert
    assert _picked_position([0, 0, 0, 7, 9]) == LAST_REAL_POSITION


def test_with_holes():
    # Arrange
    LAST_REAL_POSITION = 3

    # Act / Assert
    assert _picked_position([0, 3, 0, 5, 0]) == LAST_REAL_POSITION


def test_full():
    # Arrange
    LAST_POSITION = SEQ_LEN - 1

    # Act / Assert
    assert _picked_position([1, 2, 3, 4, 5]) == LAST_POSITION


def test_all_pad():
    # Arrange
    FALLBACK_POSITION = 0

    # Act / Assert
    assert _picked_position([0, 0, 0, 0, 0]) == FALLBACK_POSITION
