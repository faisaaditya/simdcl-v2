"""Sequence augmentation (notebook cell 12)."""

import random

import pytest
import torch

from simdcl.augment import augment

SEQ_LEN = 5
N_SEQUENCES = 50
N_ITEMS = 40
SEED = 0
DROP_EVERYTHING = 1.0


def _left_padded_batch(min_items: int, max_items: int, seed: int = SEED) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(N_SEQUENCES):
        n = int(torch.randint(min_items, max_items + 1, (1,), generator=g))
        items = torch.randint(1, N_ITEMS + 1, (n,), generator=g).tolist()
        rows.append([0] * (SEQ_LEN - n) + items)
    return torch.tensor(rows)


def _last_real_position(seq: torch.Tensor) -> torch.Tensor:
    return ((seq != 0).long() * torch.arange(seq.size(1))).argmax(dim=1)


def test_augment_keeps_at_least_one_item(tiny_cfg):
    """
    Given nd and mask at rate 1.0, which would drop every item
    When augment runs
    Then each row keeps the input's last real item at its own position — an empty row
    would give an all-PAD CL representation (D12).
    """
    # Arrange
    cfg = tiny_cfg.with_overrides(da_methods=("nd", "mask"), nd_rate=DROP_EVERYTHING, mask_rate=DROP_EVERYTHING)
    seq = _left_padded_batch(min_items=1, max_items=SEQ_LEN)
    last = _last_real_position(seq)
    rows = torch.arange(N_SEQUENCES)
    torch.manual_seed(SEED)

    # Act
    out = augment(seq, cfg)

    # Assert
    assert ((out != 0).sum(dim=1) >= 1).all()
    assert torch.equal(out[rows, last], seq[rows, last])


def test_augment_keeps_all_pad_rows_empty(tiny_cfg):
    # Arrange
    cfg = tiny_cfg.with_overrides(da_methods=("nd", "mask"), nd_rate=DROP_EVERYTHING, mask_rate=DROP_EVERYTHING)
    seq = torch.tensor([[0] * SEQ_LEN, [0, 0, 0, 7, 9]])
    torch.manual_seed(SEED)

    # Act
    out = augment(seq, cfg)

    # Assert
    assert (out[0] == 0).all()


MIN_ITEMS, MAX_ITEMS = 3, 5


def _items_contiguous_at_right(out: torch.Tensor) -> bool:
    n_real = (out != 0).sum(dim=1)
    pos = torch.arange(out.size(1))
    expected_real = pos.unsqueeze(0) >= (out.size(1) - n_real).unsqueeze(1)
    return torch.equal(out != 0, expected_real)


@pytest.mark.parametrize("method", ["nd", "mask", "crop", "reorder"])
def test_methods_keep_left_padding(tiny_cfg, method):
    """
    Given left-padded sequences with 3-5 items and one augmentation method
    When augment runs
    Then the output stays left-padded. SPEC S2 ("semua augmentasi mempertahankan item terbaru
    di posisi akhir") is checked literally for crop/reorder: the last position is real and the
    items are contiguous at the right end. nd/mask may drop the last item by design, so for
    them only "no shifting" is checked: every real output item sits where it was in the input.
    """
    # Arrange
    cfg = tiny_cfg.with_overrides(da_methods=(method,))
    seq = _left_padded_batch(min_items=MIN_ITEMS, max_items=MAX_ITEMS)
    torch.manual_seed(SEED)
    random.seed(SEED)

    # Act
    out = augment(seq, cfg)

    # Assert
    if method in ("nd", "mask"):
        real = out != 0
        assert torch.equal(out[real], seq[real])
    else:
        assert (out[:, -1] != 0).all()
        assert _items_contiguous_at_right(out)


def test_reorder_preserves_multiset(tiny_cfg):
    # Arrange
    cfg = tiny_cfg.with_overrides(da_methods=("reorder",))
    seq = _left_padded_batch(min_items=MIN_ITEMS, max_items=MAX_ITEMS)
    torch.manual_seed(SEED)
    random.seed(SEED)

    # Act
    out = augment(seq, cfg)

    # Assert
    for row_in, row_out in zip(seq, out):
        assert sorted(row_out[row_out != 0].tolist()) == sorted(row_in[row_in != 0].tolist())


MIN_ITEMS_ORDER_CHANGE = 4  # crop drops items / reorder permutes a window of >= 2 among >= 4


def test_crop_changes_sequence(tiny_cfg):
    """
    Given a fixed random/torch seed and rows with >= 4 items
    When augment runs with crop only
    Then the output differs from the input — crop silently returning the input would make the
    CL view identical to the original (T-2).
    """
    # Arrange
    cfg = tiny_cfg.with_overrides(da_methods=("crop",))
    seq = _left_padded_batch(min_items=MIN_ITEMS_ORDER_CHANGE, max_items=SEQ_LEN)
    torch.manual_seed(SEED)
    random.seed(SEED)

    # Act
    out = augment(seq, cfg)

    # Assert
    assert not torch.equal(out, seq)


def test_reorder_changes_sequence(tiny_cfg):
    """
    Given a fixed random/torch seed and rows with >= 4 items
    When augment runs with reorder only
    Then the output differs from the input (T-2).
    """
    # Arrange
    cfg = tiny_cfg.with_overrides(da_methods=("reorder",))
    seq = _left_padded_batch(min_items=MIN_ITEMS_ORDER_CHANGE, max_items=SEQ_LEN)
    torch.manual_seed(SEED)
    random.seed(SEED)

    # Act
    out = augment(seq, cfg)

    # Assert
    assert not torch.equal(out, seq)
