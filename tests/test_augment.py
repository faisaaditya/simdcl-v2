"""Sequence augmentation (notebook cell 12)."""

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
