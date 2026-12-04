"""Data loading and splitting (notebook cell 5; S3)."""

import csv

import pandas as pd

from simdcl.data import SeqDataset, leave_last_2_split, load_interactions

EXPECTED_COLUMNS = ["user_idx", "item_idx", "timestamp"]
FIRST_ITEM_IDX = 1  # PAD = 0
SEQ_LEN = 5


def _fixture_counts(path):
    """Users / items / interactions as written by the inter_file fixture (tab-separated)."""
    rows = [line.split("\t") for line in path.read_text().splitlines()[1:]]
    return len({r[0] for r in rows}), len({r[1] for r in rows}), len(rows)


def test_load_inter_file(inter_file):
    # Arrange
    n_users, n_items, n_inter = _fixture_counts(inter_file)

    # Act
    df = load_interactions(inter_file)

    # Assert
    assert list(df.columns) == EXPECTED_COLUMNS
    assert (df.user_idx.nunique(), df.item_idx.nunique(), len(df)) == (n_users, n_items, n_inter)
    assert df.item_idx.min() == FIRST_ITEM_IDX
    pd.testing.assert_frame_equal(df, df.sort_values(["user_idx", "timestamp"]).reset_index(drop=True))


def test_leave_last_2_split():
    # Arrange: user 0 has 2 interactions (dropped), user 1 has 3, user 2 has 6
    lengths = {0: 2, 1: 3, 2: 6}
    df = pd.DataFrame(
        [(u, 10 * u + t + 1, float(t)) for u, n in lengths.items() for t in range(n)],
        columns=EXPECTED_COLUMNS,
    )
    kept = [1, 2]

    # Act
    train, val, test = leave_last_2_split(df)

    # Assert
    assert sorted(val.user_idx) == kept and sorted(test.user_idx) == kept
    assert train.groupby("user_idx").size().to_dict() == {u: lengths[u] - 2 for u in kept}


def test_seq_dataset_left_padded():
    # Arrange
    i1, i2, i3 = 7, 8, 9
    df = pd.DataFrame([(0, i1, 0.0), (0, i2, 1.0), (0, i3, 2.0)], columns=EXPECTED_COLUMNS)

    # Act
    ds = SeqDataset(df, seq_len=SEQ_LEN)
    samples = [(seq.tolist(), int(tgt)) for _, seq, tgt in (ds[k] for k in range(len(ds)))]

    # Assert
    assert samples == [([0, 0, 0, 0, i1], i2), ([0, 0, 0, i1, i2], i3)]


def test_loader_does_not_depend_on_sniffer(inter_file, monkeypatch):
    """
    Given csv.Sniffer.sniff fails
    When load_interactions reads a RecBole .inter file
    Then it still parses it — S3: the legacy loader fell back to delim_whitespace=True, which
    pandas 3 rejects with TypeError, so any sniffer failure crashed loading.
    """
    # Arrange
    n_users, n_items, n_inter = _fixture_counts(inter_file)

    def fail(*args, **kwargs):
        raise csv.Error("sniffer disabled")

    monkeypatch.setattr(csv.Sniffer, "sniff", fail)

    # Act
    df = load_interactions(inter_file)

    # Assert
    assert (df.user_idx.nunique(), df.item_idx.nunique(), len(df)) == (n_users, n_items, n_inter)
