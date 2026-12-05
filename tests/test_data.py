"""Data loading and splitting (notebook cell 5; S3)."""

import csv

import pandas as pd
import pytest
import torch

from simdcl.data import SeqDataset, collate_with_graph, leave_last_2_split, load_interactions
from simdcl.graph import batch_graph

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


def test_missing_user_column_raises(tmp_path):
    # Arrange
    path = tmp_path / "no_user.inter"
    path.write_text("customer:token\titem_id:token\ttimestamp:float\nc1\ti1\t1.0\n")

    # Act / Assert
    with pytest.raises(ValueError, match="Cannot find user/item columns"):
        load_interactions(path)


# Interleaved users, no time column. Single-digit item tokens so the categorical (lexicographic)
# item_idx order equals the digit order: i1 -> 1, i2 -> 2, i3 -> 3.
NO_TIME_ROWS = [("ua", "i3"), ("ub", "i1"), ("ua", "i1"), ("ub", "i2"), ("ua", "i2")]
EXPECTED_BY_USER = {  # user token -> (item_idx in file order, original row indices)
    "ua": ([3, 1, 2], [0, 2, 4]),
    "ub": ([1, 2], [1, 3]),
}


def test_missing_time_column_synthesizes_timestamp(tmp_path):
    """
    Given a .inter file with only user and item columns and interleaved users
    When load_interactions
    Then timestamp is the original row index and each user's items keep their file order — the
    file order is the only time information left (T-9).
    """
    # Arrange
    path = tmp_path / "no_time.inter"
    path.write_text("user_id:token\titem_id:token\n" + "".join(f"{u}\t{i}\n" for u, i in NO_TIME_ROWS))
    user_idx = {u: code for code, u in enumerate(sorted(EXPECTED_BY_USER))}

    # Act
    df = load_interactions(path)

    # Assert
    for user, (items, rows) in EXPECTED_BY_USER.items():
        g = df[df.user_idx == user_idx[user]]
        assert g.item_idx.tolist() == items
        assert g.timestamp.tolist() == rows


COLLATE_DF = pd.DataFrame({"user_idx": [0] * 4 + [1] * 6,
                           "item_idx": [1, 2, 1, 3, 4, 5, 4, 4, 6, 2],
                           "timestamp": range(10)})
CPU = torch.device("cpu")


def test_collate_graph_matches_batch_graph():
    """
    Given SeqDataset samples (left padding, a repeated item)
    When collate_with_graph stacks them, as a DataLoader worker would
    Then u/seq/tgt equal the default collate and the graph equals batch_graph(seq), and every
    tensor is on the CPU — forked workers must not touch CUDA (phase B T11).
    """
    # Arrange
    ds = SeqDataset(COLLATE_DF, SEQ_LEN)
    samples = [ds[i] for i in range(len(ds))]

    # Act
    u, seq, tgt, graph = collate_with_graph(samples)

    # Assert
    expected = torch.utils.data.default_collate(samples)
    assert all(torch.equal(a, b) for a, b in zip((u, seq, tgt), expected))
    assert all(torch.equal(a, b) for a, b in zip(graph, batch_graph(seq)))
    assert all(t.device == CPU for t in (u, seq, tgt, *graph))
