"""Full-sort evaluation (notebook cell 15; S4)."""

import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch import nn

from simdcl.config import Config
from simdcl.data import leave_last_2_split, load_interactions
from simdcl.evaluate import BLOCKED_SCORE, evaluate_fullsort

N_ITEMS = 20
TARGET = 2
TARGET_SCORE = 100.0
SEEN_SCORE = 50.0
HISTORY = [1, 2, 3, TARGET]  # test target 2 was already seen at position 1
CPU = torch.device("cpu")
BASE_JSON = Path(__file__).resolve().parents[1] / "configs" / "base.json"


class FixedScoreModel(nn.Module):
    """Stub recommender: the same scores for every user, PAD blocked as in SimDCLDualView."""

    def __init__(self):
        super().__init__()
        score = torch.tensor([float(N_ITEMS - i) for i in range(N_ITEMS)])
        score[0] = BLOCKED_SCORE
        score[1] = score[3] = SEEN_SCORE
        score[TARGET] = TARGET_SCORE
        self.register_buffer("score", score)

    def forward(self, seq):
        rep = torch.zeros(seq.size(0), 1)
        return rep, rep, rep

    def rec_logits(self, seq_repr):
        return self.score.expand(seq_repr.size(0), -1).clone()


def _frames(histories):
    history = pd.DataFrame(
        [(u, item) for u, items in histories.items() for item in items], columns=["user_idx", "item_idx"]
    )
    split = pd.DataFrame([(u, items[-1]) for u, items in histories.items()], columns=["user_idx", "item_idx"])
    return split, history


def test_exclude_seen_true_blocks_repeat(tiny_cfg):
    """
    Given a test target that is already in the user's history and scored highest
    When evaluate_fullsort with exclude_seen=True (thesis behavior)
    Then the target is blocked and ranks below the 16 unblocked items, so HR@10 = NDCG@10 = 0 —
    repeat targets can never be hit in this mode (S4).
    """
    # Arrange
    cfg = tiny_cfg.with_overrides(exclude_seen=True)
    split, history = _frames({0: HISTORY})

    # Act
    res = evaluate_fullsort(FixedScoreModel(), split, history, cfg, CPU)

    # Assert
    assert res.hr[10] == 0.0
    assert res.ndcg[10] == 0.0


def test_exclude_seen_false_allows_repeat(tiny_cfg):
    # Arrange
    TOP_RANK = 1
    cfg = tiny_cfg.with_overrides(exclude_seen=False)
    split, history = _frames({0: HISTORY})

    # Act
    res = evaluate_fullsort(FixedScoreModel(), split, history, cfg, CPU)

    # Assert
    assert res.hr[5] == 1.0
    assert res.ndcg[5] == pytest.approx(1.0)
    assert res.per_user["rank"].tolist() == [TOP_RANK]


def test_per_user_rows(tiny_cfg):
    # Arrange
    histories = {0: HISTORY, 1: [4, 5, 6], 2: [7, 8, 9, 10]}
    expected_columns = ["user_idx", "rank"] + [f"ndcg@{k}" for k in tiny_cfg.topks]
    split, history = _frames(histories)

    # Act
    res = evaluate_fullsort(FixedScoreModel(), split, history, tiny_cfg, CPU)

    # Assert
    assert list(res.per_user.columns) == expected_columns
    assert sorted(res.per_user["user_idx"]) == sorted(histories)


def test_config_default_exclude_seen_true():
    # Act
    base = json.loads(BASE_JSON.read_text())

    # Assert: default = thesis behavior
    assert Config().exclude_seen is True
    assert base["exclude_seen"] is True


def test_exclude_seen_true_keeps_unseen_target(tiny_cfg):
    """
    Given a test target the user has not seen before, scored highest
    When evaluate_fullsort with exclude_seen=True (thesis default)
    Then it ranks first — only hist[:-1] may be blocked; blocking the target itself would give
    HR = 0 for every user in the default mode.
    """
    # Arrange
    TOP_RANK = 1
    cfg = tiny_cfg.with_overrides(exclude_seen=True)
    split, history = _frames({0: [1, 3, 4, TARGET]})

    # Act
    res = evaluate_fullsort(FixedScoreModel(), split, history, cfg, CPU)

    # Assert
    assert res.per_user["rank"].tolist() == [TOP_RANK]


SINGLE_ITEM_HISTORY = [5]
EVALUATED_USERS = 1


def test_short_history_user_not_counted(tiny_cfg):
    """
    Given one user with a single history item and one whose unseen target ranks first
    When evaluate_fullsort
    Then HR@k = 1.0 for every k and per_user has one row — users with fewer than 2 items have
    no input sequence and are left out of the HR/NDCG denominator, not counted as misses (T-5).
    """
    # Arrange
    split, history = _frames({0: SINGLE_ITEM_HISTORY, 1: [1, 3, 4, TARGET]})

    # Act
    res = evaluate_fullsort(FixedScoreModel(), split, history, tiny_cfg, CPU)

    # Assert
    assert all(res.hr[k] == 1.0 for k in tiny_cfg.topks)
    assert len(res.per_user) == EVALUATED_USERS


def test_empty_split_returns_zero(tiny_cfg):
    # Arrange
    expected_columns = ["user_idx", "rank"] + [f"ndcg@{k}" for k in tiny_cfg.topks]
    split = pd.DataFrame(columns=["user_idx", "item_idx"])
    _, history = _frames({0: HISTORY})

    # Act
    res = evaluate_fullsort(FixedScoreModel(), split, history, tiny_cfg, CPU)

    # Assert
    assert all(res.hr[k] == 0.0 and res.ndcg[k] == 0.0 for k in tiny_cfg.topks)
    assert res.per_user.empty
    assert list(res.per_user.columns) == expected_columns


@pytest.fixture
def split_with_history(inter_file):
    """(test_df, full history) as run_training evaluates the test split."""
    train_df, val_df, test_df = leave_last_2_split(load_interactions(inter_file))
    return test_df, pd.concat([train_df, val_df, test_df]).reset_index(drop=True)


def _assert_same_result(a, b):
    assert a.hr == b.hr
    assert a.ndcg == b.ndcg
    pd.testing.assert_frame_equal(a.per_user, b.per_user)


def test_repr_fn_none_matches_default(tiny_model, tiny_cfg, split_with_history):
    """
    Given tiny_model and the test split of the synthetic data
    When evaluated without repr_fn and with repr_fn=None
    Then hr, ndcg and per_user are identical — the new argument leaves the default protocol alone.
    """
    # Arrange
    test_df, history = split_with_history

    # Act
    default = evaluate_fullsort(tiny_model, test_df, history, tiny_cfg, CPU)
    explicit_none = evaluate_fullsort(tiny_model, test_df, history, tiny_cfg, CPU, repr_fn=None)

    # Assert
    _assert_same_result(default, explicit_none)


def test_repr_fn_identity_forward_matches(tiny_model, tiny_cfg, split_with_history):
    """
    Given repr_fn returning the model's own forward()[0]
    When the test split is evaluated
    Then the result is identical to the default — branch_eval's fused mode reproduces test.json.
    """
    # Arrange
    test_df, history = split_with_history

    # Act
    default = evaluate_fullsort(tiny_model, test_df, history, tiny_cfg, CPU)
    identity = evaluate_fullsort(tiny_model, test_df, history, tiny_cfg, CPU,
                                 repr_fn=lambda model, seq: model.forward(seq)[0])

    # Assert
    _assert_same_result(default, identity)


def test_repr_fn_output_used_for_scoring(tiny_model, tiny_cfg, split_with_history):
    """
    Given repr_fn returning the negated forward()[0]
    When the test split is evaluated
    Then hr, ndcg and per_user differ from the default — the scores come from repr_fn's output.
    """
    # Arrange
    test_df, history = split_with_history

    # Act
    default = evaluate_fullsort(tiny_model, test_df, history, tiny_cfg, CPU)
    negated = evaluate_fullsort(tiny_model, test_df, history, tiny_cfg, CPU,
                                repr_fn=lambda model, seq: -model.forward(seq)[0])

    # Assert
    assert negated.hr != default.hr
    assert negated.ndcg != default.ndcg
    assert not negated.per_user.equals(default.per_user)
