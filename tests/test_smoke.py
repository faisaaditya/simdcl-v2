"""End-to-end run_training on CPU with the synthetic .inter fixture (char.)."""

import math

import pandas as pd
import pytest
import torch

import simdcl.train
from simdcl.train import run_training

CPU = torch.device("cpu")
OUTPUT_FILES = ("config.json", "metrics.csv", "best.pt", "test.json", "per_user_test.csv")
CPU_MAX_MEM_ALLOC = 0
TEST_EVALUATIONS_PER_RUN = 1


def test_run_training_one_epoch_cpu(inter_file, tiny_cfg, tmp_path):
    # Arrange
    cfg = tiny_cfg.with_overrides(epochs=1)
    out_dir = tmp_path / "run"

    # Act
    run_training(cfg, inter_file, out_dir, CPU)

    # Assert
    assert all((out_dir / name).is_file() for name in OUTPUT_FILES)
    metrics = pd.read_csv(out_dir / "metrics.csv")
    assert all(math.isfinite(v) for v in metrics["train_loss"])
    assert {"epoch_time", "max_mem_alloc"} <= set(metrics.columns)
    assert (metrics["max_mem_alloc"] == CPU_MAX_MEM_ALLOC).all()


def test_run_training_deterministic_cpu(inter_file, tiny_cfg, tmp_path):
    # Arrange
    run_a, run_b = tmp_path / "a", tmp_path / "b"

    # Act
    run_training(tiny_cfg, inter_file, run_a, CPU)
    run_training(tiny_cfg, inter_file, run_b, CPU)

    # Assert — wall-clock time is the only column allowed to differ
    metrics_a = pd.read_csv(run_a / "metrics.csv").drop(columns="epoch_time")
    metrics_b = pd.read_csv(run_b / "metrics.csv").drop(columns="epoch_time")
    pd.testing.assert_frame_equal(metrics_a, metrics_b)


def test_test_split_evaluated_once(inter_file, tiny_cfg, tmp_path, monkeypatch):
    """
    Given evaluate_fullsort wrapped with a call counter
    When run_training runs for 2 epochs
    Then it is called once per validation epoch plus exactly once for test — the notebook
    evaluated test twice (run_paper_training_q1 and run_single_experiment) (S7).
    """
    # Arrange
    calls = []
    original = simdcl.train.evaluate_fullsort

    def counting(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(simdcl.train, "evaluate_fullsort", counting)
    out_dir = tmp_path / "run"

    # Act
    run_training(tiny_cfg.with_overrides(epochs=2), inter_file, out_dir, CPU)

    # Assert
    n_val_epochs = len(pd.read_csv(out_dir / "metrics.csv"))
    assert len(calls) == n_val_epochs + TEST_EVALUATIONS_PER_RUN


EMPTY_LOADER_BATCH_SIZE = 256
EMPTY_LOADER_USERS = 3


def _write_inter(path, n_users, n_interactions):
    lines = ["user_id:token\titem_id:token\ttimestamp:float"]
    lines += [f"u{u}\ti{u * n_interactions + t + 1}\t{float(t)}"
              for u in range(n_users) for t in range(n_interactions)]
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.mark.parametrize("n_interactions", [3, 6], ids=["0_samples", "9_samples"])
def test_empty_loader_raises(tiny_cfg, tmp_path, n_interactions):
    """
    Given 3 users with 3 interactions (0 train samples) or 6 interactions (9 train samples) and
    batch_size 256 with drop_last=True
    When run_training
    Then ValueError "empty training loader" is raised before training and no metrics.csv is
    written — previously 0 samples raised torch's opaque num_samples error and 1 … batch_size − 1
    samples ran without a single optimizer step but still wrote best.pt (T-6).
    """
    # Arrange
    cfg = tiny_cfg.with_overrides(batch_size=EMPTY_LOADER_BATCH_SIZE)
    inter = _write_inter(tmp_path / "small.inter", EMPTY_LOADER_USERS, n_interactions)
    out_dir = tmp_path / "run"

    # Act / Assert
    with pytest.raises(ValueError, match="empty training loader"):
        run_training(cfg, inter, out_dir, CPU)
    assert not (out_dir / "metrics.csv").exists()
