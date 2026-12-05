"""End-to-end run_training on CPU with the synthetic .inter fixture (char.)."""

import json
import math

import pandas as pd
import pytest
import torch

import simdcl.train
from simdcl.data import load_interactions
from simdcl.models import SimDCLDualView
from simdcl.train import cl_lambda, run_training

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
    Then ValueError "empty training loader" is raised before training and neither metrics.csv
    nor best.pt is written — previously 0 samples raised torch's opaque num_samples error and
    1 … batch_size − 1 samples ran without a single optimizer step but still wrote best.pt (T-6).
    """
    # Arrange
    cfg = tiny_cfg.with_overrides(batch_size=EMPTY_LOADER_BATCH_SIZE)
    inter = _write_inter(tmp_path / "small.inter", EMPTY_LOADER_USERS, n_interactions)
    out_dir = tmp_path / "run"

    # Act / Assert
    with pytest.raises(ValueError, match="empty training loader"):
        run_training(cfg, inter, out_dir, CPU)
    assert not (out_dir / "metrics.csv").exists()
    assert not (out_dir / "best.pt").exists()


EXACT_BATCH_USERS = 3
EXACT_BATCH_INTERACTIONS = 6  # -> 9 train samples
EXACT_BATCH_SIZE = 9


def test_loader_with_exactly_batch_size_samples_trains(tiny_cfg, tmp_path):
    """
    Given 9 train samples and batch_size 9 (one full batch, drop_last=True)
    When run_training
    Then it trains (metrics.csv has one row per epoch, best.pt exists) — the T-6 guard rejects
    only fewer samples than batch_size (code review finding T2: the boundary).
    """
    # Arrange
    cfg = tiny_cfg.with_overrides(batch_size=EXACT_BATCH_SIZE)
    inter = _write_inter(tmp_path / "exact.inter", EXACT_BATCH_USERS, EXACT_BATCH_INTERACTIONS)
    out_dir = tmp_path / "run"

    # Act
    run_training(cfg, inter, out_dir, CPU)

    # Assert
    assert len(pd.read_csv(out_dir / "metrics.csv")) == cfg.epochs
    assert (out_dir / "best.pt").is_file()


SCHEDULE_EPOCHS = 2
NO_CL_WARMUP = 0  # epoch 2 is after warm-up, where decay and legacy_rise differ


def test_run_training_uses_cl_schedule(inter_file, tiny_cfg, tmp_path):
    """
    Given cl_schedule="legacy_rise", no CL warm-up and 2 epochs
    When run_training
    Then the logged lambda_cl equals cl_lambda(..., schedule="legacy_rise") per epoch — the
    config field must reach the trainer, not only cl_lambda (not in the T3 Test Plan; added so
    the train_step change has a failing test first).
    """
    # Arrange
    cfg = tiny_cfg.with_overrides(cl_schedule="legacy_rise", cl_warmup_epochs=NO_CL_WARMUP,
                                  epochs=SCHEDULE_EPOCHS)
    out_dir = tmp_path / "run"
    expected = [cl_lambda(e, cfg.epochs, cfg.cl_weight, cfg.cl_warmup_epochs, schedule=cfg.cl_schedule)
                for e in range(1, cfg.epochs + 1)]

    # Act
    run_training(cfg, inter_file, out_dir, CPU)

    # Assert
    assert pd.read_csv(out_dir / "metrics.csv")["lambda_cl"].tolist() == pytest.approx(expected)


NO_SKIPPED_STEPS = 0


def test_metrics_has_amp_columns_on_cpu(inter_file, tiny_cfg, tmp_path):
    """
    Given a 1-epoch CPU run (GradScaler disabled)
    When run_training
    Then metrics.csv has scaler_skipped_steps == 0 and a finite grad_norm_mean — the columns
    exist on every device, so GPU runs can report AMP-skipped steps (SPEC-PHASE-B §2).
    """
    # Arrange
    out_dir = tmp_path / "run"

    # Act
    run_training(tiny_cfg.with_overrides(epochs=1), inter_file, out_dir, CPU)

    # Assert
    metrics = pd.read_csv(out_dir / "metrics.csv")
    assert (metrics["scaler_skipped_steps"] == NO_SKIPPED_STEPS).all()
    assert all(math.isfinite(v) for v in metrics["grad_norm_mean"])


D2_PRESETS = {
    "dualview_full": {},
    "trm_only": {"variant": "trm_only", "cl_weight": 0, "lambda_gnn": 0},
    "gnn_only": {"variant": "gnn_only", "cl_weight": 0, "lambda_trm": 0},
    "simdcl_single": {"variant": "simdcl_single", "lambda_trm": 1.0, "lambda_gnn": 0},
}


@pytest.mark.parametrize("preset", list(D2_PRESETS))
def test_run_training_each_preset(inter_file, tiny_cfg, tmp_path, preset):
    """
    Given each Tier 1 preset (PLAN D2) for 1 epoch on CPU
    When run_training
    Then the train loss is finite and test.json n_params equals the model's trainable
    parameter count — the variants report honest sizes (D10).
    """
    # Arrange
    cfg = tiny_cfg.with_overrides(epochs=1, **D2_PRESETS[preset])
    out_dir = tmp_path / "run"
    n_items = int(load_interactions(inter_file)["item_idx"].max() + 1)
    model = SimDCLDualView(n_items=n_items, cfg=cfg)
    expected_n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Act
    run_training(cfg, inter_file, out_dir, CPU)

    # Assert
    assert all(math.isfinite(v) for v in pd.read_csv(out_dir / "metrics.csv")["train_loss"])
    assert json.loads((out_dir / "test.json").read_text())["n_params"] == expected_n_params
