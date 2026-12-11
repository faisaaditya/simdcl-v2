"""CL weight schedule cl_lambda (B5), early stopping (notebook cell 13), Trainer CL branch
selection (phase B PLAN D4)."""

import contextlib
import json
import signal

import pandas as pd
import pytest
import torch

import simdcl.models
import simdcl.train
from simdcl.config import Config
from simdcl.data import leave_last_2_split, load_interactions
from simdcl.evaluate import evaluate_fullsort
from simdcl.models import SimDCLDualView
from simdcl.train import EarlyStopping, Trainer, cl_lambda, evaluate_checkpoint, run_training

TOTAL = 30
WARMUP = 2
BASE = 0.1  # cl_weight, PLAN D6
AFTER_WARMUP = range(WARMUP + 1, TOTAL + 1)


@pytest.mark.parametrize("epoch", range(WARMUP + 1))
def test_cl_lambda_warmup_unchanged(epoch):
    # Act
    lam = cl_lambda(epoch, TOTAL, base=BASE, warmup=WARMUP)

    # Assert
    assert lam == pytest.approx(BASE * epoch / WARMUP)


@pytest.mark.parametrize("epoch", AFTER_WARMUP)
def test_cl_lambda_never_exceeds_base_after_warmup(epoch):
    """
    Given an epoch after warm-up
    When cl_lambda
    Then it is strictly below base — strict on purpose: the legacy rising schedule reaches
    exactly base at epoch = total and would pass with <= (B5).
    """
    # Act
    lam = cl_lambda(epoch, TOTAL, base=BASE, warmup=WARMUP)

    # Assert
    assert lam < BASE


def test_cl_lambda_decreases_monotonically_after_warmup():
    """
    Given epochs warmup..total
    When cl_lambda is evaluated for each
    Then every value is strictly smaller than the previous one — thesis §3.11 specifies
    warm-up + cosine *decay*; the legacy schedule rose again after warm-up (B5).
    """
    # Act
    lams = [cl_lambda(e, TOTAL, base=BASE, warmup=WARMUP) for e in range(WARMUP, TOTAL + 1)]

    # Assert
    assert all(later < earlier for earlier, later in zip(lams, lams[1:]))


def test_cl_lambda_reaches_zero_at_last_epoch():
    # Act
    lam = cl_lambda(TOTAL, TOTAL, base=BASE, warmup=WARMUP)

    # Assert
    assert lam == pytest.approx(0.0, abs=1e-12)


ALL_EPOCHS = range(TOTAL + 1)


def test_cl_lambda_decay_is_default():
    """
    Given epochs 0..total
    When cl_lambda is called without schedule and with schedule="decay"
    Then the values are identical — the default must stay the phase A (B5-fixed) schedule.
    """
    # Act
    default = [cl_lambda(e, TOTAL, BASE, WARMUP) for e in ALL_EPOCHS]
    decay = [cl_lambda(e, TOTAL, BASE, WARMUP, schedule="decay") for e in ALL_EPOCHS]

    # Assert
    assert default == decay


LEGACY_RISE = "legacy_rise"


def test_cl_lambda_legacy_rise():
    """
    Given schedule="legacy_rise"
    When cl_lambda is evaluated for epochs 0..total
    Then warm-up equals the default, values strictly rise after warm-up and reach base at
    epoch == total — the notebook's base·(1−cos(πx))/2 (cell 13), kept as an option to measure
    the B5 effect in phase C.
    """
    # Act
    legacy = [cl_lambda(e, TOTAL, BASE, WARMUP, schedule=LEGACY_RISE) for e in ALL_EPOCHS]
    default = [cl_lambda(e, TOTAL, BASE, WARMUP) for e in ALL_EPOCHS]

    # Assert
    assert legacy[: WARMUP + 1] == default[: WARMUP + 1]
    after = legacy[WARMUP + 1:]
    assert all(later > earlier for earlier, later in zip(after, after[1:]))
    assert legacy[TOTAL] == pytest.approx(BASE)


UNKNOWN_SCHEDULE = "x"


@pytest.mark.parametrize("epoch", [0, TOTAL], ids=["warmup", "after_warmup"])
def test_cl_lambda_unknown_schedule_raises(epoch):
    """
    Given an unknown schedule name
    When cl_lambda is called during or after warm-up
    Then ValueError — an unknown name silently falling back to "decay" is the same bug class as
    the B6 silent fallback (added after T3 review).
    """
    # Act / Assert
    with pytest.raises(ValueError, match="schedule"):
        cl_lambda(epoch, TOTAL, BASE, WARMUP, schedule=UNKNOWN_SCHEDULE)


PATIENCE = 2


def test_early_stopping_triggers_after_patience():
    # Arrange
    es = EarlyStopping(patience=PATIENCE)

    # Act
    flags = [es(score) for score in (0.1, 0.1, 0.1)]

    # Assert: first score sets best, then PATIENCE non-improving scores stop training
    assert flags == [False, False, True]


def test_early_stopping_resets_on_improvement():
    # Arrange
    es = EarlyStopping(patience=PATIENCE)

    # Act
    flags = [es(score) for score in (0.1, 0.1, 0.2, 0.2)]

    # Assert
    assert flags == [False, False, False, False]


CPU = torch.device("cpu")
N_ITEMS = 41
STEP_SEQ = [[0, 0, 1, 2, 3], [0, 4, 5, 6, 7], [1, 2, 3, 4, 5], [0, 0, 0, 8, 9],
            [0, 0, 10, 11, 12], [0, 13, 14, 15, 16], [17, 18, 19, 20, 21], [0, 0, 0, 22, 23]]
STEP_TGT = [4, 8, 6, 10, 13, 17, 22, 24]
FIRST_EPOCH = 1
PRESETS = {
    "trm_only": {"variant": "trm_only", "cl_weight": 0, "lambda_gnn": 0},
    "gnn_only": {"variant": "gnn_only", "cl_weight": 0, "lambda_trm": 0},
    "simdcl_single": {"variant": "simdcl_single", "lambda_trm": 1.0, "lambda_gnn": 0},
    "dualview_no_cl": {"cl_weight": 0},
    "cl_gnn_only": {"lambda_trm": 0, "lambda_gnn": 1.0},
}


@pytest.fixture
def call_counts(monkeypatch):
    """Counts calls of the augment and goaa functions the Trainer uses (behavior unchanged)."""
    counts = {"augment": 0, "goaa": 0}
    for name in counts:
        original = getattr(simdcl.train, name)

        def counting(*args, _name=name, _original=original, **kwargs):
            counts[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(simdcl.train, name, counting)
    return counts


def _train_step(cfg, epoch=FIRST_EPOCH):
    torch.manual_seed(0)
    model = SimDCLDualView(n_items=N_ITEMS, cfg=cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    trainer = Trainer(model, optimizer, scaler, cfg, CPU)
    return trainer.train_step(torch.tensor(STEP_SEQ), torch.tensor(STEP_TGT), epoch)


@pytest.mark.parametrize("preset", ["trm_only", "gnn_only", "dualview_no_cl"])
def test_no_cl_configs_skip_augment_and_goaa(tiny_cfg, call_counts, preset):
    """
    Given a config whose static CL weights are all zero (trm_only, gnn_only, dualview_full with
    cl_weight=0)
    When one train_step runs
    Then neither augment nor GOAA is called and both CL terms are 0 — the work would be
    multiplied by 0 anyway, and single-branch variants have no second branch to encode (D4).
    """
    # Act
    out = _train_step(tiny_cfg.with_overrides(**PRESETS[preset]))

    # Assert
    assert call_counts == {"augment": 0, "goaa": 0}
    assert out["cl_trm"] == 0.0
    assert out["cl_gnn"] == 0.0


ONE_CALL = 1


def test_cl_gnn_only_skips_goaa(tiny_cfg, call_counts):
    """
    Given dualview_full with lambda_trm=0, lambda_gnn=1 (cl_gnn_only ablation)
    When one train_step runs
    Then augment is called once, GOAA never (it only serves the TRM view) and cl_gnn > 0 (D4).
    """
    # Act
    out = _train_step(tiny_cfg.with_overrides(**PRESETS["cl_gnn_only"]))

    # Assert
    assert call_counts == {"augment": ONE_CALL, "goaa": 0}
    assert out["cl_gnn"] > 0.0


def test_skip_uses_static_weight_not_epoch_lambda(tiny_cfg, call_counts):
    """
    Given dualview_full defaults with 30 epochs (warm-up 2)
    When train_step runs at epoch 30, where the decaying λ_CL is 0 (B5)
    Then GOAA is still called — the skip decision uses the static weights only, so the RNG
    stream does not change at the last epoch (D4).
    """
    # Arrange
    cfg = tiny_cfg.with_overrides(epochs=TOTAL)

    # Act
    out = _train_step(cfg, epoch=TOTAL)

    # Assert
    assert out["lambda_cl"] == 0.0  # setup check: epoch 30 really has λ_CL = 0
    assert call_counts["goaa"] == ONE_CALL


def test_simdcl_single_trains_trm_cl_only(tiny_cfg, call_counts):
    # Act
    out = _train_step(tiny_cfg.with_overrides(**PRESETS["simdcl_single"]))

    # Assert
    assert call_counts["goaa"] == ONE_CALL
    assert out["cl_trm"] > 0.0
    assert out["cl_gnn"] == 0.0


EVAL_ONLY_FILES = ("config.json", "test.json", "per_user_test.csv")


def _load_model(cfg, inter_file, ckpt):
    df = load_interactions(inter_file)
    model = SimDCLDualView(n_items=int(df["item_idx"].max() + 1), cfg=cfg)
    model.load_state_dict(torch.load(ckpt, map_location=CPU, weights_only=True))
    return model, leave_last_2_split(df)


def test_evaluate_checkpoint_matches_manual(inter_file, tiny_cfg, tmp_path):
    """
    Given the best.pt of a 1-epoch CPU run and its config with exclude_seen=False
    When evaluate_checkpoint
    Then test.json HR/NDCG equal evaluate_fullsort on the same loaded model and data, n_params
    equals the source run's, there is no saved_epoch (nothing was trained), and config.json
    records exclude_seen=False — Tier 3 re-evaluates Tier 1 checkpoints without retraining (D13).
    """
    # Arrange
    src, out = tmp_path / "src", tmp_path / "eval"
    run_training(tiny_cfg.with_overrides(epochs=1), inter_file, src, CPU)
    cfg = Config.from_json(src / "config.json").with_overrides(exclude_seen=False)
    model, (train_df, val_df, test_df) = _load_model(cfg, inter_file, src / "best.pt")
    history = pd.concat([train_df, val_df, test_df]).reset_index(drop=True)
    expected = evaluate_fullsort(model, test_df, history, cfg, CPU)

    # Act
    evaluate_checkpoint(cfg, inter_file, src / "best.pt", out, CPU)

    # Assert
    assert all((out / name).is_file() for name in EVAL_ONLY_FILES)
    test = json.loads((out / "test.json").read_text())
    assert test["hr"] == {str(k): v for k, v in expected.hr.items()}
    assert test["ndcg"] == {str(k): v for k, v in expected.ndcg.items()}
    assert test["n_params"] == json.loads((src / "test.json").read_text())["n_params"]
    assert "saved_epoch" not in test
    assert json.loads((out / "config.json").read_text())["exclude_seen"] is False


def test_evaluate_checkpoint_missing_file_raises(inter_file, tiny_cfg, tmp_path):
    """
    Given a nonexistent checkpoint path
    When evaluate_checkpoint
    Then FileNotFoundError is raised and out_dir is not created — a failed eval-only run must
    not leave a config.json that looks like a started run (added after T6a review).
    """
    # Arrange
    out = tmp_path / "eval"

    # Act / Assert
    with pytest.raises(FileNotFoundError):
        evaluate_checkpoint(tiny_cfg, inter_file, tmp_path / "missing.pt", out, CPU)
    assert not out.exists()


SAVED_EPOCH_RUN_EPOCHS = 3
SAVE_MIN_IMPROVEMENT = 1e-8  # run_training saves only on a strict improvement of val HR@10


def _last_saved_epoch(metrics):
    best, saved = -1.0, None
    for row in metrics.itertuples():
        if row.val_hr10 > best + SAVE_MIN_IMPROVEMENT:
            best, saved = row.val_hr10, row.epoch
    return saved


def test_saved_epoch_matches_checkpoint(inter_file, tiny_cfg, tmp_path):
    """
    Given a 3-epoch CPU run
    When test.json is read
    Then saved_epoch is the epoch of the last torch.save (last strict val HR@10 improvement) and
    evaluating best.pt on val reproduces that epoch's val metrics — the runner reports it as
    best_epoch, which can differ from the argmax of val_hr10 when early stopping breaks before
    saving (F9).
    """
    # Arrange
    cfg = tiny_cfg.with_overrides(epochs=SAVED_EPOCH_RUN_EPOCHS)
    out = tmp_path / "run"

    # Act
    run_training(cfg, inter_file, out, CPU)

    # Assert
    metrics = pd.read_csv(out / "metrics.csv")
    saved_epoch = json.loads((out / "test.json").read_text())["saved_epoch"]
    assert saved_epoch == _last_saved_epoch(metrics)
    model, (train_df, val_df, _) = _load_model(cfg, inter_file, out / "best.pt")
    val = evaluate_fullsort(model, val_df, pd.concat([train_df, val_df]).reset_index(drop=True), cfg, CPU)
    row = metrics.set_index("epoch").loc[saved_epoch]
    assert all(val.hr[k] == row[f"val_hr{k}"] and val.ndcg[k] == row[f"val_ndcg{k}"] for k in cfg.topks)


EARLY_STOP_MAX_EPOCHS = 20
EARLY_STOP_PATIENCE = 1


def test_early_stopped_run_reports_saved_epoch(inter_file, tiny_cfg, tmp_path):
    """
    Given patience 1 and up to 20 epochs on the tiny data
    When run_training stops early
    Then metrics.csv ends before the epoch limit and test.json's saved_epoch is the epoch of the
    last torch.save, not the last epoch run (F9; code review finding T3: early stopping end to end).
    """
    # Arrange
    cfg = tiny_cfg.with_overrides(epochs=EARLY_STOP_MAX_EPOCHS, patience=EARLY_STOP_PATIENCE)
    out = tmp_path / "run"

    # Act
    run_training(cfg, inter_file, out, CPU)

    # Assert
    metrics = pd.read_csv(out / "metrics.csv")
    assert len(metrics) < EARLY_STOP_MAX_EPOCHS  # setup check: early stopping fired
    assert json.loads((out / "test.json").read_text())["saved_epoch"] == _last_saved_epoch(metrics)


TIMING_COLUMNS = ["epoch_time", "max_mem_alloc"]  # wall clock / CUDA only: not compared
WORKERS = 2
FORK_HANG_TIMEOUT_S = 120  # the 0-vs-2 workers test takes a few seconds on CPU


@contextlib.contextmanager
def _fail_if_hung(seconds):
    """Raise TimeoutError instead of hanging the whole suite (code review T9): DataLoader workers
    are forked from the multi-threaded pytest process, which Python warns may deadlock. The
    DataLoader polls its queue with a timeout, so the SIGALRM handler gets to run."""
    def on_alarm(signum, frame):
        raise TimeoutError(f"no progress after {seconds} s: possible fork deadlock in DataLoader workers")

    previous = signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def test_optimized_matches_reference_validation_metrics(tiny_cfg, inter_file, tmp_path, monkeypatch):
    """
    Given tiny_cfg on CPU with the same seed, trained once with loader_workers = 0 and once with 2
    When run_training finishes both
    Then every metrics.csv column except timing is identical (validation HR/NDCG at every k,
    losses, lambda, lr, grad norm) — moving the seq graph into DataLoader workers must not change
    any number (SPEC §4, phase B T11) — and with workers the main process builds fewer graphs
    (spy on simdcl.models.batch_graph, behavior unchanged), so the worker path really ran.
    """
    # Arrange
    calls = {"n": 0}
    original = simdcl.models.batch_graph

    def counting(seq, **kwargs):
        calls["n"] += 1
        return original(seq, **kwargs)

    monkeypatch.setattr(simdcl.models, "batch_graph", counting)

    # Act
    run_training(tiny_cfg, inter_file, tmp_path / "w0", torch.device("cpu"))
    calls_reference, calls["n"] = calls["n"], 0
    with _fail_if_hung(FORK_HANG_TIMEOUT_S):
        run_training(tiny_cfg.with_overrides(loader_workers=WORKERS), inter_file, tmp_path / "w2",
                     torch.device("cpu"))

    # Assert
    reference = pd.read_csv(tmp_path / "w0" / "metrics.csv").drop(columns=TIMING_COLUMNS)
    optimized = pd.read_csv(tmp_path / "w2" / "metrics.csv").drop(columns=TIMING_COLUMNS)
    pd.testing.assert_frame_equal(optimized, reference, check_exact=True)
    assert calls["n"] < calls_reference


DISK_FULL = "injected per_user_test.csv write failure"


def test_test_json_written_last(tiny_cfg, inter_file, tmp_path, monkeypatch):
    """
    Given a run whose per_user_test.csv write fails (disk full, kill)
    When run_training raises
    Then test.json does not exist — test.json is the runner's "finished" marker, so it must be
    written after every other output (code review finding C3).
    """
    # Arrange
    original_to_csv = pd.DataFrame.to_csv

    def failing_to_csv(self, path=None, *args, **kwargs):
        if path is not None and str(path).endswith("per_user_test.csv"):
            raise OSError(DISK_FULL)
        return original_to_csv(self, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", failing_to_csv)

    # Act
    with pytest.raises(OSError, match=DISK_FULL):
        run_training(tiny_cfg, inter_file, tmp_path, torch.device("cpu"))

    # Assert
    assert not (tmp_path / "test.json").exists()
