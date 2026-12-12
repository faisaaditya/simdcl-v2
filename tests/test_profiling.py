"""Epoch profiler and GOAA gradient check (phase B PLAN T9). CPU only."""

import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import simdcl.contrastive
import simdcl.graph
import simdcl.models
import simdcl.train
from simdcl.augment import augment
from simdcl.profiling import goaa_check_run, goaa_grad_check, profile_epoch
from simdcl.train import run_training

CPU = torch.device("cpu")
N_BATCHES = 2
GRAPH_CALLS_PER_STEP = 2  # forward_gnn(seq) + forward_gnn(seq_aug)


def test_graph_time_only_in_train_window(tiny_cfg, inter_file):
    """
    Given dualview_full defaults and 2 batches on CPU, where the validation pass also calls
    batch_graph (once per eval user batch)
    When profile_epoch
    Then graph_calls = 2 × n_batches — graph building is attributed to the train step only, and
    eval calls count toward eval_val (SPEC §4).
    """
    # Act
    res = profile_epoch(tiny_cfg, inter_file, CPU, n_batches=N_BATCHES)

    # Assert
    assert res["graph_calls"] == GRAPH_CALLS_PER_STEP * N_BATCHES


@pytest.mark.parametrize("backend", ["python", "torch"])
def test_graph_time_attributed_to_graph(tiny_cfg, inter_file, monkeypatch, backend):
    """
    Given graph_backend python or torch and 2 batches on CPU
    When profile_epoch runs
    Then graph building is timed and counted in "graph" (2 calls per step), and the torch backend
    really ran only for "torch" — the profiler wraps simdcl.models.batch_graph, the single dispatch
    point, so the E3 breakdown compares both backends in the same category (phase E PLAN D2).
    """
    # Arrange
    torch_calls = {"n": 0}
    original = simdcl.graph.batch_graph_torch

    def counting(seq):
        torch_calls["n"] += 1
        return original(seq)

    monkeypatch.setattr(simdcl.graph, "batch_graph_torch", counting)
    cfg = tiny_cfg.with_overrides(graph_backend=backend)

    # Act
    res = profile_epoch(cfg, inter_file, CPU, n_batches=N_BATCHES)

    # Assert
    assert res["graph_calls"] == GRAPH_CALLS_PER_STEP * N_BATCHES
    assert res["graph"] > 0
    assert (torch_calls["n"] > 0) == (backend == "torch")


STEP_SEGMENTS = ("data_loading", "graph", "augment", "goaa", "forward", "backward_optimizer")
ALL_KEYS = {*STEP_SEGMENTS, "eval_val", "total", "n_batches", "graph_calls"}


def test_profile_segments_present_nonnegative(tiny_cfg, inter_file):
    # Act
    res = profile_epoch(tiny_cfg, inter_file, CPU, n_batches=N_BATCHES)

    # Assert
    assert set(res) == ALL_KEYS
    assert all(res[k] >= 0 for k in ALL_KEYS)
    assert res["total"] >= sum(res[k] for k in STEP_SEGMENTS)


INJECTED_ERROR = "injected train_step failure"


def _wrapped_names_are_originals():
    return (simdcl.train.goaa is simdcl.contrastive.goaa
            and simdcl.train.augment is augment
            and simdcl.models.batch_graph is simdcl.graph.batch_graph)


@pytest.mark.parametrize("fails", [False, True], ids=["normal", "raises"])
def test_wrappers_restored(tiny_cfg, inter_file, monkeypatch, fails):
    """
    Given a profiling call that finishes, or one whose train step raises midway
    When profile_epoch returns or raises
    Then simdcl.train.goaa, simdcl.train.augment and simdcl.models.batch_graph are the original
    objects again — a leaked timing wrapper would silently slow every later training run.
    """
    # Arrange
    if fails:
        def fail(*args, **kwargs):
            raise RuntimeError(INJECTED_ERROR)
        monkeypatch.setattr(simdcl.train.Trainer, "train_step", fail)

    # Act
    if fails:
        with pytest.raises(RuntimeError, match=INJECTED_ERROR):
            profile_epoch(tiny_cfg, inter_file, CPU, n_batches=N_BATCHES)
    else:
        profile_epoch(tiny_cfg, inter_file, CPU, n_batches=N_BATCHES)

    # Assert
    assert _wrapped_names_are_originals()


GRAD_SEQ = [[0, 0, 1, 2, 3], [0, 4, 5, 6, 7], [1, 2, 3, 4, 5], [0, 0, 0, 8, 9]]


def test_goaa_grad_check_cpu(tiny_model, tiny_cfg):
    """
    Given tiny_model and a batch on CPU
    When goaa_grad_check
    Then "off" (fp32) reports a finite GOAA gradient norm and a zero fraction in [0, 1], and "on"
    (CUDA autocast) is None on CPU — manual check 2 (gradient underflow under AMP) needs a GPU.
    """
    # Act
    res = goaa_grad_check(tiny_model, torch.tensor(GRAD_SEQ), tiny_cfg, CPU)

    # Assert
    assert math.isfinite(res["off"]["grad_norm"])
    assert 0.0 <= res["off"]["zero_frac"] <= 1.0
    assert res["on"] is None


PROFILE_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "profile_epoch.py"
EXIT_OK = 0


def test_profile_epoch_help_subprocess(tmp_path):
    """
    Given the venv interpreter and a CWD outside the repo
    When scripts/profile_epoch.py --help runs
    Then it exits 0 — the script finds src/ itself (D5). Not in the T9 Test Plan; added so the
    script has a failing test first.
    """
    # Act
    result = subprocess.run([sys.executable, str(PROFILE_SCRIPT), "--help"], cwd=tmp_path,
                            capture_output=True, text=True)

    # Assert
    assert result.returncode == EXIT_OK, result.stderr
    assert "--batches" in result.stdout
    assert "--checkpoint" in result.stdout


def test_profile_epoch_help_lists_overrides_and_tag(tmp_path):
    # Act
    result = subprocess.run([sys.executable, str(PROFILE_SCRIPT), "--help"], cwd=tmp_path,
                            capture_output=True, text=True)

    # Assert
    assert result.returncode == EXIT_OK, result.stderr
    assert "--overrides" in result.stdout and "--tag" in result.stdout


@pytest.fixture
def profile_cli():
    """scripts/profile_epoch.py loaded as a module (its helpers run in-process)."""
    spec = importlib.util.spec_from_file_location("profile_epoch_cli", PROFILE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROFILE_DS, PROFILE_VARIANT, PROFILE_TAG = "ml-1m", "dualview_full", "e3_torch_1"


def test_profile_path_without_tag_keeps_phase_b_path(profile_cli):
    # Act
    path = profile_cli.profile_path(PROFILE_DS, PROFILE_VARIANT, None)

    # Assert
    assert path == profile_cli.RESULTS_ROOT / "profile" / f"{PROFILE_DS}_{PROFILE_VARIANT}.json"


def test_profile_path_with_tag_does_not_overwrite_baseline(profile_cli):
    """
    Given a tag
    When the output path is built
    Then it is <dataset>_<variant>__<tag>.json — tagged E3 profiles must not overwrite the phase B
    baseline file <dataset>_<variant>.json (phase E PLAN D6).
    """
    # Act
    path = profile_cli.profile_path(PROFILE_DS, PROFILE_VARIANT, PROFILE_TAG)

    # Assert
    assert path.name == f"{PROFILE_DS}_{PROFILE_VARIANT}__{PROFILE_TAG}.json"
    assert path.parent == profile_cli.RESULTS_ROOT / "profile"


def test_goaa_grad_check_zero_frac_nonpad(tiny_model, tiny_cfg):
    """
    Given a batch with left padding on CPU (fp32)
    When goaa_grad_check
    Then zero_frac_nonpad (non-PAD positions of the view only) is 0 while zero_frac (all
    elements) is > 0 — PAD positions always have zero gradient (S1), so only the non-PAD
    fraction can reveal fp16 underflow under AMP (manual check 2, added after T9 review).
    """
    # Act
    off = goaa_grad_check(tiny_model, torch.tensor(GRAD_SEQ), tiny_cfg, CPU)["off"]

    # Assert
    assert off["zero_frac_nonpad"] == 0.0
    assert off["zero_frac"] > 0.0


def test_goaa_check_run_loads_checkpoint(tiny_cfg, inter_file, tmp_path):
    """
    Given the best.pt of a 2-epoch CPU run
    When goaa_check_run with and without that checkpoint
    Then both report a finite fp32 gradient norm and they differ — the check runs on the trained
    weights, not only on a fresh model (manual check 2, added after T9 review).
    """
    # Arrange
    run_training(tiny_cfg, inter_file, tmp_path / "run", CPU)

    # Act
    fresh = goaa_check_run(tiny_cfg, inter_file, CPU)
    trained = goaa_check_run(tiny_cfg, inter_file, CPU, ckpt=tmp_path / "run" / "best.pt")

    # Assert
    assert math.isfinite(fresh["off"]["grad_norm"]) and math.isfinite(trained["off"]["grad_norm"])
    assert trained["off"]["grad_norm"] != fresh["off"]["grad_norm"]


WORKERS = 2


def test_profile_epoch_rejects_loader_workers(tiny_cfg, inter_file):
    """
    Given a config with loader_workers = 2
    When profile_epoch
    Then ValueError naming loader_workers — the profiler times the in-step graph path
    (workers = 0) only, and must not silently profile another path than the config describes
    (code review finding Q1).
    """
    # Act / Assert
    with pytest.raises(ValueError, match="loader_workers"):
        profile_epoch(tiny_cfg.with_overrides(loader_workers=WORKERS), inter_file, CPU, n_batches=N_BATCHES)


def test_profile_epoch_rejects_graph_impl_legacy(tiny_cfg, inter_file):
    """
    Given a config with graph_impl = "legacy"
    When profile_epoch
    Then ValueError naming graph_impl — the profiler times the batch_graph segment, which the
    legacy graph path never calls, so its graph share would silently read 0 (phase C2 PLAN D16).
    """
    # Act / Assert
    with pytest.raises(ValueError, match="graph_impl"):
        profile_epoch(tiny_cfg.with_overrides(graph_impl="legacy"), inter_file, CPU, n_batches=N_BATCHES)


def test_profile_config_applies_overrides(profile_cli):
    """
    Given --overrides {"graph_backend": "python"} (not the default, so the assertion can only hold
    if the override is applied)
    When the profiling config is built from the preset
    Then it carries the override — this is how both backends are profiled, and the profile JSON's
    "config" field records it (phase E PLAN D6; review M3).
    """
    # Act
    cfg = profile_cli.profile_config(PROFILE_DS, PROFILE_VARIANT, {"graph_backend": "python"},
                                     profile_cli.load_experiments())

    # Assert
    assert cfg.graph_backend == "python"
    assert cfg.graph_backend != type(cfg)().graph_backend


TYPO_OVERRIDE = {"graph_backnd": "torch"}


def test_profile_config_rejects_unknown_key(profile_cli):
    """
    Given --overrides with a misspelled key
    When the profiling config is built
    Then ValueError names the key — a typo must not silently profile the default backend and
    label the result as torch (phase E PLAN D6).
    """
    # Act / Assert
    with pytest.raises(ValueError, match="Unknown Config field.*graph_backnd"):
        profile_cli.profile_config(PROFILE_DS, PROFILE_VARIANT, TYPO_OVERRIDE, profile_cli.load_experiments())


EXIT_USAGE = 2
PYTHON_OVERRIDE = '{"graph_backend": "python"}'


@pytest.fixture
def no_profiling(profile_cli, monkeypatch, tmp_path):
    """Results go to tmp_path, and reaching the experiment loader (the first real work) fails the
    test, so a missing guard is reported at once instead of profiling a real dataset."""
    monkeypatch.setattr(profile_cli, "RESULTS_ROOT", tmp_path)

    def started(*args, **kwargs):
        raise AssertionError("profiling started: the guard did not stop it")

    monkeypatch.setattr(profile_cli, "load_experiments", started)


def test_profile_epoch_overrides_require_tag(profile_cli, no_profiling, capsys):
    """
    Given --overrides without --tag
    When profile_epoch.py starts
    Then it exits with a usage error before any work — the profile would otherwise be written to
    the untagged file under a config it does not describe (phase E review M1, as run_experiment).
    """
    # Act
    with pytest.raises(SystemExit) as exc:
        profile_cli.main(["--overrides", PYTHON_OVERRIDE, "--device", "cpu"])

    # Assert
    assert exc.value.code == EXIT_USAGE
    assert "--tag" in capsys.readouterr().err


@pytest.mark.parametrize("tag", [None, PROFILE_TAG], ids=["untagged", "tagged"])
def test_profile_epoch_refuses_to_overwrite_a_profile(profile_cli, no_profiling, capsys, tag):
    """
    Given a profile file that already exists at the output path (e.g. the phase B baseline)
    When profile_epoch.py is run for the same dataset, variant and tag
    Then it exits with a usage error naming the file and leaves the file unchanged — a recorded
    measurement is never silently replaced (phase E review M1).
    """
    # Arrange
    existing = profile_cli.profile_path(PROFILE_DS, PROFILE_VARIANT, tag)
    existing.parent.mkdir(parents=True)
    existing.write_text("{}\n")
    tag_args = ["--tag", tag] if tag else []

    # Act
    with pytest.raises(SystemExit) as exc:
        profile_cli.main(["--dataset", PROFILE_DS, "--variant", PROFILE_VARIANT, "--device", "cpu", *tag_args])

    # Assert
    assert exc.value.code == EXIT_USAGE
    assert existing.name in capsys.readouterr().err
    assert existing.read_text() == "{}\n"
