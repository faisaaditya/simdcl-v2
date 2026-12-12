"""Single-run runner (phase B PLAN T6b): config/env/git capture, resume, eval-only, CLI."""

import json
import subprocess
import sys

import pandas as pd
import pytest
import torch

import simdcl.experiment
from simdcl.config import Config
from simdcl.experiment import (REPO_ROOT, RunSpec, _ensure_inside, build_config, dataset_path, expand_tier,
                               format_dry_run, load_experiments, run_dir, run_one)

CPU = torch.device("cpu")
DATASET = "tiny"
SEED = 42
PRESETS = {
    "dualview_full": {},
    "trm_only": {"cl_weight": 0, "lambda_gnn": 0},
    "gnn_only": {"cl_weight": 0, "lambda_trm": 0},
    "simdcl_single": {"lambda_trm": 1.0, "lambda_gnn": 0},
}
GIT_IDENTITY = ["-c", "user.name=test", "-c", "user.email=test@example.invalid",
                "-c", "commit.gpgsign=false"]


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path):
    """Temporary git repo with one commit, separate from inter_file and results_root."""
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q")
    _git(path, *GIT_IDENTITY, "commit", "-q", "--allow-empty", "-m", "init")
    return path


@pytest.fixture
def results_root(tmp_path):
    return tmp_path / "results"


@pytest.fixture
def base(tmp_path, tiny_cfg):
    """_tiny_base: production base.json has batch 256 / 30 epochs; inter_file has 164 samples."""
    path = tmp_path / "base.json"
    tiny_cfg.with_overrides(epochs=1).to_json(path)
    return path


@pytest.fixture
def exp(inter_file):
    return {"datasets": {DATASET: str(inter_file)}, "variants": PRESETS}


def _spec(**kw):
    return RunSpec(**{"tier": None, "dataset": DATASET, "variant": "dualview_full", "seed": SEED, **kw})


def test_dirty_repo_refused(repo, results_root, base, exp):
    """
    Given an untracked file in the repo
    When run_one without allow_dirty
    Then RuntimeError mentioning --allow-dirty and nothing is written under results_root — a
    run's git.json commit must describe the code that produced it (CLAUDE.md rule 5).
    """
    # Arrange
    (repo / "untracked.txt").write_text("x")

    # Act / Assert
    with pytest.raises(RuntimeError, match="--allow-dirty"):
        run_one(_spec(), exp, CPU, results_root=results_root, repo=repo, base=base)
    assert not results_root.exists()


def test_allow_dirty_runs(repo, results_root, base, exp):
    # Arrange
    (repo / "untracked.txt").write_text("x")

    # Act
    status = run_one(_spec(), exp, CPU, results_root=results_root, repo=repo, base=base, allow_dirty=True)

    # Assert
    out = run_dir(_spec(), results_root)
    assert status == "done"
    assert (out / "test.json").is_file()
    assert json.loads((out / "git.json").read_text())["dirty"] is True


RUN_FILES = ("config.json", "env.json", "git.json", "metrics.csv", "test.json",
             "per_user_test.csv", "best.pt", "train.log")
ENV_KEYS = {"python", "platform", "wsl", "torch", "cuda", "cudnn", "gpu", "driver"}


def test_run_outputs_complete(repo, results_root, base, exp):
    """
    Given a clean repo
    When run_one
    Then the run dir holds every output file, git.json records HEAD and env.json the
    environment — config, seed, commit and env info per run (CLAUDE.md rule 5).
    """
    # Act
    run_one(_spec(), exp, CPU, results_root=results_root, repo=repo, base=base)

    # Assert
    out = run_dir(_spec(), results_root)
    assert all((out / name).is_file() for name in RUN_FILES), sorted(p.name for p in out.iterdir())
    assert json.loads((out / "git.json").read_text())["commit"] == _git(repo, "rev-parse", "HEAD").strip()
    assert set(json.loads((out / "env.json").read_text())) == ENV_KEYS


RUNS_CSV_COLUMNS = ["dataset", "variant", "tag", "seed", "mode", "best_epoch", "test_hr5", "test_hr10",
                    "test_hr20", "test_ndcg5", "test_ndcg10", "test_ndcg20", "n_params", "total_time_s",
                    "commit"]


def _runs(results_root):
    return pd.read_csv(results_root / "runs.csv", keep_default_na=False)


def test_runs_csv_row(repo, results_root, base, exp):
    # Arrange
    spec = _spec(variant="trm_only", tag="t1")

    # Act
    run_one(spec, exp, CPU, results_root=results_root, repo=repo, base=base)

    # Assert
    runs = _runs(results_root)
    test = json.loads((run_dir(spec, results_root) / "test.json").read_text())
    assert list(runs.columns) == RUNS_CSV_COLUMNS
    assert len(runs) == 1
    row = runs.iloc[0]
    assert (row["dataset"], row["variant"], row["tag"], row["seed"], row["mode"]) == (
        DATASET, "trm_only", "t1", SEED, "train")
    assert row["commit"] == _git(repo, "rev-parse", "HEAD").strip()
    assert row["n_params"] == test["n_params"]
    assert row["test_hr10"] == test["hr"]["10"]


def test_completed_run_skipped(repo, results_root, base, exp):
    # Arrange
    run_one(_spec(), exp, CPU, results_root=results_root, repo=repo, base=base)

    # Act
    status = run_one(_spec(), exp, CPU, results_root=results_root, repo=repo, base=base)

    # Assert
    assert status == "skipped"
    assert len(_runs(results_root)) == 1


OVERRIDDEN_TAU = 0.3


def _snapshot(directory):
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir())}


def test_differing_config_refused(repo, results_root, base, exp):
    """
    Given a finished run in dualview_full/seed42
    When run_one with the same dataset/variant/seed, no tag, and overrides {"tau": 0.3}
    Then RuntimeError mentioning --tag and the existing run dir is unchanged — otherwise an ad-hoc
    run would be reported as "skipped" while the Tier result was produced with another config (G8).
    """
    # Arrange
    run_one(_spec(), exp, CPU, results_root=results_root, repo=repo, base=base)
    before = _snapshot(run_dir(_spec(), results_root))

    # Act / Assert
    with pytest.raises(RuntimeError, match="--tag"):
        run_one(_spec(overrides={"tau": OVERRIDDEN_TAU}), exp, CPU, results_root=results_root,
                repo=repo, base=base)
    assert _snapshot(run_dir(_spec(), results_root)) == before


INCOMPLETE_FILES = {"metrics.csv": b"epoch,train_loss\n1,3.9\n", "train.log": b"epoch 1/30 ...\n"}


def test_incomplete_run_renamed_and_restarted(repo, results_root, base, exp):
    """
    Given a seed dir with files but no test.json (an interrupted run)
    When run_one
    Then a sibling seed<k>.incomplete-<timestamp> holds the old files unchanged and the new run is
    complete — interrupted runs are restarted clean and never deleted (D11).
    """
    # Arrange
    out = run_dir(_spec(), results_root)
    out.mkdir(parents=True)
    for name, content in INCOMPLETE_FILES.items():
        (out / name).write_bytes(content)

    # Act
    status = run_one(_spec(), exp, CPU, results_root=results_root, repo=repo, base=base)

    # Assert
    renamed = list(out.parent.glob(f"seed{SEED}.incomplete-*"))
    assert status == "done"
    assert len(renamed) == 1
    assert _snapshot(renamed[0]) == INCOMPLETE_FILES
    assert (out / "test.json").is_file()


def test_ensure_inside_rejects_outside_and_symlink(tmp_path, results_root):
    """
    Given a path outside results_root, and a symlink inside it pointing outside
    When _ensure_inside
    Then ValueError for both, while a normal path inside is accepted — renames and mkdirs must
    never touch anything outside results/ (D11).
    """
    # Arrange
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    results_root.mkdir()
    link = results_root / "escape"
    link.symlink_to(outside, target_is_directory=True)

    # Act / Assert
    with pytest.raises(ValueError):
        _ensure_inside(outside / "seed42", results_root)
    with pytest.raises(ValueError):
        _ensure_inside(link / "seed42", results_root)
    assert _ensure_inside(results_root / "ds" / "seed42", results_root).is_relative_to(results_root.resolve())


OTHER_SEED = 43


def test_build_config_preset_then_overrides(base, exp):
    # Act
    cfg = build_config(_spec(variant="simdcl_single", seed=OTHER_SEED, overrides={"tau": OVERRIDDEN_TAU}),
                       exp, base)

    # Assert
    assert (cfg.variant, cfg.lambda_trm, cfg.lambda_gnn, cfg.tau, cfg.seed) == (
        "simdcl_single", 1.0, 0, OVERRIDDEN_TAU, OTHER_SEED)


RELATIVE_DATASET = "datasets/x.inter"


def test_dataset_path_resolved_against_repo_root(tmp_path, monkeypatch):
    """
    Given a relative dataset path in experiments.json and a CWD outside the repo
    When dataset_path
    Then it resolves against REPO_ROOT, and an absolute path is returned unchanged — nohup runs
    started from another directory must read the same file (F10).
    """
    # Arrange
    monkeypatch.chdir(tmp_path)
    absolute = tmp_path / "abs.inter"
    exp = {"datasets": {"x": RELATIVE_DATASET, "abs": str(absolute)}}

    # Act / Assert
    assert dataset_path(exp, "x") == REPO_ROOT / RELATIVE_DATASET
    assert dataset_path(exp, "abs") == absolute


def _eval_only_spec(**kw):
    return _spec(tag="exclude_seen_false", mode="eval_only", overrides={"exclude_seen": False}, **kw)


def test_eval_only_requires_source(repo, results_root, base, exp):
    # Act / Assert
    with pytest.raises(ValueError, match="test.json"):
        run_one(_eval_only_spec(), exp, CPU, results_root=results_root, repo=repo, base=base)


def test_eval_only_run(repo, results_root, base, exp):
    """
    Given a finished source run (same dataset/variant/seed, no tag)
    When the eval-only spec runs
    Then its dir has test.json without saved_epoch and its runs.csv row has mode eval_only and an
    empty best_epoch — the Tier 1 checkpoint is re-evaluated, not retrained (D13).
    """
    # Arrange
    run_one(_spec(), exp, CPU, results_root=results_root, repo=repo, base=base)

    # Act
    status = run_one(_eval_only_spec(), exp, CPU, results_root=results_root, repo=repo, base=base)

    # Assert
    out = run_dir(_eval_only_spec(), results_root)
    row = _runs(results_root).iloc[-1]
    assert status == "done"
    assert "saved_epoch" not in json.loads((out / "test.json").read_text())
    assert not (out / "best.pt").exists()
    assert (row["mode"], row["best_epoch"]) == ("eval_only", "")


SOURCE_D_MODEL = 8  # differs from the tiny base (16): a config rebuilt from base would not load


def test_eval_only_uses_source_config(repo, results_root, base, exp):
    """
    Given a source run trained with d_model=8 and an eval-only spec carrying only exclude_seen=False
    When the eval-only spec runs
    Then its config.json equals the source config except exclude_seen and the checkpoint loads —
    rebuilding from base.json could mismatch the checkpoint shape or silently change seq_len/topks
    (D13).
    """
    # Arrange
    run_one(_spec(overrides={"d_model": SOURCE_D_MODEL}), exp, CPU, results_root=results_root, repo=repo,
            base=base)
    source_cfg = Config.from_json(run_dir(_spec(), results_root) / "config.json")

    # Act
    run_one(_eval_only_spec(), exp, CPU, results_root=results_root, repo=repo, base=base)

    # Assert
    eval_cfg = Config.from_json(run_dir(_eval_only_spec(), results_root) / "config.json")
    assert eval_cfg == source_cfg.with_overrides(exclude_seen=False)


RUN_EXPERIMENT = REPO_ROOT / "scripts" / "run_experiment.py"
EXIT_OK = 0


def test_run_experiment_help_subprocess(tmp_path):
    """
    Given the venv interpreter and a CWD outside the repo
    When scripts/run_experiment.py --help runs
    Then it exits 0 — the package is not installed, so the script must put src/ on sys.path
    itself (D5).
    """
    # Act
    result = subprocess.run([sys.executable, str(RUN_EXPERIMENT), "--help"], cwd=tmp_path,
                            capture_output=True, text=True)

    # Assert
    assert result.returncode == EXIT_OK, result.stderr
    assert "--allow-dirty" in result.stdout


EPOCH_LINE_PREFIX = "epoch 1/1"


def test_train_log_tees_stdout(repo, results_root, base, exp, capsys):
    """
    Given a run
    When it finishes
    Then train.log contains the per-epoch line and the same line also reached stdout — the nohup
    console log must keep the progress lines; redirect_stdout alone does not tee (F8).
    """
    # Act
    run_one(_spec(), exp, CPU, results_root=results_root, repo=repo, base=base)

    # Assert
    log_lines = (run_dir(_spec(), results_root) / "train.log").read_text().splitlines()
    epoch_lines = [line for line in log_lines if line.startswith(EPOCH_LINE_PREFIX)]
    assert epoch_lines
    assert all(line in capsys.readouterr().out for line in epoch_lines)


THREE_EPOCHS = 3


def test_runs_csv_best_epoch_is_saved_epoch(repo, results_root, base, exp):
    # Arrange
    spec = _spec(overrides={"epochs": THREE_EPOCHS})

    # Act
    run_one(spec, exp, CPU, results_root=results_root, repo=repo, base=base)

    # Assert
    saved_epoch = json.loads((run_dir(spec, results_root) / "test.json").read_text())["saved_epoch"]
    assert _runs(results_root).iloc[0]["best_epoch"] == saved_epoch


TIER1_VARIANTS = {"dualview_full", "trm_only", "gnn_only", "simdcl_single"}
ALL_DATASETS = {"steam", "lfm1b-tracks", "ml-1m"}
TIER_SEEDS = {42, 43, 44}
TIER1_RUNS = 36


def test_tier1_expands_to_36_unique_runs():
    # Act
    specs = expand_tier(load_experiments(), "1")

    # Assert
    keys = {(s.dataset, s.variant, s.tag, s.seed) for s in specs}
    assert len(specs) == len(keys) == TIER1_RUNS
    assert {s.variant for s in specs} == TIER1_VARIANTS
    assert {s.dataset for s in specs} == ALL_DATASETS
    assert {s.seed for s in specs} == TIER_SEEDS


SUBTIER_RUNS = {"2a": 36, "2b": 45, "3": 30}
TIER3_TRAIN, TIER3_EVAL_ONLY = 27, 3


def test_subtier_counts():
    """
    Given the repo's configs/experiments.json
    When each sub-tier is expanded
    Then 2a = 36, 2b = 45, 3 = 30 (27 train, 3 eval-only), and "2" = 2a then 2b (81) — the
    developer's tier split (PLAN D6).
    """
    # Arrange
    exp = load_experiments()

    # Act
    counts = {t: len(expand_tier(exp, t)) for t in SUBTIER_RUNS}
    tier2 = expand_tier(exp, "2")
    modes = [s.mode for s in expand_tier(exp, "3")]

    # Assert
    assert counts == SUBTIER_RUNS
    assert (modes.count("train"), modes.count("eval_only")) == (TIER3_TRAIN, TIER3_EVAL_ONLY)
    assert tier2 == expand_tier(exp, "2a") + expand_tier(exp, "2b")


def test_per_run_datasets_override():
    # Act
    specs = [s for s in expand_tier(load_experiments(), "3") if s.tag == "exclude_seen_false"]

    # Assert
    assert len(specs) == TIER3_EVAL_ONLY
    assert {s.dataset for s in specs} == {"lfm1b-tracks"}


C2_RUNS = 18
C2_RUN_NAMES = ("dualview_full__legacy", "trm_only__legacy_last")
C2_RUNS_PER_NAME = 9  # 3 datasets x 3 seeds


def test_c2_expands_to_18_runs():
    """
    Given the repo's configs/experiments.json
    When tier c2 is expanded
    Then 9 dualview_full__legacy runs, then 9 trm_only__legacy_last runs, each over the three
    datasets and seeds, with the legacy overrides (phase C2 PLAN D3).
    """
    # Act
    specs = expand_tier(load_experiments(), "c2")

    # Assert
    names = [f"{s.variant}__{s.tag}" for s in specs]
    assert len(specs) == C2_RUNS
    assert names == [C2_RUN_NAMES[0]] * C2_RUNS_PER_NAME + [C2_RUN_NAMES[1]] * C2_RUNS_PER_NAME
    assert {s.dataset for s in specs} == ALL_DATASETS
    assert {s.seed for s in specs} == TIER_SEEDS
    assert specs[0].overrides == {"graph_impl": "legacy", "last_index_impl": "legacy"}
    assert specs[-1].overrides == {"last_index_impl": "legacy"}


C2_DECLARED_BASELINES = [
    ("dualview_full", "legacy", ["trm_only", "dualview_full"]),
    ("trm_only", "legacy_last", ["trm_only"]),
]


def test_c2_runs_declare_their_baselines():
    """
    Given the repo's configs/experiments.json
    When the c2 runs' "baselines" are read
    Then dualview_full__legacy lists trm_only then dualview_full and trm_only__legacy_last lists
    trm_only — the reviewed per-run comparisons (PLAN D5) are pinned, since the stats tests use a
    synthetic experiments dict (code review T5).
    """
    # Act
    runs = load_experiments()["tiers"]["c2"]["runs"]

    # Assert
    assert [(r["variant"], r["tag"], r["baselines"]) for r in runs] == C2_DECLARED_BASELINES


ALL_TIERS = ("1", "2a", "2b", "3", "c2")


def test_all_specs_pass_config_validation():
    """
    Given every spec of every tier in the repo's configs/experiments.json
    When build_config with the production base.json
    Then it succeeds — a preset/override combination rejected by Config (PLAN D3) would only
    surface hours into a tier run.
    """
    # Arrange
    exp = load_experiments()

    # Act
    configs = [build_config(s, exp) for t in ALL_TIERS for s in expand_tier(exp, t)]

    # Assert
    assert len(configs) == TIER1_RUNS + sum(SUBTIER_RUNS.values()) + C2_RUNS


def test_variant_tag_unique_across_tiers():
    """
    Given all tiers
    When (variant, tag) pairs are collected per tier
    Then every pair belongs to exactly one tier — the Wilcoxon family (dataset, tier) is looked
    up by (variant, tag) (PLAN D8, G8).
    """
    # Arrange
    exp = load_experiments()

    # Act
    tiers_of = {}
    for tier in ALL_TIERS:
        for pair in {(s.variant, s.tag) for s in expand_tier(exp, tier)}:
            tiers_of.setdefault(pair, []).append(tier)

    # Assert
    assert all(len(tiers) == 1 for tiers in tiers_of.values()), tiers_of


UNKNOWN_TIER = "9"


def test_unknown_tier_raises():
    # Act / Assert
    with pytest.raises(ValueError, match="2a") as exc:
        expand_tier(load_experiments(), UNKNOWN_TIER)
    assert all(t in str(exc.value) for t in ALL_TIERS)


EXPECTED_DRY_RUN_SUMMARY = ("tier 2a: 36 runs", "tier 2b: 45 runs", "tier 3: 30 runs (27 train, 3 eval-only)")


def test_dry_run_reports_subtier_counts():
    # Arrange
    exp = load_experiments()
    specs = expand_tier(exp, "2") + expand_tier(exp, "3")

    # Act
    text = format_dry_run(specs)

    # Assert
    lines = text.splitlines()
    assert all(summary in lines for summary in EXPECTED_DRY_RUN_SUMMARY)
    assert len(lines) == len(specs) + len(EXPECTED_DRY_RUN_SUMMARY)


def test_run_experiment_tier_dry_run_subprocess(tmp_path):
    """
    Given the CLI with --tier 1 --dry-run, started outside the repo
    When it runs
    Then it exits 0 and prints the 36 run lines plus "tier 1: 36 runs" without training (PLAN
    Verification; not in the T7 Test Plan, added so the script change has a failing test first).
    """
    # Act
    result = subprocess.run([sys.executable, str(RUN_EXPERIMENT), "--tier", "1", "--dry-run"], cwd=tmp_path,
                            capture_output=True, text=True)

    # Assert
    lines = result.stdout.splitlines()
    assert result.returncode == EXIT_OK, result.stderr
    assert lines[-1] == f"tier 1: {TIER1_RUNS} runs"
    assert len(lines) == TIER1_RUNS + 1


def test_run_experiment_c2_dry_run_subprocess(tmp_path):
    """
    Given the CLI with --tier c2 --dry-run, started outside the repo
    When it runs
    Then it exits 0 and its last line is "tier c2: 18 runs", without training.
    """
    # Act
    result = subprocess.run([sys.executable, str(RUN_EXPERIMENT), "--tier", "c2", "--dry-run"], cwd=tmp_path,
                            capture_output=True, text=True)

    # Assert
    lines = result.stdout.splitlines()
    assert result.returncode == EXIT_OK, result.stderr
    assert lines[-1] == f"tier c2: {C2_RUNS} runs"


STDERR_LINE = "UserWarning: injected warning on stderr"
CRASH = "injected training crash"


def _crashing_run_training(*args, **kwargs):
    print(STDERR_LINE, file=sys.stderr)
    raise RuntimeError(CRASH)


def test_train_log_tees_stderr_and_traceback(repo, results_root, base, exp, monkeypatch):
    """
    Given a run whose training writes a warning to stderr and then raises
    When run_one fails
    Then train.log holds the warning and the traceback — a crashed run dir records its own cause
    instead of leaving it only in the nohup log (code review finding C5).
    """
    # Arrange
    monkeypatch.setattr(simdcl.experiment, "run_training", _crashing_run_training)

    # Act
    with pytest.raises(RuntimeError, match=CRASH):
        run_one(_spec(), exp, CPU, results_root=results_root, repo=repo, base=base)

    # Assert
    log = (run_dir(_spec(), results_root) / "train.log").read_text()
    assert STDERR_LINE in log
    assert f"RuntimeError: {CRASH}" in log


def test_crashed_run_restores_streams_and_reruns_clean(repo, results_root, base, exp, monkeypatch):
    """
    Given a run that crashes inside training
    When run_one raises and the same spec is run again with working training
    Then stdout/stderr are the original streams after the crash, runs.csv has no row for the
    crash, and the rerun keeps the crashed dir as seed42.incomplete-<ts> and finishes (D11, code
    review finding T7).
    """
    # Arrange
    stdout, stderr = sys.stdout, sys.stderr
    monkeypatch.setattr(simdcl.experiment, "run_training", _crashing_run_training)

    # Act
    with pytest.raises(RuntimeError, match=CRASH):
        run_one(_spec(), exp, CPU, results_root=results_root, repo=repo, base=base)
    streams_after_crash = (sys.stdout, sys.stderr)
    runs_csv_after_crash = (results_root / "runs.csv").exists()
    monkeypatch.undo()
    status = run_one(_spec(), exp, CPU, results_root=results_root, repo=repo, base=base)

    # Assert
    assert streams_after_crash == (stdout, stderr)
    assert not runs_csv_after_crash
    assert status == "done"
    out = run_dir(_spec(), results_root)
    assert len(list(out.parent.glob(f"{out.name}.incomplete-*"))) == 1
    assert len(_runs(results_root)) == 1


PHASE_C2_KEYS = ("graph_impl", "last_index_impl")


def test_old_config_without_impl_keys_is_skipped(repo, results_root, base, exp):
    """
    Given a finished run whose config.json predates phase C2 (no graph_impl / last_index_impl)
    When run_one is called again for the same spec
    Then it is skipped, not refused — from_json fills the missing keys with their defaults, so
    finished Tier 1 runs are neither rejected nor rerun (G8, phase C2 D11).
    """
    # Arrange
    run_one(_spec(), exp, CPU, results_root=results_root, repo=repo, base=base)
    config_path = run_dir(_spec(), results_root) / "config.json"
    old_config = {k: v for k, v in json.loads(config_path.read_text()).items() if k not in PHASE_C2_KEYS}
    config_path.write_text(json.dumps(old_config, indent=2, sort_keys=True) + "\n")

    # Act
    status = run_one(_spec(), exp, CPU, results_root=results_root, repo=repo, base=base)

    # Assert
    assert status == "skipped"


PHASE_E_KEY = "graph_backend"


def test_old_config_without_graph_backend_is_skipped(repo, results_root, base, exp):
    """
    Given a finished run whose config.json predates phase E (no graph_backend)
    When run_one is called again for the same spec
    Then it is skipped, not refused by G8 — from_json fills the key with its default, which equals
    base.json, so no finished Tier 1 / c2 run is rerun or rejected (phase E PLAN D3).
    """
    # Arrange
    run_one(_spec(), exp, CPU, results_root=results_root, repo=repo, base=base)
    config_path = run_dir(_spec(), results_root) / "config.json"
    old_config = {k: v for k, v in json.loads(config_path.read_text()).items() if k != PHASE_E_KEY}
    config_path.write_text(json.dumps(old_config, indent=2, sort_keys=True) + "\n")

    # Act
    status = run_one(_spec(), exp, CPU, results_root=results_root, repo=repo, base=base)

    # Assert
    assert status == "skipped"


C2_LEGACY_OVERRIDES = {"graph_impl": "legacy", "last_index_impl": "legacy"}
C2_LEGACY_TAG = "legacy"


def _strip_graph_backend(spec, results_root):
    """Rewrite a finished run's config.json as written before phase E (no graph_backend)."""
    config_path = run_dir(spec, results_root) / "config.json"
    old_config = {k: v for k, v in json.loads(config_path.read_text()).items() if k != PHASE_E_KEY}
    config_path.write_text(json.dumps(old_config, indent=2, sort_keys=True) + "\n")


def test_old_c2_legacy_config_is_skipped_after_flip(repo, results_root, base, exp):
    """
    Given a finished c2 run (graph_impl and last_index_impl "legacy") whose config.json has no
    graph_backend
    When run_one is called again for the same spec
    Then it is skipped, not refused by G8 — with either default backend, the filled-in key equals
    base.json, and the legacy path ignores it (phase E PLAN D3, D7 guard a; green before and after
    the default flip).
    """
    # Arrange
    spec = _spec(tag=C2_LEGACY_TAG, overrides=C2_LEGACY_OVERRIDES)
    run_one(spec, exp, CPU, results_root=results_root, repo=repo, base=base)
    _strip_graph_backend(spec, results_root)

    # Act
    status = run_one(spec, exp, CPU, results_root=results_root, repo=repo, base=base)

    # Assert
    assert status == "skipped"


@pytest.mark.parametrize("variant", list(PRESETS))
def test_old_tier1_config_is_skipped_after_flip(repo, results_root, base, exp, variant):
    """
    Given a finished Tier 1 run of any variant (with or without a GNN branch) whose config.json
    has no graph_backend
    When run_one is called again for the same spec
    Then it is skipped — no finished Tier 1 run is rerun or refused after the default flip
    (phase E PLAN D3, D7 guard c).
    """
    # Arrange
    spec = _spec(tier="1", variant=variant)
    run_one(spec, exp, CPU, results_root=results_root, repo=repo, base=base)
    _strip_graph_backend(spec, results_root)

    # Act
    status = run_one(spec, exp, CPU, results_root=results_root, repo=repo, base=base)

    # Assert
    assert status == "skipped"
