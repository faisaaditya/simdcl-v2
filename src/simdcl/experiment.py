"""Experiment runner (phase B PLAN T6b): one run = (dataset, variant, seed, tag, overrides).

Each run directory results/<dataset>/<variant>[__<tag>]/seed<k>/ holds config.json, env.json,
git.json, metrics.csv, test.json, per_user_test.csv, best.pt and train.log (CLAUDE.md rule 5).
"""

import contextlib
import csv
import json
import platform
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import torch

from simdcl.config import Config
from simdcl.train import evaluate_checkpoint, run_training

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results"
BASE_JSON = REPO_ROOT / "configs" / "base.json"
EXPERIMENTS_JSON = REPO_ROOT / "configs" / "experiments.json"
RUNS_CSV_TOPKS = (5, 10, 20)
RUNS_CSV_COLUMNS = (["dataset", "variant", "tag", "seed", "mode", "best_epoch"]
                    + [f"test_hr{k}" for k in RUNS_CSV_TOPKS] + [f"test_ndcg{k}" for k in RUNS_CSV_TOPKS]
                    + ["n_params", "total_time_s", "commit"])


@dataclass(frozen=True)
class RunSpec:
    tier: str | None
    dataset: str
    variant: str
    seed: int
    tag: str | None = None
    overrides: dict = field(default_factory=dict)
    mode: str = "train"  # "train" | "eval_only" (D13)


def load_experiments(path: Path = EXPERIMENTS_JSON) -> dict:
    return json.loads(Path(path).read_text())


def expand_tier(exp: dict, tier: str) -> list[RunSpec]:
    """Tier -> RunSpecs (run-major, then dataset, then seed). A run's own "datasets" replaces the
    tier's."""
    if tier == "2":  # Tier 2 = 2a then 2b (PLAN D6); specs keep their sub-tier
        return expand_tier(exp, "2a") + expand_tier(exp, "2b")
    if tier not in exp["tiers"]:
        raise ValueError(f"Unknown tier {tier!r}; known: {sorted(exp['tiers'])} and '2' (= 2a + 2b)")
    t = exp["tiers"][tier]
    return [RunSpec(tier=tier, dataset=ds, variant=run["variant"], seed=seed, tag=run.get("tag"),
                    overrides=run.get("overrides", {}), mode=run.get("mode", "train"))
            for run in t["runs"] for ds in run.get("datasets", t["datasets"]) for seed in t["seeds"]]


def format_dry_run(specs: list[RunSpec]) -> str:
    """One line per run, then "tier <t>: <n> runs" per sub-tier (in order of appearance), with
    "(<train> train, <eval> eval-only)" when a sub-tier mixes modes."""
    lines = [f"[tier {s.tier}] {s.dataset} {s.variant}{'__' + s.tag if s.tag else ''} seed{s.seed} "
             f"{s.mode} {json.dumps(s.overrides, sort_keys=True)}" for s in specs]
    for tier in dict.fromkeys(s.tier for s in specs):
        modes = [s.mode for s in specs if s.tier == tier]
        n_eval = modes.count("eval_only")
        mixed = f" ({len(modes) - n_eval} train, {n_eval} eval-only)" if 0 < n_eval < len(modes) else ""
        lines.append(f"tier {tier}: {len(modes)} runs{mixed}")
    return "\n".join(lines)


def build_config(spec: RunSpec, exp: dict, base: Path = BASE_JSON) -> Config:
    """base.json -> variant preset -> spec.overrides -> seed, applied in ONE with_overrides call
    (validation runs on the final combination only, PLAN D3)."""
    return Config.from_json(base).with_overrides(
        **{**exp["variants"][spec.variant], "variant": spec.variant, **spec.overrides, "seed": spec.seed})


def run_dir(spec: RunSpec, results_root: Path = RESULTS_ROOT) -> Path:
    """<results_root>/<dataset>/<variant>[__<tag>]/seed<k>"""
    name = spec.variant if not spec.tag else f"{spec.variant}__{spec.tag}"
    return Path(results_root) / spec.dataset / name / f"seed{spec.seed}"


def dataset_path(exp: dict, name: str) -> Path:
    """Dataset path from experiments.json, relative to REPO_ROOT (never the CWD) unless absolute."""
    path = Path(exp["datasets"][name])
    return path if path.is_absolute() else REPO_ROOT / path


def _driver_version() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        return out.splitlines()[0] if out else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def env_info() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "wsl": "microsoft" in platform.release().lower(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "driver": _driver_version(),
    }


def git_info(repo: Path = REPO_ROOT) -> dict:
    """{"commit": HEAD hash, "dirty": True if `git status --porcelain` lists anything}."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True,
                              text=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def _ensure_inside(path: Path, root: Path) -> Path:
    """D11: resolved path (symlinks followed) must lie inside root, else ValueError."""
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(Path(root).resolve()):
        raise ValueError(f"{path} resolves to {resolved}, outside {root}")
    return resolved


def run_one(spec: RunSpec, exp: dict, device: torch.device, results_root: Path = RESULTS_ROOT,
            repo: Path = REPO_ROOT, base: Path = BASE_JSON, allow_dirty: bool = False) -> str:
    """Run one spec -> "done" or "skipped". In order: refuse a dirty tree (unless allow_dirty);
    eval-only needs a finished source run (same dataset/variant/seed, no tag) and uses its
    config.json + spec.overrides (D13); refuse an existing run dir whose config.json differs
    (G8; the whole Config is compared on purpose, speed-only fields such as loader_workers
    included: use a new --tag when a setting changes); skip if test.json exists; rename an interrupted dir to seed<k>.incomplete-<timestamp>
    (D11); write env.json, git.json, train.log (stdout and stderr tee, plus the traceback of a
    crash) and one results_root/runs.csv row."""
    git = git_info(repo)
    if git["dirty"] and not allow_dirty:
        raise RuntimeError(f"working tree of {repo} is dirty; commit first or pass --allow-dirty")
    if spec.mode == "eval_only":
        source = run_dir(replace(spec, tag=None), results_root)  # same dataset/variant/seed, no tag (D13)
        if not (source / "test.json").is_file():
            raise ValueError(f"eval-only source run {source} has no test.json")
        cfg = Config.from_json(source / "config.json").with_overrides(**spec.overrides)  # D13
    else:
        cfg = build_config(spec, exp, base)
    out = _ensure_inside(run_dir(spec, results_root), results_root)
    if (out / "config.json").exists() and Config.from_json(out / "config.json") != cfg:
        raise RuntimeError(f"existing run {out} has a different config; use --tag")  # G8
    if (out / "test.json").exists():
        return "skipped"
    if out.exists():  # interrupted run: keep it under a new name, restart clean (D11)
        target = out.with_name(f"{out.name}.incomplete-{datetime.now():%Y%m%d-%H%M%S}")
        out.rename(_ensure_inside(target, results_root))
    out.mkdir(parents=True)
    (out / "env.json").write_text(json.dumps(env_info(), indent=2) + "\n")
    (out / "git.json").write_text(json.dumps(git, indent=2) + "\n")
    t0 = time.time()
    with (open(out / "train.log", "w") as log, contextlib.redirect_stdout(_Tee(log, sys.stdout)),
          contextlib.redirect_stderr(_Tee(log, sys.stderr))):  # warnings too (code review C5)
        data = dataset_path(exp, spec.dataset)
        try:
            if spec.mode == "eval_only":
                evaluate_checkpoint(cfg, data, source / "best.pt", out, device)
            else:
                run_training(cfg, data, out, device)
        except BaseException:
            traceback.print_exc(file=log)  # log only: the caller still prints it to the console
            raise
    _append_runs_csv(Path(results_root) / "runs.csv", spec, out, time.time() - t0, git["commit"])
    return "done"


class _Tee:
    """Writes to the log file and to the stdout active before redirection (F8)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def _append_runs_csv(path: Path, spec: RunSpec, out: Path, total_time_s: float, commit: str) -> None:
    test = json.loads((out / "test.json").read_text())
    row = {
        "dataset": spec.dataset, "variant": spec.variant, "tag": spec.tag or "", "seed": spec.seed,
        "mode": spec.mode, "best_epoch": test.get("saved_epoch", ""),  # empty for eval-only
        **{f"test_hr{k}": test["hr"].get(str(k), "") for k in RUNS_CSV_TOPKS},
        **{f"test_ndcg{k}": test["ndcg"].get(str(k), "") for k in RUNS_CSV_TOPKS},
        "n_params": test["n_params"], "total_time_s": round(total_time_s, 3), "commit": commit,
    }
    new_file = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RUNS_CSV_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
