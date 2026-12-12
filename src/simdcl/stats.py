"""Summary statistics over runner results (phase B PLAN T8, D8, D9, D12).

Per-user NDCG@10 is averaged over seeds, then each (variant, tag) is compared with its baselines
(default dualview_full, no tag; per run via "baselines" in experiments.json, phase C2 PLAN D5) in
the same dataset by a paired Wilcoxon signed-rank test. Phase E (E2): the "analyses" pairs of
experiments.json get their own table and Holm family <dataset>/analysis (analysis_wilcoxon_table).
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

BASE_VARIANT = "dualview_full"
DEFAULT_BASELINES = (BASE_VARIANT,)  # runs without "baselines" in experiments.json
WILCOXON_METRIC = "ndcg@10"
WILCOXON_COLUMNS = ["family", "dataset", "comparison", "stat", "p", "p_holm", "n_users", "n_nonzero",
                    "median_diff", "mean_diff", "rank_biserial", "frac_pos", "frac_neg", "frac_zero",
                    "n_seeds_base", "n_seeds_other"]


def paired_wilcoxon(base: pd.Series, other: pd.Series) -> dict:
    """D8: paired test of base − other over users present in both (inner join on user_idx).

    zero_method="pratt" (zeros ranked, then dropped), two-sided. No shared user → stat, p and
    rank_biserial NaN (no data, code review C4). All diffs zero → stat 0, p 1, rank_biserial 0
    without calling scipy.
    """
    base, other = base.align(other, join="inner")
    diff = (base - other).to_numpy(dtype=float)
    nonzero = diff[diff != 0]
    if len(diff) == 0:
        stat, p, r = float("nan"), float("nan"), float("nan")
    elif len(nonzero) == 0:
        stat, p, r = 0.0, 1.0, 0.0
    else:
        res = sps.wilcoxon(diff, zero_method="pratt", alternative="two-sided")
        stat, p = float(res.statistic), float(res.pvalue)
        r = _rank_biserial(nonzero)
    n = len(diff)
    return {"stat": stat, "p": p, "n_users": n, "n_nonzero": len(nonzero),
            "median_diff": float(np.median(diff)) if n else float("nan"),
            "mean_diff": float(diff.mean()) if n else float("nan"), "rank_biserial": r,
            "frac_pos": float((diff > 0).mean()) if n else float("nan"),
            "frac_neg": float((diff < 0).mean()) if n else float("nan"),
            "frac_zero": float((diff == 0).mean()) if n else float("nan")}


def _rank_biserial(nonzero: np.ndarray) -> float:
    """r = (R+ − R−) / (R+ + R−), ranks of |diff| over the nonzero diffs only (D8). p uses pratt
    ranks (zeros ranked, then dropped), so the two rankings differ by design."""
    ranks = sps.rankdata(np.abs(nonzero))
    r_pos, r_neg = ranks[nonzero > 0].sum(), ranks[nonzero < 0].sum()
    return float((r_pos - r_neg) / (r_pos + r_neg))


def holm(pvals) -> np.ndarray:
    """Holm–Bonferroni step-down adjusted p-values (monotone, capped at 1), in input order. NaN
    p-values (no shared users) stay NaN and are not counted in the family size m (C4)."""
    p = np.asarray(pvals, dtype=float)
    adjusted = np.full(len(p), np.nan)
    finite = np.flatnonzero(np.isfinite(p))
    m = len(finite)
    order = finite[np.argsort(p[finite])]
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    return adjusted


def _tier_lookup(exp: dict) -> dict:
    """(variant, tag) -> (tier, mode, baselines) from configs/experiments.json; no tag = "";
    baselines = the run's "baselines" (untagged variants), default (dualview_full,). A baseline that
    is not a key of exp["variants"] raises ValueError: it would never match a result and its
    comparisons would vanish silently (code review EH2)."""
    lookup = {}
    for tier, spec in exp["tiers"].items():
        for run in spec["runs"]:
            baselines = tuple(run.get("baselines", DEFAULT_BASELINES))
            unknown = [b for b in baselines if b not in exp["variants"]]
            if unknown:
                raise ValueError(f"tier {tier} run {_run_name(run['variant'], run.get('tag') or '')}: baselines "
                                 f"{unknown} are not untagged variants of experiments.json {sorted(exp['variants'])}")
            lookup[(run["variant"], run.get("tag") or "")] = (tier, run.get("mode", "train"), baselines)
    return lookup


def _run_name(variant: str, tag: str) -> str:
    return f"{variant}__{tag}" if tag else variant


def wilcoxon_table(per_user: pd.DataFrame, exp: dict) -> pd.DataFrame:
    """D8: per dataset, each baseline b of a run vs that run on per-user NDCG@10 ("b vs run");
    baselines come from the run's "baselines" (default dualview_full), and a baseline with no
    results in the dataset is skipped for that comparison only (phase C2 PLAN D5).
    Holm per family (dataset, tier of the comparison run); runs in no tier get family
    <dataset>/untiered; eval-only runs are excluded. Each pair is averaged over the seeds present
    in BOTH runs only (an interrupted tier must not pair a 3-seed mean with a 1-seed one);
    n_seeds_base / n_seeds_other report the seeds each run has (code review C2)."""
    lookup = _tier_lookup(exp)
    rows = []
    for dataset, ds in per_user.groupby("dataset", sort=True):
        runs = {key: g for key, g in ds.groupby(["variant", "tag"], sort=True)}
        for (variant, tag), other in runs.items():
            tier, mode, baselines = lookup.get((variant, tag), ("untiered", "train", DEFAULT_BASELINES))
            if mode == "eval_only":  # same checkpoint, other evaluation protocol: not a paired test
                continue
            for b in baselines:
                if (variant, tag) == (b, "") or (b, "") not in runs:  # itself, or baseline has no results
                    continue
                rows.append(_wilcoxon_row(f"{dataset}/{tier}", dataset, f"{b} vs {_run_name(variant, tag)}",
                                          runs[(b, "")], other))
    return _apply_holm(rows)


ANALYSIS_FAMILY = "analysis"


def _analysis_pairs(exp: dict) -> list[tuple[str, str]]:
    """experiments.json "analyses" -> [(base, run)] of untagged variants; no block -> []. An entry
    without "base"/"run", or a name that is not a key of exp["variants"], raises ValueError (EH2), and
    so do base == run and a pair listed twice: either would make the Holm family size wrong
    (phase E review L2)."""
    pairs = []
    for entry in exp.get("analyses", []):
        if not {"base", "run"} <= set(entry):
            raise ValueError(f"analyses entry {entry}: needs keys 'base' and 'run'")
        for name in (entry["base"], entry["run"]):
            if name not in exp["variants"]:
                raise ValueError(f"analyses entry {entry}: {name!r} is not an untagged variant of "
                                 f"experiments.json {sorted(exp['variants'])}")
        pair = (entry["base"], entry["run"])
        if pair[0] == pair[1]:
            raise ValueError(f"analyses entry {entry}: base and run must differ")
        if pair in pairs:
            raise ValueError(f"analyses entry {entry}: the pair {pair} appears more than once")
        pairs.append(pair)
    return pairs


def analysis_wilcoxon_table(per_user: pd.DataFrame, exp: dict) -> pd.DataFrame:
    """Phase E (E2): the "analyses" comparisons of experiments.json (base vs run, untagged runs only)
    per dataset, in their own Holm family <dataset>/analysis, so the tier families of wilcoxon_table
    and their p_holm are untouched. A dataset without results for base or run is skipped. Same
    columns, seed pairing and paired test as wilcoxon_table."""
    pairs = _analysis_pairs(exp)
    rows = []
    for dataset, ds in per_user.groupby("dataset", sort=True):
        runs = {key: g for key, g in ds.groupby(["variant", "tag"], sort=True)}
        for base, run in pairs:
            if (base, "") in runs and (run, "") in runs:
                rows.append(_wilcoxon_row(f"{dataset}/{ANALYSIS_FAMILY}", dataset, f"{base} vs {run}",
                                          runs[(base, "")], runs[(run, "")]))
    return _apply_holm(rows)


def _wilcoxon_row(family: str, dataset: str, comparison: str, base: pd.DataFrame, other: pd.DataFrame) -> dict:
    """One Wilcoxon row: paired test of base − other over the seeds present in BOTH runs (code review C2)."""
    shared = set(base["seed"]) & set(other["seed"])
    res = paired_wilcoxon(_seed_mean(base, shared), _seed_mean(other, shared))
    return {"family": family, "dataset": dataset, "comparison": comparison, **res,
            "n_seeds_base": base["seed"].nunique(), "n_seeds_other": other["seed"].nunique()}


def _apply_holm(rows: list[dict]) -> pd.DataFrame:
    """Rows -> table with WILCOXON_COLUMNS; p_holm = Holm within each family."""
    table = pd.DataFrame(rows, columns=[c for c in WILCOXON_COLUMNS if c != "p_holm"])
    table["p_holm"] = np.nan
    for _, idx in table.groupby("family").groups.items():
        table.loc[idx, "p_holm"] = holm(table.loc[idx, "p"])
    return table[WILCOXON_COLUMNS]


def _seed_mean(run: pd.DataFrame, seeds) -> pd.Series:
    """Per-user NDCG@10 averaged over the given seeds (index user_idx)."""
    return run[run["seed"].isin(seeds)].groupby("user_idx")[WILCOXON_METRIC].mean()


RUN_DIR_PATTERN = re.compile(r"seed(\d+)")
DEFAULT_EXCLUDED_TAGS = ("smoke",)  # D12
KEYS = ["dataset", "variant", "tag"]


def _excluded(tag: str, include_tags) -> bool:
    """D12: tag "smoke" and every "smoke_*" tag (e.g. smoke_lw2, T11) are dropped unless the tag
    itself or its family ("smoke") is in include_tags."""
    return tag not in include_tags and any(
        (tag == family or tag.startswith(family + "_")) and family not in include_tags
        for family in DEFAULT_EXCLUDED_TAGS)


def collect(results_root: Path, include_tags=()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Finished runs under results_root/<dataset>/<variant>[__<tag>]/seed<k>/ ->
    (runs: dataset, variant, tag, seed, hr@k, ndcg@k; per_user: dataset, variant, tag, seed,
    user_idx, ndcg@10). No tag = "". Smoke tags are dropped unless included (_excluded, D12)."""
    runs, per_user = [], []
    for seed_dir in sorted(Path(results_root).glob("*/*/seed*")):
        m = RUN_DIR_PATTERN.fullmatch(seed_dir.name)
        if not m or not all((seed_dir / f).is_file() for f in ("test.json", "per_user_test.csv")):
            continue
        variant, _, tag = seed_dir.parent.name.partition("__")
        if _excluded(tag, include_tags):
            continue
        key = {"dataset": seed_dir.parent.parent.name, "variant": variant, "tag": tag, "seed": int(m[1])}
        test = json.loads((seed_dir / "test.json").read_text())
        runs.append({**key, **{f"hr@{k}": v for k, v in test["hr"].items()},
                     **{f"ndcg@{k}": v for k, v in test["ndcg"].items()}})
        users = pd.read_csv(seed_dir / "per_user_test.csv", usecols=["user_idx", WILCOXON_METRIC])
        per_user.append(users.assign(**key))
    per_user_df = (pd.concat(per_user, ignore_index=True) if per_user
                   else pd.DataFrame(columns=["user_idx", WILCOXON_METRIC]))
    return (pd.DataFrame(runs, columns=None if runs else KEYS + ["seed"]),
            per_user_df.reindex(columns=KEYS + ["seed", "user_idx", WILCOXON_METRIC]))


def mean_std_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Per (dataset, variant, tag): <metric>_mean, <metric>_std (ddof=1) and n_seeds."""
    if runs.empty:
        return pd.DataFrame(columns=KEYS + ["n_seeds"])
    metrics = [c for c in runs.columns if c not in KEYS + ["seed"]]
    g = runs.groupby(KEYS)
    table = g[metrics].agg(["mean", "std"])
    table.columns = [f"{metric}_{stat}" for metric, stat in table.columns]
    table["n_seeds"] = g.size()
    return table.reset_index()


THESIS_VS_V2_COLUMNS = ["origin", "table", "dataset", "model", "metric", "value", "std", "n_seeds",
                        "source", "note"]


def thesis_vs_v2(table: pd.DataFrame, thesis_csv: Path) -> pd.DataFrame:
    """D9: long format, origin ∈ {thesis, v2}. Thesis rows as-is (thesis_* names, note kept); v2
    rows from mean_std_table, model = variant or variant__tag. No join or mapping between them."""
    thesis = pd.read_csv(thesis_csv, dtype={"table": str}).assign(origin="thesis")
    metrics = [c[: -len("_mean")] for c in table.columns if c.endswith("_mean")]
    v2 = [{"origin": "v2", "table": "", "dataset": row["dataset"],
           "model": _run_name(row["variant"], row["tag"]), "metric": metric,
           "value": row[f"{metric}_mean"], "std": row[f"{metric}_std"], "n_seeds": row["n_seeds"],
           "source": "v2", "note": ""}
          for _, row in table.iterrows() for metric in metrics]
    return pd.concat([thesis, pd.DataFrame(v2, columns=THESIS_VS_V2_COLUMNS)],
                     ignore_index=True)[THESIS_VS_V2_COLUMNS]


def summary_tables(results_root: Path, exp: dict, thesis_csv: Path, include_tags=()) -> dict:
    """{csv name: DataFrame} for metrics_mean_std.csv, wilcoxon.csv, thesis_vs_v2.csv and
    wilcoxon_analyses.csv (phase E, E2)."""
    runs, per_user = collect(results_root, include_tags=include_tags)
    table = mean_std_table(runs)
    return {"metrics_mean_std.csv": table, "wilcoxon.csv": wilcoxon_table(per_user, exp),
            "thesis_vs_v2.csv": thesis_vs_v2(table, thesis_csv),
            "wilcoxon_analyses.csv": analysis_wilcoxon_table(per_user, exp)}
