"""Summary statistics (phase B PLAN T8): mean ± std, paired Wilcoxon with Holm, thesis vs v2."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from golden_record import GOLDEN_DIR, golden_files
from simdcl.experiment import REPO_ROOT, load_experiments
from simdcl.stats import (WILCOXON_COLUMNS, analysis_wilcoxon_table, collect, holm, mean_std_table,
                          paired_wilcoxon, summary_tables, thesis_vs_v2, wilcoxon_table)

THESIS_CSV = REPO_ROOT / "data" / "thesis_results.csv"
N_USERS = 40
P_ONE = 1.0


def _series(values):
    return pd.Series(values, index=pd.RangeIndex(len(values), name="user_idx"), dtype=float)


def test_identical_variants_p1_r0():
    """
    Given identical per-user NDCG@10 for both runs
    When paired_wilcoxon
    Then p = 1, rank_biserial = 0 and n_nonzero = 0 — all-zero differences are handled without a
    scipy call, which would otherwise fail or return NaN (D8).
    """
    # Arrange
    values = _series(np.linspace(0.0, 1.0, N_USERS))

    # Act
    res = paired_wilcoxon(values, values.copy())

    # Assert
    assert (res["p"], res["rank_biserial"], res["n_nonzero"]) == (P_ONE, 0.0, 0)


ALPHA = 0.05
DIFF_SEED = 0
BETTER_USERS = 36  # of N_USERS


def test_better_variant_small_p_positive_r():
    # Arrange: base higher for BETTER_USERS of N_USERS users
    rng = np.random.default_rng(DIFF_SEED)
    other = _series(rng.uniform(0.0, 0.5, N_USERS))
    gain = np.where(np.arange(N_USERS) < BETTER_USERS, rng.uniform(0.05, 0.3, N_USERS), -rng.uniform(0.0, 0.05, N_USERS))
    base = _series(other.to_numpy() + gain)

    # Act
    res = paired_wilcoxon(base, other)

    # Assert
    assert res["p"] < ALPHA
    assert res["rank_biserial"] > 0


ZERO_FRACTION = 0.8
N_ZERO_USERS = 100


def test_many_zeros_pratt_and_n_nonzero():
    """
    Given 80% zero differences (common for NDCG@10: most users are a miss in both runs)
    When paired_wilcoxon
    Then n_nonzero counts the nonzero diffs, p equals scipy's wilcoxon with zero_method="pratt"
    and frac_pos + frac_neg + frac_zero == 1 (D8).
    """
    # Arrange
    rng = np.random.default_rng(DIFF_SEED)
    n_zero = int(ZERO_FRACTION * N_ZERO_USERS)
    diff = np.concatenate([np.zeros(n_zero), rng.normal(0.05, 0.1, N_ZERO_USERS - n_zero)])
    other = _series(rng.uniform(0.0, 0.5, N_ZERO_USERS))
    base = _series(other.to_numpy() + diff)
    expected_p = sps.wilcoxon(base - other, zero_method="pratt").pvalue

    # Act
    res = paired_wilcoxon(base, other)

    # Assert
    assert res["n_nonzero"] == N_ZERO_USERS - n_zero
    assert res["p"] == pytest.approx(expected_p)
    assert res["frac_pos"] + res["frac_neg"] + res["frac_zero"] == pytest.approx(1.0)


BASE_USERS = range(0, 10)
OTHER_USERS = range(5, 15)
SHARED_USERS = 5  # users 5..9


def test_wilcoxon_pairs_only_shared_users():
    """
    Given base with users 0–9 and other with users 5–14 (a user missing from one run's test set)
    When paired_wilcoxon
    Then only the 5 shared users are paired (inner join, D8) and p is finite — an outer join would
    pair users with NaN and change n_users and p (code review finding T1).
    """
    # Arrange
    rng = np.random.default_rng(DIFF_SEED)
    base = pd.Series(rng.uniform(0.3, 0.6, len(BASE_USERS)), index=pd.Index(BASE_USERS, name="user_idx"))
    other = pd.Series(rng.uniform(0.0, 0.3, len(OTHER_USERS)), index=pd.Index(OTHER_USERS, name="user_idx"))

    # Act
    res = paired_wilcoxon(base, other)

    # Assert
    assert res["n_users"] == SHARED_USERS
    assert np.isfinite(res["p"])


HOLM_P = [0.01, 0.04, 0.03]
HOLM_EXPECTED = [0.03, 0.06, 0.06]  # sorted 0.01·3, max(0.03, 0.03·2), max(0.06, 0.04·1)


def test_holm_matches_hand_example():
    # Act
    adjusted = holm(HOLM_P)

    # Assert
    np.testing.assert_allclose(adjusted, HOLM_EXPECTED)


DS = "ds"
SEEDS = (42, 43, 44)
TABLE_USERS = 30
VARIANTS = {"dualview_full": {}, "trm_only": {}, "gnn_only": {}, "simdcl_single": {}}  # as experiments.json
EXP = {"variants": VARIANTS, "tiers": {
    "1": {"runs": [{"variant": "dualview_full"}, {"variant": "trm_only"}, {"variant": "gnn_only"}]},
    "2a": {"runs": [{"variant": "dualview_full", "tag": "no_cl"}]},
    "3": {"runs": [{"variant": "dualview_full", "tag": "exclude_seen_false", "mode": "eval_only"}]},
}}


def _per_user(runs, dataset=DS):
    """runs: {(variant, tag): offset} -> per_user rows; NDCG@10 = base value + offset + seed noise."""
    rng = np.random.default_rng(DIFF_SEED)
    base = rng.uniform(0.0, 0.6, TABLE_USERS)
    rows = []
    for (variant, tag), offset in runs.items():
        for seed in SEEDS:
            noise = np.random.default_rng(seed).normal(0.0, 0.02, TABLE_USERS)
            values = np.clip(base + offset + noise, 0.0, 1.0)
            rows += [{"dataset": dataset, "variant": variant, "tag": tag, "seed": seed, "user_idx": u,
                      "ndcg@10": v} for u, v in enumerate(values)]
    return pd.DataFrame(rows)


TIER1_RUNS = {("dualview_full", ""): 0.0, ("trm_only", ""): -0.05, ("gnn_only", ""): -0.02}
TIER2A_RUNS = {("dualview_full", "no_cl"): -0.01}


EXP_C2 = {"variants": VARIANTS, "tiers": {**EXP["tiers"], "c2": {"runs": [
    {"variant": "dualview_full", "tag": "legacy", "baselines": ["trm_only", "dualview_full"]},
    {"variant": "trm_only", "tag": "legacy_last", "baselines": ["trm_only"]},
]}}}
C2_RUNS = {("dualview_full", "legacy"): -0.03, ("trm_only", "legacy_last"): -0.06}
C2_FAMILY = f"{DS}/c2"
EXPECTED_C2_COMPARISONS = [
    "trm_only vs dualview_full__legacy",
    "dualview_full vs dualview_full__legacy",
    "trm_only vs trm_only__legacy_last",
]


def test_c2_comparisons_per_run_baselines():
    """
    Given Tier 1 results plus dualview_full__legacy and trm_only__legacy_last
    When wilcoxon_table reads each run's baselines from experiments.json
    Then the c2 family holds exactly the three baseline comparisons, in baseline order — legacy
    dualview is compared with trm_only and with the fixed dualview_full, legacy trm_only only with
    trm_only (phase C2 PLAN D5).
    """
    # Act
    table = wilcoxon_table(_per_user({**TIER1_RUNS, **C2_RUNS}), EXP_C2)

    # Assert
    c2 = table[table["family"] == C2_FAMILY]
    assert list(c2["comparison"]) == EXPECTED_C2_COMPARISONS


def test_c2_holm_family_size_three():
    """
    Given Tier 1 and c2 results
    When wilcoxon_table runs
    Then the c2 rows' p_holm is Holm over exactly those three p-values, and the Tier 1 rows equal a
    table without c2 — per-run baselines add comparisons to the c2 family only.
    """
    # Arrange
    tier1_only = wilcoxon_table(_per_user(TIER1_RUNS), EXP_C2)

    # Act
    table = wilcoxon_table(_per_user({**TIER1_RUNS, **C2_RUNS}), EXP_C2)

    # Assert
    c2 = table[table["family"] == C2_FAMILY]
    assert len(c2) == len(EXPECTED_C2_COMPARISONS)
    np.testing.assert_array_equal(c2["p_holm"].to_numpy(), holm(c2["p"]))
    pd.testing.assert_frame_equal(table[table["family"] == f"{DS}/1"].reset_index(drop=True), tier1_only)


@pytest.mark.parametrize(
    ("present", "expected"),
    [
        ({**TIER1_RUNS, **C2_RUNS}, EXPECTED_C2_COMPARISONS),
        ({k: v for k, v in {**TIER1_RUNS, **C2_RUNS}.items() if k != ("trm_only", "")},
         ["dualview_full vs dualview_full__legacy"]),
        ({k: v for k, v in {**TIER1_RUNS, **C2_RUNS}.items() if k != ("dualview_full", "")},
         ["trm_only vs dualview_full__legacy", "trm_only vs trm_only__legacy_last"]),
    ],
    ids=["all_present", "no_trm_only", "no_dualview_full"],
)
def test_missing_baseline_skipped(present, expected):
    """
    Given c2 results where one baseline has no results in the dataset
    When wilcoxon_table runs
    Then only comparisons against that baseline are dropped, without error — a missing
    dualview_full no longer hides trm_only vs trm_only__legacy_last (replaces the dataset-level skip).
    """
    # Act
    table = wilcoxon_table(_per_user(present), EXP_C2)

    # Assert
    c2 = list(table.loc[table["family"] == C2_FAMILY, "comparison"])
    assert c2 == expected


@pytest.mark.parametrize("bad_baseline", ["trm-only", "dualview_full__no_cl"], ids=["typo", "tagged"])
def test_unknown_baseline_name_rejected(bad_baseline):
    """
    Given a run whose "baselines" names something that is not an untagged variant of experiments.json
    When wilcoxon_table runs
    Then ValueError naming the baseline — otherwise its comparisons would vanish silently and shrink
    the Holm family (code review EH2).
    """
    # Arrange
    exp = {"variants": VARIANTS, "tiers": {**EXP["tiers"], "c2": {"runs": [
        {"variant": "trm_only", "tag": "legacy_last", "baselines": [bad_baseline]}]}}}

    # Act / Assert
    with pytest.raises(ValueError, match=bad_baseline):
        wilcoxon_table(_per_user({**TIER1_RUNS, **C2_RUNS}), exp)


ANALYSIS_BASE, ANALYSIS_RUN = "trm_only", "simdcl_single"
ANALYSIS_RUNS = {**TIER1_RUNS, (ANALYSIS_RUN, ""): -0.02}  # TIER1_RUNS has no simdcl_single
EXP_ANALYSES = {**EXP, "analyses": [{"base": ANALYSIS_BASE, "run": ANALYSIS_RUN}]}
ANALYSIS_COMPARISON = f"{ANALYSIS_BASE} vs {ANALYSIS_RUN}"
ANALYSIS_FAMILY = f"{DS}/analysis"


def _analysis_seed_mean(per_user, variant):
    rows = per_user[(per_user["variant"] == variant) & (per_user["tag"] == "")]
    return rows.groupby("user_idx")["ndcg@10"].mean()


def test_analysis_table_expected_rows():
    """
    Given untagged trm_only and simdcl_single runs (3 seeds each) and an "analyses" block
    When analysis_wilcoxon_table runs
    Then one row, family ds/analysis, comparison "trm_only vs simdcl_single", equal to the paired
    test of the two seed-mean series — the CL effect on the Transformer gets its own Holm family,
    so the published Tier 1 p_holm values stay untouched (phase E, E2).
    """
    # Arrange
    per_user = _per_user(ANALYSIS_RUNS)
    expected = paired_wilcoxon(_analysis_seed_mean(per_user, ANALYSIS_BASE),
                               _analysis_seed_mean(per_user, ANALYSIS_RUN))

    # Act
    table = analysis_wilcoxon_table(per_user, EXP_ANALYSES)

    # Assert
    assert list(table.columns) == WILCOXON_COLUMNS
    assert table[["family", "dataset", "comparison"]].values.tolist() == [[ANALYSIS_FAMILY, DS, ANALYSIS_COMPARISON]]
    row = table.iloc[0]
    assert (row["p"], row["mean_diff"], row["n_users"]) == (expected["p"], expected["mean_diff"], expected["n_users"])
    assert (row["n_seeds_base"], row["n_seeds_other"]) == (len(SEEDS), len(SEEDS))


OTHER_DS = "ds2"


def test_analysis_holm_per_dataset_family():
    # Arrange
    per_user = pd.concat([_per_user(ANALYSIS_RUNS), _per_user(ANALYSIS_RUNS, dataset=OTHER_DS)])

    # Act
    table = analysis_wilcoxon_table(per_user, EXP_ANALYSES)

    # Assert
    assert list(table["family"]) == [ANALYSIS_FAMILY, f"{OTHER_DS}/analysis"]
    np.testing.assert_array_equal(table["p_holm"].to_numpy(), table["p"].to_numpy())  # family of 1


def test_analysis_ignores_tagged_runs():
    """
    Given simdcl_single__x and trm_only__smoke next to the untagged runs
    When analysis_wilcoxon_table runs
    Then only the untagged comparison appears — the analysis family compares the Tier 1 runs, never
    a tagged ablation or smoke run.
    """
    # Arrange
    tagged = {(ANALYSIS_RUN, "x"): 0.03, (ANALYSIS_BASE, "smoke"): -0.04}

    # Act
    table = analysis_wilcoxon_table(_per_user({**ANALYSIS_RUNS, **tagged}), EXP_ANALYSES)

    # Assert
    assert list(table["comparison"]) == [ANALYSIS_COMPARISON]
    pd.testing.assert_frame_equal(table, analysis_wilcoxon_table(_per_user(ANALYSIS_RUNS), EXP_ANALYSES))


def test_analysis_without_block_is_empty():
    # Act
    table = analysis_wilcoxon_table(_per_user(ANALYSIS_RUNS), EXP)

    # Assert
    assert table.empty
    assert list(table.columns) == WILCOXON_COLUMNS


def test_wilcoxon_table_unchanged_by_analyses_block():
    """
    Given the same per-user results
    When wilcoxon_table runs with and without an "analyses" block
    Then both tables are equal — the block only feeds wilcoxon_analyses.csv, so wilcoxon.csv stays
    byte-identical (SPEC-PHASE-E §1.2).
    """
    # Arrange
    per_user = _per_user(ANALYSIS_RUNS)

    # Act
    with_block = wilcoxon_table(per_user, EXP_ANALYSES)

    # Assert
    pd.testing.assert_frame_equal(with_block, wilcoxon_table(per_user, EXP))


@pytest.mark.parametrize("slot", ["base", "run"])
@pytest.mark.parametrize("bad_name", ["trm_onyl", "simdcl_single__x"], ids=["typo", "tagged"])
def test_analysis_unknown_name_raises(bad_name, slot):
    """
    Given an analyses entry whose base or run is not an untagged variant
    When the analysis table is built
    Then ValueError names it — a typo in run would otherwise look like a missing run and the
    dataset would be skipped silently (phase E review M4).
    """
    # Arrange
    exp = {**EXP, "analyses": [{"base": ANALYSIS_BASE, "run": ANALYSIS_RUN, slot: bad_name}]}

    # Act / Assert
    with pytest.raises(ValueError, match=bad_name):
        analysis_wilcoxon_table(_per_user(ANALYSIS_RUNS), exp)


SELF_PAIR = {"base": ANALYSIS_BASE, "run": ANALYSIS_BASE}
PAIR = {"base": ANALYSIS_BASE, "run": ANALYSIS_RUN}


@pytest.mark.parametrize("analyses, message", [
    ([SELF_PAIR], "base and run must differ"),
    ([PAIR, dict(PAIR)], "appears more than once"),
], ids=["self_pair", "duplicate"])
def test_analysis_invalid_pairs_raise(analyses, message):
    """
    Given an analyses entry comparing a variant with itself, or the same pair listed twice
    When the analysis table is built
    Then ValueError — a self pair is a meaningless test (p = 1), and a duplicate silently enlarges
    the <dataset>/analysis Holm family and changes every p_holm in it (phase E review L2).
    """
    # Arrange
    exp = {**EXP, "analyses": analyses}

    # Act / Assert
    with pytest.raises(ValueError, match=message):
        analysis_wilcoxon_table(_per_user(ANALYSIS_RUNS), exp)


def test_analysis_entry_missing_key_raises():
    # Arrange
    exp = {**EXP, "analyses": [{"base": ANALYSIS_BASE}]}

    # Act / Assert
    with pytest.raises(ValueError, match="needs keys 'base' and 'run'"):
        analysis_wilcoxon_table(_per_user(ANALYSIS_RUNS), exp)


def test_analysis_skips_dataset_missing_a_run():
    # Arrange
    without_run = {k: v for k, v in ANALYSIS_RUNS.items() if k != (ANALYSIS_RUN, "")}
    per_user = pd.concat([_per_user(ANALYSIS_RUNS), _per_user(without_run, dataset=OTHER_DS)])

    # Act
    table = analysis_wilcoxon_table(per_user, EXP_ANALYSES)

    # Assert
    assert list(table["dataset"]) == [DS]


@pytest.mark.parametrize("include_tags", [(), ("smoke",)], ids=["default", "include_smoke"])
def test_analysis_unaffected_by_include_tags(tmp_path, include_tags):
    # Arrange
    thesis_csv = tmp_path / "thesis.csv"
    THESIS_ROWS.to_csv(thesis_csv, index=False)
    _write_runs(tmp_path / "results", {**ANALYSIS_RUNS, **SMOKE_RUN})
    expected = analysis_wilcoxon_table(_per_user(ANALYSIS_RUNS), EXP_ANALYSES)

    # Act
    tables = summary_tables(tmp_path / "results", EXP_ANALYSES, thesis_csv, include_tags=include_tags)

    # Assert
    pd.testing.assert_frame_equal(tables[ANALYSIS_FILE], expected)


def test_tier1_p_holm_stable_when_other_tiers_added():
    """
    Given Tier 1 results for one dataset
    When Tier 2a results are added and wilcoxon_table runs again
    Then the Tier 1 rows (family ds/1) keep identical p_holm and the 2a rows get family ds/2a —
    Holm is applied per (dataset, tier), so published Tier 1 p-values never change when later
    tiers finish (D8).
    """
    # Arrange
    tier1_only = wilcoxon_table(_per_user(TIER1_RUNS), EXP)

    # Act
    both = wilcoxon_table(_per_user({**TIER1_RUNS, **TIER2A_RUNS}), EXP)

    # Assert
    tier1_rows = both[both["family"] == f"{DS}/1"].reset_index(drop=True)
    pd.testing.assert_series_equal(tier1_rows["p_holm"], tier1_only["p_holm"].reset_index(drop=True))
    assert set(both["family"]) == {f"{DS}/1", f"{DS}/2a"}


TOPKS = (5, 10, 20)


def _write_run(results_root, dataset, variant, tag, seed, ndcg10, hr10=0.5):
    """Synthetic runner output: test.json, per_user_test.csv, config.json."""
    name = f"{variant}__{tag}" if tag else variant
    out = results_root / dataset / name / f"seed{seed}"
    out.mkdir(parents=True)
    (out / "config.json").write_text("{}\n")
    (out / "test.json").write_text(json.dumps({"hr": {str(k): hr10 for k in TOPKS},
                                               "ndcg": {str(k): float(np.mean(ndcg10)) for k in TOPKS}}))
    pd.DataFrame({"user_idx": range(len(ndcg10)), "rank": 1, **{f"ndcg@{k}": ndcg10 for k in TOPKS}}).to_csv(
        out / "per_user_test.csv", index=False)
    return out


def _write_runs(results_root, runs, dataset=DS):
    per_user = _per_user(runs, dataset)
    for (variant, tag, seed), g in per_user.groupby(["variant", "tag", "seed"]):
        _write_run(results_root, dataset, variant, tag, seed, g["ndcg@10"].to_numpy())


EVAL_ONLY_RUN = {("dualview_full", "exclude_seen_false"): 0.01}


def test_eval_only_runs_excluded_from_wilcoxon(tmp_path):
    """
    Given Tier 1 runs and an exclude_seen_false (eval-only) run dir
    When the Wilcoxon and mean ± std tables are built
    Then the eval-only run has no Wilcoxon row but does appear in mean_std_table — it re-evaluates
    the same checkpoint under another protocol, so a paired test against it is meaningless (D8).
    """
    # Arrange
    _write_runs(tmp_path, {**TIER1_RUNS, **EVAL_ONLY_RUN})
    runs, per_user = collect(tmp_path)

    # Act
    wilcoxon = wilcoxon_table(per_user, EXP)
    table = mean_std_table(runs)

    # Assert
    assert not wilcoxon["comparison"].str.contains("exclude_seen_false").any()
    assert "exclude_seen_false" in set(table["tag"])


RANK_BISERIAL_DIFFS = [0, 0, 1, 2, -3]


def test_rank_biserial_uses_nonzero_ranks():
    """
    Given diffs [0, 0, 1, 2, −3]
    When paired_wilcoxon
    Then rank_biserial = (1 + 2 − 3) / (1 + 2 + 3) = 0: ranks of |diff| over the nonzero diffs
    only, as documented (D8); ranking the zeros too would give (3 + 4 − 5) / 12 ≈ 0.17.
    """
    # Arrange
    other = _series(np.zeros(len(RANK_BISERIAL_DIFFS)))
    base = _series(RANK_BISERIAL_DIFFS)

    # Act
    res = paired_wilcoxon(base, other)

    # Assert
    assert res["rank_biserial"] == 0.0


SEED_HR10 = {42: 0.1, 43: 0.2, 44: 0.4}


def test_mean_std_over_seeds(tmp_path):
    # Arrange
    for seed, hr10 in SEED_HR10.items():
        _write_run(tmp_path, DS, "dualview_full", "", seed, np.full(TABLE_USERS, 0.3), hr10=hr10)
    runs, _ = collect(tmp_path)

    # Act
    row = mean_std_table(runs).iloc[0]

    # Assert
    values = pd.Series(list(SEED_HR10.values()))
    assert row["hr@10_mean"] == pytest.approx(values.mean())
    assert row["hr@10_std"] == pytest.approx(values.std(ddof=1))
    assert row["n_seeds"] == len(SEED_HR10)


THESIS_ROWS = pd.DataFrame([
    {"table": "4.4", "dataset": DS, "model": "thesis_proposed", "metric": "ndcg@10", "value": 0.0681,
     "source": "Skripsi Tabel 4.4", "note": "Tabel 4.12 menulis 0.0680"},
    {"table": "4.12", "dataset": DS, "model": "thesis_SASRec", "metric": "hr@10", "value": 0.1, "source": "x",
     "note": ""},
])


def test_thesis_rows_not_mapped(tmp_path):
    """
    Given the thesis CSV and a v2 mean ± std table for the same dataset
    When thesis_vs_v2
    Then thesis rows keep their thesis_* names and notes, an origin column separates them from v2
    rows, and no row carries values from both — thesis models must not be mapped to v2 variants
    (D9).
    """
    # Arrange
    thesis_csv = tmp_path / "thesis.csv"
    THESIS_ROWS.to_csv(thesis_csv, index=False)
    _write_runs(tmp_path / "results", {**TIER1_RUNS, **TIER2A_RUNS})
    runs, _ = collect(tmp_path / "results")

    # Act
    long = thesis_vs_v2(mean_std_table(runs), thesis_csv)

    # Assert
    thesis = long[long["origin"] == "thesis"]
    v2 = long[long["origin"] == "v2"]
    assert set(long["origin"]) == {"thesis", "v2"}
    assert list(thesis["model"]) == list(THESIS_ROWS["model"])
    assert list(thesis["note"].fillna("")) == list(THESIS_ROWS["note"].fillna(""))
    assert not v2["model"].str.startswith("thesis_").any()
    assert "dualview_full__no_cl" in set(v2["model"])
    assert len(long) == len(THESIS_ROWS) + len(v2)


SMOKE_RUN = {("trm_only", "smoke"): -0.03}
SUMMARY_FILES = ("metrics_mean_std.csv", "wilcoxon.csv", "thesis_vs_v2.csv")
ANALYSIS_FILE = "wilcoxon_analyses.csv"  # phase E: untagged runs only, tested separately


def _mentions_smoke(df):
    return df.astype(str).apply(lambda col: col.str.contains("smoke")).any().any()


@pytest.mark.parametrize("include_tags", [(), ("smoke",)], ids=["default", "include_smoke"])
def test_smoke_runs_excluded_by_default(tmp_path, include_tags):
    """
    Given a trm_only__smoke run next to Tier 1 runs
    When collect and the three summary tables are built
    Then the smoke run is absent by default and present with include_tags=("smoke",) — 2-epoch
    smoke runs must never enter a summary by accident (D12).
    """
    # Arrange
    thesis_csv = tmp_path / "thesis.csv"
    THESIS_ROWS.to_csv(thesis_csv, index=False)
    _write_runs(tmp_path / "results", {**TIER1_RUNS, **SMOKE_RUN})

    # Act
    runs, per_user = collect(tmp_path / "results", include_tags=include_tags)
    tables = summary_tables(tmp_path / "results", EXP, thesis_csv, include_tags=include_tags)

    # Assert
    expected = bool(include_tags)
    assert ("smoke" in set(runs["tag"])) == expected
    assert ("smoke" in set(per_user["tag"])) == expected
    assert set(tables) == set(SUMMARY_FILES) | {ANALYSIS_FILE}
    assert all(_mentions_smoke(tables[name]) == expected for name in SUMMARY_FILES)


def test_collect_ignores_non_run_layouts(tmp_path):
    """
    Given proper run dirs plus a phase-A-style results/smoke/ml-1m/test.json, a profile/x.json and
    a seed42.incomplete-<ts> dir that even contains a test.json
    When collect
    Then only the <ds>/<variant>[__<tag>]/seed<k> runs are returned (G7). The incomplete dir sits
    under a variant with no proper run and row counts are checked, so a leak cannot hide behind
    a duplicate key.
    """
    # Arrange
    _write_runs(tmp_path, TIER1_RUNS)
    (tmp_path / "smoke" / "ml-1m").mkdir(parents=True)
    (tmp_path / "smoke" / "ml-1m" / "test.json").write_text("{}")
    (tmp_path / "profile").mkdir()
    (tmp_path / "profile" / "x.json").write_text("{}")
    incomplete = _write_run(tmp_path, DS, "simdcl_single", "", 99, np.full(TABLE_USERS, 0.1))
    incomplete.rename(incomplete.with_name("seed42.incomplete-20261205-120000"))
    n_runs = len(TIER1_RUNS) * len(SEEDS)

    # Act
    runs, per_user = collect(tmp_path)

    # Assert
    expected = {(DS, v, t, s) for (v, t) in TIER1_RUNS for s in SEEDS}
    assert set(runs[["dataset", "variant", "tag", "seed"]].itertuples(index=False, name=None)) == expected
    assert len(runs) == n_runs
    assert len(per_user) == n_runs * TABLE_USERS


SUMMARIZE = Path(__file__).resolve().parents[1] / "scripts" / "summarize.py"
EXIT_OK = 0


def test_summarize_writes_three_csvs(tmp_path):
    """
    Given synthetic results and the venv interpreter, started outside the repo
    When scripts/summarize.py --results <tmp> runs
    Then summary/metrics_mean_std.csv, wilcoxon.csv and thesis_vs_v2.csv exist — the script finds
    src/ itself (D5) and reads the repo's thesis CSV and experiments.json.
    """
    # Arrange
    results = tmp_path / "results"
    _write_runs(results, {**TIER1_RUNS, **TIER2A_RUNS})

    # Act
    result = subprocess.run([sys.executable, str(SUMMARIZE), "--results", str(results)], cwd=tmp_path,
                            capture_output=True, text=True)

    # Assert
    assert result.returncode == EXIT_OK, result.stderr
    assert all((results / "summary" / name).is_file() for name in SUMMARY_FILES)
    assert (results / "summary" / ANALYSIS_FILE).is_file()


def test_summary_tables_empty_results(tmp_path):
    """
    Given a results dir without any finished run
    When summary_tables
    Then three tables come back (no runs, no Wilcoxon rows, thesis rows only) instead of a pandas
    error — summarize.py may be run before phase C has results (not in the T8 Test Plan; found by
    a manual run).
    """
    # Arrange
    thesis_csv = tmp_path / "thesis.csv"
    THESIS_ROWS.to_csv(thesis_csv, index=False)
    (tmp_path / "results").mkdir()

    # Act
    tables = summary_tables(tmp_path / "results", EXP, thesis_csv)

    # Assert
    assert tables["metrics_mean_std.csv"].empty
    assert tables["wilcoxon.csv"].empty
    assert tables[ANALYSIS_FILE].empty
    assert set(tables["thesis_vs_v2.csv"]["origin"]) == {"thesis"}


SMOKE_LW_TAG = "smoke_lw2"


@pytest.mark.parametrize("include_tags", [(), ("smoke",)], ids=["default", "include_smoke"])
def test_smoke_prefixed_tags_excluded_by_default(tmp_path, include_tags):
    """
    Given a dualview_full__smoke_lw2 run (T11 loader_workers measurement) next to Tier 1 runs
    When collect
    Then it is absent by default and present with include_tags=("smoke",): every smoke_* tag
    belongs to the smoke family (D12, extended in phase B T11).
    """
    # Arrange
    _write_runs(tmp_path, {**TIER1_RUNS, ("dualview_full", SMOKE_LW_TAG): TIER1_RUNS[("dualview_full", "")]})

    # Act
    runs, per_user = collect(tmp_path, include_tags=include_tags)

    # Assert
    expected = bool(include_tags)
    assert (SMOKE_LW_TAG in set(runs["tag"])) == expected
    assert (SMOKE_LW_TAG in set(per_user["tag"])) == expected


SHARED_SEED = 42


def test_wilcoxon_uses_only_seeds_present_in_both_runs():
    """
    Given dualview_full with seeds 42–44 and trm_only with only seed 42 (an interrupted tier)
    When wilcoxon_table
    Then the comparison averages over the shared seed only — p equals the test on seed 42 alone —
    and n_seeds_base = 3, n_seeds_other = 1 show the mismatch (code review finding C2).
    """
    # Arrange
    per_user = _per_user(TIER1_RUNS)
    per_user = per_user[(per_user["variant"] != "trm_only") | (per_user["seed"] == SHARED_SEED)]
    seed42 = per_user[per_user["seed"] == SHARED_SEED].set_index("user_idx")
    expected = paired_wilcoxon(seed42.loc[seed42["variant"] == "dualview_full", "ndcg@10"],
                               seed42.loc[seed42["variant"] == "trm_only", "ndcg@10"])

    # Act
    table = wilcoxon_table(per_user, EXP)

    # Assert
    row = table.set_index("comparison").loc["dualview_full vs trm_only"]
    assert row["p"] == pytest.approx(expected["p"])
    assert (row["n_seeds_base"], row["n_seeds_other"]) == (len(SEEDS), 1)


DISJOINT_OTHER_USERS = range(100, 110)


def test_no_shared_users_gives_nan_p():
    """
    Given base and other with no user in common
    When paired_wilcoxon
    Then n_users = 0 and stat/p are NaN, not p = 1 — "no data" must not read as "no difference"
    (code review finding C4).
    """
    # Arrange
    base = pd.Series(np.full(len(BASE_USERS), 0.5), index=pd.Index(BASE_USERS, name="user_idx"))
    other = pd.Series(np.full(len(DISJOINT_OTHER_USERS), 0.5), index=pd.Index(DISJOINT_OTHER_USERS, name="user_idx"))

    # Act
    res = paired_wilcoxon(base, other)

    # Assert
    assert res["n_users"] == 0
    assert np.isnan(res["stat"]) and np.isnan(res["p"])


HOLM_WITH_NAN = [0.01, np.nan, 0.02]
HOLM_WITH_NAN_EXPECTED = [0.02, np.nan, 0.02]  # m = 2 finite p-values: 0.01·2, max(0.02, 0.02·1)


def test_holm_ignores_nan_pvalues():
    """
    Given p-values with a NaN (a comparison without shared users)
    When holm
    Then the NaN stays NaN and the family size m counts only the finite p-values (C4).
    """
    # Act
    adjusted = holm(HOLM_WITH_NAN)

    # Assert
    np.testing.assert_allclose(adjusted, HOLM_WITH_NAN_EXPECTED)


def test_collect_skips_run_without_per_user_csv(tmp_path):
    """
    Given Tier 1 runs plus a simdcl_single run with test.json but no per_user_test.csv (killed
    between the two writes by older code)
    When collect
    Then that run is skipped instead of crashing read_csv (code review finding C3).
    """
    # Arrange
    _write_runs(tmp_path, TIER1_RUNS)
    partial = _write_run(tmp_path, DS, "simdcl_single", "", SHARED_SEED, np.full(TABLE_USERS, 0.1))
    (partial / "per_user_test.csv").unlink()

    # Act
    runs, per_user = collect(tmp_path)

    # Assert
    assert "simdcl_single" not in set(runs["variant"])
    assert len(runs) == len(TIER1_RUNS) * len(SEEDS)


GOLDEN_SUMMARY_DIR = GOLDEN_DIR / "summary"
GOLDEN_SUMMARY_CSVS = ("metrics_mean_std.csv", "wilcoxon.csv")
GOLDEN_RUNS = {("dualview_full", ""): 0.0, ("trm_only", ""): 0.04, ("gnn_only", ""): -0.03,
               ("simdcl_single", ""): 0.01, ("dualview_full", "no_cl"): -0.01,
               ("dualview_full", "extra"): 0.02}
GOLDEN_HR_OFFSET = 0.1


def build_golden_results(results_root: Path) -> None:
    """Fixed synthetic runner output for the summarize golden (P1): Tier 1 (4 variants), one 2a run
    and one untiered run, 3 seeds each; hr@k differs per seed so the std columns are not all 0."""
    per_user = _per_user(GOLDEN_RUNS)
    for (variant, tag, seed), g in per_user.groupby(["variant", "tag", "seed"]):
        ndcg = g["ndcg@10"].to_numpy()
        _write_run(results_root, DS, variant, tag, seed, ndcg, hr10=float(ndcg.mean()) + GOLDEN_HR_OFFSET)


def test_summary_csvs_byte_identical_to_golden(tmp_path):
    """
    Given the fixed synthetic results of build_golden_results and the repo's experiments.json
    When summary_tables runs and its tables are written with to_csv(index=False)
    Then metrics_mean_std.csv and wilcoxon.csv equal tests/golden/summary/ byte for byte — p_holm
    included, since the Holm family size changes every adjusted p-value (phase C2 D5). The golden
    files were recorded from master code before stats.py changed; re-recording needs a written
    reason in CHANGELOG.md.
    """
    # Arrange
    results = tmp_path / "results"
    build_golden_results(results)

    # Act
    tables = summary_tables(results, load_experiments(), THESIS_CSV)

    # Assert
    actual = {GOLDEN_SUMMARY_DIR / name: tables[name].to_csv(index=False).encode()
              for name in GOLDEN_SUMMARY_CSVS}
    assert actual == golden_files(actual)
