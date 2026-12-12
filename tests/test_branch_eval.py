"""Phase C2 branch_eval: per-branch representations and statistics (PLAN D13, D14)."""

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

import simdcl.models
from simdcl.branch_eval import (
    BRANCH_EVAL_COLUMNS,
    MODES,
    branch_repr,
    check_concat_order,
    combine_weight_norms,
    evaluate_run,
    find_runs,
    representation_stats,
)
from simdcl.config import Config
from simdcl.data import leave_last_2_split, load_interactions
from simdcl.evaluate import evaluate_fullsort
from simdcl.models import SimDCLDualView
from simdcl.train import run_training

N_ITEMS = 41  # tiny_model: 40 items + PAD
D_MODEL = 16  # tiny_cfg.d_model
CPU = torch.device("cpu")
TRM_BLOCK_VALUE = 1.0
GNN_BLOCK_VALUE = 2.0
LEFT_PADDED_BATCH = [[0, 0, 3, 4, 5], [5, 6, 5, 7, 8], [0, 0, 0, 0, 9]]


def test_fused_mode_bit_identical_to_forward(tiny_model):
    """
    Given tiny_model in eval mode on CPU
    When branch_repr runs in fused mode
    Then it is bitwise equal to forward()[0] — fused reproduces the trained model's own scores.
    """
    # Arrange
    tiny_model.eval()
    seq = torch.tensor(LEFT_PADDED_BATCH)

    # Act
    with torch.no_grad():
        fused = branch_repr(tiny_model, seq, "fused")
        reference = tiny_model.forward(seq)[0]

    # Assert
    assert torch.equal(fused, reference)


ATOL = 1e-5


def test_zero_modes_match_manual(tiny_model):
    """
    Given tiny_model's branch outputs z_trm, z_gnn
    When branch_repr runs in zero_gnn / zero_trm mode
    Then the result is relu(combine(cat[z_trm, 0])) / relu(combine(cat[0, z_gnn])) — the other
    branch's slot of the trained combine layer gets zeros, the bias stays.
    """
    # Arrange
    tiny_model.eval()
    seq = torch.tensor(LEFT_PADDED_BATCH)

    # Act
    with torch.no_grad():
        _, z_trm, z_gnn = tiny_model.forward(seq)
        zero_gnn = branch_repr(tiny_model, seq, "zero_gnn")
        zero_trm = branch_repr(tiny_model, seq, "zero_trm")
        combine = tiny_model.combine
        expected_zero_gnn = torch.relu(combine(torch.cat([z_trm, torch.zeros_like(z_gnn)], dim=1)))
        expected_zero_trm = torch.relu(combine(torch.cat([torch.zeros_like(z_trm), z_gnn], dim=1)))

    # Assert
    assert torch.allclose(zero_gnn, expected_zero_gnn, atol=ATOL)
    assert torch.allclose(zero_trm, expected_zero_trm, atol=ATOL)


def test_direct_modes_return_branch_outputs(tiny_model):
    """
    Given tiny_model's branch outputs z_trm, z_gnn
    When branch_repr runs in trm_direct / gnn_direct mode
    Then it returns that branch's output unchanged — scored against the item embeddings as-is,
    bypassing the combine layer.
    """
    # Arrange
    tiny_model.eval()
    seq = torch.tensor(LEFT_PADDED_BATCH)

    # Act
    with torch.no_grad():
        _, z_trm, z_gnn = tiny_model.forward(seq)
        trm_direct = branch_repr(tiny_model, seq, "trm_direct")
        gnn_direct = branch_repr(tiny_model, seq, "gnn_direct")

    # Assert
    assert torch.equal(trm_direct, z_trm)
    assert torch.equal(gnn_direct, z_gnn)


SINGLE_BRANCH_OVERRIDES = {
    "trm_only": {"variant": "trm_only", "cl_weight": 0, "lambda_gnn": 0},
    "gnn_only": {"variant": "gnn_only", "cl_weight": 0, "lambda_trm": 0},
    "simdcl_single": {"variant": "simdcl_single", "lambda_trm": 1.0, "lambda_gnn": 0},
}


@pytest.mark.parametrize("variant", list(SINGLE_BRANCH_OVERRIDES))
def test_branch_repr_rejects_single_branch_variants(tiny_cfg, variant):
    """
    Given a model with only one branch
    When branch_repr is called
    Then ValueError naming the variant — branch diagnosis needs both branches and a combine layer.
    """
    # Arrange
    torch.manual_seed(0)
    model = SimDCLDualView(n_items=N_ITEMS, cfg=tiny_cfg.with_overrides(**SINGLE_BRANCH_OVERRIDES[variant])).eval()

    # Act / Assert
    with pytest.raises(ValueError, match=variant):
        branch_repr(model, torch.tensor(LEFT_PADDED_BATCH), "fused")


def test_branch_repr_rejects_unknown_mode(tiny_model):
    """
    Given tiny_model
    When branch_repr gets a mode outside MODES
    Then ValueError naming the mode — a typo must not silently fall back to fused.
    """
    # Act / Assert
    with pytest.raises(ValueError, match="no_such_mode"):
        branch_repr(tiny_model, torch.tensor(LEFT_PADDED_BATCH), "no_such_mode")


def _set_block_weights(model, trm_value=TRM_BLOCK_VALUE, gnn_value=GNN_BLOCK_VALUE):
    """combine.weight = [trm_value · 1 | gnn_value · 1], bias 0: distinct blocks with known norms."""
    with torch.no_grad():
        model.combine.weight[:, :D_MODEL] = trm_value
        model.combine.weight[:, D_MODEL:] = gnn_value
        model.combine.bias.zero_()


RANDOM_BLOCKS_SEED = 1
NONZERO_BIAS = 0.5


def _set_random_blocks(model):
    """combine.weight = random non-symmetric blocks (local generator), bias 0.5: contrib_* must use
    the right block, transpose it and ignore the bias, which identity / zero-bias blocks cannot show."""
    gen = torch.Generator().manual_seed(RANDOM_BLOCKS_SEED)
    with torch.no_grad():
        model.combine.weight.copy_(torch.randn(model.combine.weight.shape, generator=gen))
        model.combine.bias.fill_(NONZERO_BIAS)


def test_combine_weight_norms_manual(tiny_model):
    """
    Given combine weights set to 1 in the TRM block and 2 in the GNN block (d x d each)
    When combine_weight_norms
    Then the Frobenius norms are d and 2d — W[:, :d] is the TRM block, W[:, d:] the GNN block.
    """
    # Arrange
    _set_block_weights(tiny_model)

    # Act
    norms = combine_weight_norms(tiny_model)

    # Assert
    assert norms == pytest.approx({"w_combine_trm": TRM_BLOCK_VALUE * D_MODEL,
                                   "w_combine_gnn": GNN_BLOCK_VALUE * D_MODEL})


STATS_HISTORIES = {  # user -> full history; the last item is the test target
    0: [3, 4, 5],
    1: [1, 2, 3, 4, 5, 6, 7, 8],
    2: [9, 10],
    3: [11],  # one interaction: no input, not counted
}
STATS_INPUTS = [  # hist[-(L+1):-1], left-padded to seq_len = 5, for users 0-2
    [0, 0, 0, 3, 4],
    [3, 4, 5, 6, 7],
    [0, 0, 0, 0, 9],
]
STATS_KEYS = {"norm_trm", "norm_gnn", "cos_trm_gnn", "contrib_trm", "contrib_gnn"}


def _stats_frames(histories):
    history = pd.DataFrame([(u, i) for u, items in histories.items() for i in items], columns=["user_idx", "item_idx"])
    split = pd.DataFrame([(u, items[-1]) for u, items in histories.items()], columns=["user_idx", "item_idx"])
    return split, history


def test_representation_stats_manual(tiny_model, tiny_cfg):
    """
    Given random non-symmetric combine blocks with a non-zero bias, four test users (one with a single
    interaction) and eval_batch_users = 1 (four batches, one of them without an input)
    When representation_stats
    Then norm_*, cos_trm_gnn and contrib_* (block output norms without bias) are the means over the
    three users that have an input, computed by hand from forward's branch outputs (code review T4).
    """
    # Arrange
    _set_random_blocks(tiny_model)
    cfg = tiny_cfg.with_overrides(eval_batch_users=1)
    tiny_model.eval()
    split, history = _stats_frames(STATS_HISTORIES)
    with torch.no_grad():
        _, z_trm, z_gnn = tiny_model.forward(torch.tensor(STATS_INPUTS))
        W = tiny_model.combine.weight
        expected = {
            "norm_trm": z_trm.norm(dim=1).mean().item(),
            "norm_gnn": z_gnn.norm(dim=1).mean().item(),
            "cos_trm_gnn": torch.cosine_similarity(z_trm, z_gnn, dim=1).mean().item(),
            "contrib_trm": (z_trm @ W[:, :D_MODEL].T).norm(dim=1).mean().item(),
            "contrib_gnn": (z_gnn @ W[:, D_MODEL:].T).norm(dim=1).mean().item(),
        }

    # Act
    stats = representation_stats(tiny_model, split, history, cfg, CPU)

    # Assert
    assert set(stats) == STATS_KEYS
    assert all(math.isfinite(v) for v in stats.values())
    assert stats == pytest.approx(expected, abs=ATOL)


def test_concat_order_check_passes_on_real_model(tiny_model):
    """
    Given tiny_model with its initialized (xavier) combine layer
    When check_concat_order probes fuse
    Then it does not raise — the discriminative check holds on a real, non-degenerate layer.
    """
    # Act / Assert
    check_concat_order(tiny_model)


STAT_FUNCTIONS = {
    "combine_weight_norms": lambda model, cfg: combine_weight_norms(model),
    "representation_stats": lambda model, cfg: representation_stats(model, *_stats_frames(STATS_HISTORIES), cfg, CPU),
}


@pytest.mark.parametrize("stat_function", list(STAT_FUNCTIONS))
def test_concat_order_assertion_fires(tiny_model, tiny_cfg, monkeypatch, stat_function):
    """
    Given fuse patched to concatenate [z_gnn, z_trm]
    When a statistic that splits the combine weight into W[:, :d] / W[:, d:] is computed
    Then AssertionError "combine concat order changed" — otherwise the TRM and GNN columns would be
    silently swapped.
    """
    # Arrange
    def swapped_fuse(z_trm, z_gnn):
        return torch.relu(tiny_model.combine(torch.cat([z_gnn, z_trm], dim=1)))

    monkeypatch.setattr(tiny_model, "fuse", swapped_fuse)

    # Act / Assert
    with pytest.raises(AssertionError, match="combine concat order changed"):
        STAT_FUNCTIONS[stat_function](tiny_model, tiny_cfg)


TINY_DATASET = "tiny"
LEGACY_OVERRIDES = {"graph_impl": "legacy", "last_index_impl": "legacy"}
REPRODUCE_TOL = 1e-6


def _train_run(cfg, inter_file, results_root, run_name="dualview_full", dataset=TINY_DATASET):
    """A finished tiny CPU run at <results_root>/<dataset>/<run_name>/seed<cfg.seed>."""
    out = results_root / dataset / run_name / f"seed{cfg.seed}"
    run_training(cfg, inter_file, out, CPU)
    return out


def _row(rows, mode):
    return next(r for r in rows if r["mode"] == mode)


@pytest.mark.parametrize("overrides", [{}, LEGACY_OVERRIDES], ids=["default", "legacy"])
def test_evaluate_run_fused_reproduces_test_json(tiny_cfg, inter_file, tmp_path, overrides):
    """
    Given a finished tiny CPU run (default or legacy graph + last index)
    When evaluate_run reloads its config.json and best.pt
    Then the fused row's hr@k / ndcg@k equal the run's test.json within 1e-6 — branch_eval
    scores with the exact protocol and model that produced the reported numbers (PLAN D10).
    """
    # Arrange
    run_dir = _train_run(tiny_cfg.with_overrides(**overrides), inter_file, tmp_path / "results")
    test = json.loads((run_dir / "test.json").read_text())

    # Act
    fused = _row(evaluate_run(run_dir, inter_file, CPU), "fused")

    # Assert
    for k in tiny_cfg.topks:
        assert fused[f"hr@{k}"] == pytest.approx(test["hr"][str(k)], abs=REPRODUCE_TOL)
        assert fused[f"ndcg@{k}"] == pytest.approx(test["ndcg"][str(k)], abs=REPRODUCE_TOL)


def test_evaluate_run_legacy_uses_legacy_graph(tiny_cfg, inter_file, tmp_path, monkeypatch):
    """
    Given a finished legacy run (graph_impl "legacy") whose config.json has no graph_backend, as
    written before phase E
    When evaluate_run scores it
    Then the legacy graph builder is used and the fixed-path batch_graph is never called — the
    reported c2 numbers keep their notebook graph whatever the default backend (phase E PLAN D7
    guard b; green before and after the default flip).
    """
    # Arrange
    run_dir = _train_run(tiny_cfg.with_overrides(**LEGACY_OVERRIDES), inter_file, tmp_path / "results")
    config_path = run_dir / "config.json"
    old_config = {k: v for k, v in json.loads(config_path.read_text()).items() if k != "graph_backend"}
    config_path.write_text(json.dumps(old_config, indent=2, sort_keys=True) + "\n")
    calls = {"legacy": 0, "batch_graph": 0}

    def spy(name, original):
        def counting(*args, **kwargs):
            calls[name] += 1
            return original(*args, **kwargs)
        return counting

    monkeypatch.setattr(simdcl.models, "legacy_build_session_graph",
                        spy("legacy", simdcl.models.legacy_build_session_graph))
    monkeypatch.setattr(simdcl.models, "batch_graph", spy("batch_graph", simdcl.models.batch_graph))

    # Act
    evaluate_run(run_dir, inter_file, CPU)

    # Assert
    assert calls["legacy"] > 0
    assert calls["batch_graph"] == 0


STAT_COLUMNS = ["norm_trm", "norm_gnn", "cos_trm_gnn", "w_combine_trm", "w_combine_gnn",
                "contrib_trm", "contrib_gnn"]


def test_evaluate_run_rows_complete(tiny_cfg, inter_file, tmp_path):
    """
    Given a finished tiny dualview_full run
    When evaluate_run
    Then one row per mode with exactly BRANCH_EVAL_COLUMNS, keyed by the run dir, and finite
    statistics — the CSV has no gaps to misread.
    """
    # Arrange
    run_dir = _train_run(tiny_cfg, inter_file, tmp_path / "results")

    # Act
    table = pd.DataFrame(evaluate_run(run_dir, inter_file, CPU))

    # Assert
    assert list(table.columns) == BRANCH_EVAL_COLUMNS
    assert list(table["mode"]) == list(MODES)
    assert set(table["dataset"]) == {TINY_DATASET}
    assert set(table["variant"]) == {"dualview_full"}
    assert set(table["tag"]) == {""}
    assert set(table["seed"]) == {tiny_cfg.seed}
    assert table[STAT_COLUMNS].map(math.isfinite).all().all()


def test_evaluate_run_rejects_trm_only_run(tiny_cfg, inter_file, tmp_path):
    """
    Given a finished trm_only run (no GNN branch, no combine layer)
    When evaluate_run
    Then ValueError naming the variant — there is no branch to zero or isolate.
    """
    # Arrange
    cfg = tiny_cfg.with_overrides(**SINGLE_BRANCH_OVERRIDES["trm_only"])
    run_dir = _train_run(cfg, inter_file, tmp_path / "results", run_name="trm_only")

    # Act / Assert
    with pytest.raises(ValueError, match="trm_only"):
        evaluate_run(run_dir, inter_file, CPU)


TAMPER_OFFSET = 0.5


def test_evaluate_run_warns_when_fused_deviates_from_test_json(tiny_cfg, inter_file, tmp_path):
    """
    Given a finished run whose test.json hr@10 was shifted by 0.5
    When evaluate_run
    Then a UserWarning names the deviation and the rows are still returned — on GPU, eval is not
    bit-reproducible, so a mismatch is reported, not fatal (PLAN D10).
    """
    # Arrange
    run_dir = _train_run(tiny_cfg, inter_file, tmp_path / "results")
    test_path = run_dir / "test.json"
    test = json.loads(test_path.read_text())
    test["hr"]["10"] += TAMPER_OFFSET
    test_path.write_text(json.dumps(test))

    # Act
    with pytest.warns(UserWarning, match="fused deviates from test.json"):
        rows = evaluate_run(run_dir, inter_file, CPU)

    # Assert
    assert len(rows) == len(MODES)


COMPLETE_FILES = ("test.json", "best.pt", "config.json")
WANTED_RUNS = ["dualview_full", "dualview_full__no_cl"]


def _touch_run(root, rel, files=COMPLETE_FILES):
    run = root / rel
    run.mkdir(parents=True)
    for name in files:
        (run / name).write_text("")
    return run


def test_find_runs_filters(tmp_path):
    """
    Given a results tree with complete seeds, a seed without best.pt, a run name outside the list,
    an interrupted seed42.incomplete-* dir and a dataset outside the filter
    When find_runs for two run names and one dataset
    Then only the complete seeds of those runs in that dataset are returned, sorted.
    """
    # Arrange
    expected = [
        _touch_run(tmp_path, "steam/dualview_full/seed42"),
        _touch_run(tmp_path, "steam/dualview_full/seed43"),
        _touch_run(tmp_path, "steam/dualview_full__no_cl/seed42"),
    ]
    _touch_run(tmp_path, "steam/dualview_full/seed44", files=("test.json", "config.json"))  # no best.pt
    _touch_run(tmp_path, "steam/trm_only/seed42")  # not requested
    _touch_run(tmp_path, "steam/dualview_full/seed45.incomplete-20261209-120000")
    _touch_run(tmp_path, "ml-1m/dualview_full/seed42")  # dataset filtered out

    # Act
    found = find_runs(tmp_path, WANTED_RUNS, datasets=["steam"])

    # Assert
    assert found == expected


BRANCH_EVAL_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "branch_eval.py"
EXIT_OK = 0


def test_branch_eval_help_subprocess(tmp_path):
    """
    Given the venv interpreter and a CWD outside the repo
    When scripts/branch_eval.py --help runs
    Then it exits 0 and lists --data — the script puts src/ on sys.path itself.
    """
    # Act
    result = subprocess.run([sys.executable, str(BRANCH_EVAL_SCRIPT), "--help"], cwd=tmp_path,
                            capture_output=True, text=True)

    # Assert
    assert result.returncode == EXIT_OK, result.stderr
    assert "--data" in result.stdout


@pytest.fixture
def branch_eval_cli():
    """scripts/branch_eval.py loaded as a module, so main(argv) runs in-process."""
    spec = importlib.util.spec_from_file_location("branch_eval_cli", BRANCH_EVAL_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_branch_eval_cli_writes_csv(tiny_cfg, inter_file, tmp_path, branch_eval_cli):
    """
    Given one finished tiny dualview_full run under <tmp>/results
    When main(["--results", <tmp>/results, "--data", inter_file, "--device", "cpu"])
    Then summary/branch_eval.csv has one row per mode and exactly BRANCH_EVAL_COLUMNS.
    """
    # Arrange
    results = tmp_path / "results"
    _train_run(tiny_cfg, inter_file, results)

    # Act
    branch_eval_cli.main(["--results", str(results), "--data", str(inter_file), "--device", "cpu"])

    # Assert
    table = pd.read_csv(results / "summary" / "branch_eval.csv", keep_default_na=False)
    assert list(table.columns) == BRANCH_EVAL_COLUMNS
    assert list(table["mode"]) == list(MODES)


def test_branch_eval_data_rejected_for_multiple_datasets(tmp_path, inter_file, branch_eval_cli):
    """
    Given finished dualview_full runs in two datasets
    When main gets --data (one file for every run)
    Then SystemExit naming both datasets and no summary file — one data file cannot serve two
    datasets, and scoring with the wrong items would silently produce garbage.
    """
    # Arrange
    results = tmp_path / "results"
    _touch_run(results, "steam/dualview_full/seed42")
    _touch_run(results, "ml-1m/dualview_full/seed42")

    # Act
    with pytest.raises(SystemExit) as exc_info:
        branch_eval_cli.main(["--results", str(results), "--data", str(inter_file), "--device", "cpu"])

    # Assert
    assert "ml-1m" in str(exc_info.value) and "steam" in str(exc_info.value)
    assert not (results / "summary").exists()


OLD_CSV_CONTENT = "dataset,mode\nsteam,fused\n"
UNKNOWN_RUN = "no_such_run"


def test_branch_eval_no_runs_found_exits_nonzero_keeps_csv(tmp_path, branch_eval_cli):
    """
    Given a results tree with an existing summary/branch_eval.csv and no run matching the filters
    When main runs with --runs / --datasets that match nothing
    Then SystemExit with a non-zero code naming the --runs and --datasets used, and the old CSV is
    byte-identical — a typo in a filter must not wipe earlier results with an empty table.
    """
    # Arrange
    results = tmp_path / "results"
    _touch_run(results, "steam/dualview_full/seed42")
    old_csv = results / "summary" / "branch_eval.csv"
    old_csv.parent.mkdir(parents=True)
    old_csv.write_text(OLD_CSV_CONTENT)

    # Act
    with pytest.raises(SystemExit) as exc_info:
        branch_eval_cli.main(["--results", str(results), "--runs", UNKNOWN_RUN,
                              "--datasets", "steam", "--device", "cpu"])

    # Assert
    assert exc_info.value.code not in (0, None)
    assert UNKNOWN_RUN in str(exc_info.value.code) and "steam" in str(exc_info.value.code)
    assert old_csv.read_text() == OLD_CSV_CONTENT


def _reload_independently(run_dir, inter_file):
    """(model, test_df, full history) rebuilt without evaluate_run's own loading code."""
    cfg = Config.from_json(run_dir / "config.json")
    df = load_interactions(inter_file)
    train_df, val_df, test_df = leave_last_2_split(df)
    model = SimDCLDualView(n_items=int(df["item_idx"].max() + 1), cfg=cfg)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=CPU, weights_only=True))
    return model, cfg, test_df, pd.concat([train_df, val_df, test_df]).reset_index(drop=True)


def test_evaluate_run_mode_rows_match_branch_repr(tiny_cfg, inter_file, tmp_path):
    """
    Given a finished tiny dualview_full run
    When evaluate_run scores every mode
    Then each row's hr@k / ndcg@k equal an independent evaluate_fullsort with that mode's
    branch_repr, and the five modes give five different ndcg@10 — a dropped or mis-bound repr_fn
    would silently turn every row into fused (code review T1).
    """
    # Arrange
    run_dir = _train_run(tiny_cfg, inter_file, tmp_path / "results")
    model, cfg, test_df, history = _reload_independently(run_dir, inter_file)

    # Act
    rows = {r["mode"]: r for r in evaluate_run(run_dir, inter_file, CPU)}

    # Assert
    for mode in MODES:
        expected = evaluate_fullsort(model, test_df, history, cfg, CPU,
                                     repr_fn=lambda m, seq, mode=mode: branch_repr(m, seq, mode))
        for k in cfg.topks:
            assert rows[mode][f"hr@{k}"] == pytest.approx(expected.hr[k], abs=REPRODUCE_TOL)
            assert rows[mode][f"ndcg@{k}"] == pytest.approx(expected.ndcg[k], abs=REPRODUCE_TOL)
    # the tiny CPU run gives five distinct ndcg@10 (deterministic); a fixture change could create a tie
    assert len({rows[mode]["ndcg@10"] for mode in MODES}) == len(MODES)


TF32_SIZED_NOISE = 1e-4  # relative error of TF32 matmuls on GPU
PARTIAL_SWAP_WEIGHT = 0.1


def test_concat_order_tolerates_small_noise(tiny_model, monkeypatch):
    """
    Given fuse with a TF32-sized relative error (x (1 + 1e-4))
    When check_concat_order probes it
    Then it passes — the check is relative so real GPU runs are not rejected (PLAN D14).
    """
    # Arrange
    real_fuse = tiny_model.fuse
    monkeypatch.setattr(tiny_model, "fuse", lambda z_trm, z_gnn: real_fuse(z_trm, z_gnn) * (1 + TF32_SIZED_NOISE))

    # Act / Assert
    check_concat_order(tiny_model)


def test_concat_order_fires_on_partial_mix(tiny_model, monkeypatch):
    """
    Given fuse returning 0.9 x the correct order + 0.1 x the swapped order
    When check_concat_order probes it
    Then AssertionError — the 0.01 threshold catches a partial swap, not only an exact one
    (code review T3).
    """
    # Arrange
    real_fuse = tiny_model.fuse

    def mixed_fuse(z_trm, z_gnn):
        return (1 - PARTIAL_SWAP_WEIGHT) * real_fuse(z_trm, z_gnn) + PARTIAL_SWAP_WEIGHT * real_fuse(z_gnn, z_trm)

    monkeypatch.setattr(tiny_model, "fuse", mixed_fuse)

    # Act / Assert
    with pytest.raises(AssertionError, match="combine concat order changed"):
        check_concat_order(tiny_model)


TAGGED_RUN = "dualview_full__no_cl"


def test_evaluate_run_keys_tagged_run(tiny_cfg, inter_file, tmp_path):
    """
    Given a finished run in a tagged dir dualview_full__no_cl (as at stop point A)
    When evaluate_run
    Then every row has variant dualview_full and tag no_cl — the run name is split at "__", so the
    CSV rows join the summarize tables (code review T7).
    """
    # Arrange
    run_dir = _train_run(tiny_cfg, inter_file, tmp_path / "results", run_name=TAGGED_RUN)

    # Act
    table = pd.DataFrame(evaluate_run(run_dir, inter_file, CPU))

    # Assert
    assert set(table["variant"]) == {"dualview_full"}
    assert set(table["tag"]) == {"no_cl"}


def test_branch_eval_cli_resolves_dataset_path_without_data(tiny_cfg, inter_file, tmp_path, branch_eval_cli,
                                                             monkeypatch):
    """
    Given runs dualview_full and dualview_full__no_cl and no --data
    When main runs with the default --runs (the stop point A command)
    Then each run's data file comes from experiments.json via dataset_path and the CSV has one row per
    mode per run, keyed by tag (code review T6).
    """
    # Arrange
    results = tmp_path / "results"
    _train_run(tiny_cfg, inter_file, results)
    _train_run(tiny_cfg, inter_file, results, run_name=TAGGED_RUN)
    monkeypatch.setattr(branch_eval_cli, "load_experiments", lambda: {"datasets": {TINY_DATASET: str(inter_file)}})

    # Act
    branch_eval_cli.main(["--results", str(results), "--device", "cpu"])

    # Assert
    table = pd.read_csv(results / "summary" / "branch_eval.csv", keep_default_na=False)
    assert len(table) == 2 * len(MODES)
    assert sorted(set(table["tag"])) == ["", "no_cl"]


OTHER_TOPKS = (5, 10)


def test_evaluate_run_rejects_topks_outside_csv_schema(tiny_cfg, inter_file, tmp_path):
    """
    Given a finished run whose config.json has topks (5, 10)
    When evaluate_run
    Then ValueError naming the run and its topks before any scoring — branch_eval.csv has fixed
    hr/ndcg@5/10/20 columns (code review CQ2).
    """
    # Arrange
    run_dir = _train_run(tiny_cfg.with_overrides(topks=OTHER_TOPKS), inter_file, tmp_path / "results")

    # Act / Assert
    with pytest.raises(ValueError, match=r"topks") as exc_info:
        evaluate_run(run_dir, inter_file, CPU)
    assert str(run_dir) in str(exc_info.value)


BAD_DATASET = "zz"
UNKNOWN_CONFIG_KEY = "no_such_field"


@pytest.mark.parametrize("problem", ["single_branch", "missing_config", "unreadable_config", "unknown_dataset",
                                     "missing_data_file"])
def test_branch_eval_preflight_rejects_bad_run_before_gpu_loop(tiny_cfg, inter_file, tmp_path, branch_eval_cli,
                                                               monkeypatch, problem):
    """
    Given one good finished run and one bad run that sorts after it
    When main runs without --data
    Then SystemExit naming the bad run dir before any run is scored, and no CSV — a mistake in one
    run must not cost the whole GPU batch (code review EH1).
    """
    # Arrange
    results = tmp_path / "results"
    _train_run(tiny_cfg, inter_file, results)
    bad = _touch_run(results, f"{BAD_DATASET}/dualview_full/seed42", files=("test.json", "best.pt"))
    datasets = {TINY_DATASET: str(inter_file), BAD_DATASET: str(inter_file)}
    if problem not in ("missing_config", "unreadable_config"):
        bad_cfg = tiny_cfg.with_overrides(**SINGLE_BRANCH_OVERRIDES["trm_only"]) if problem == "single_branch" else tiny_cfg
        bad_cfg.to_json(bad / "config.json")
    if problem == "unreadable_config":
        (bad / "config.json").write_text(json.dumps({UNKNOWN_CONFIG_KEY: 1}))
    if problem == "unknown_dataset":
        del datasets[BAD_DATASET]
    if problem == "missing_data_file":
        datasets[BAD_DATASET] = str(tmp_path / "absent.inter")
    monkeypatch.setattr(branch_eval_cli, "load_experiments", lambda: {"datasets": datasets})

    # Act
    with pytest.raises(SystemExit) as exc_info:
        branch_eval_cli.main(["--results", str(results), "--device", "cpu"])

    # Assert
    assert str(bad) in str(exc_info.value.code)
    assert not (results / "summary" / "branch_eval.csv").exists()


SMALL_DATA_USERS = 6


def test_branch_eval_names_run_when_scoring_fails(tiny_cfg, inter_file, tmp_path, branch_eval_cli):
    """
    Given a finished run and --data pointing at a file with fewer items (checkpoint shapes mismatch)
    When main runs
    Then RuntimeError naming the run dir and the data file, with the original error kept as __cause__
    and no CSV — errors are wrapped with context, never swallowed (code review EH1).
    """
    # Arrange
    results = tmp_path / "results"
    run_dir = _train_run(tiny_cfg, inter_file, results)
    lines = inter_file.read_text().splitlines()
    small = tmp_path / "small.inter"
    small.write_text("\n".join([lines[0]] + [l for l in lines[1:] if int(l.split("\t")[0][1:]) < SMALL_DATA_USERS]) + "\n")

    # Act
    with pytest.raises(RuntimeError) as exc_info:
        branch_eval_cli.main(["--results", str(results), "--data", str(small), "--device", "cpu"])

    # Assert
    assert str(run_dir) in str(exc_info.value) and str(small) in str(exc_info.value)
    assert exc_info.value.__cause__ is not None
    assert not (results / "summary" / "branch_eval.csv").exists()
