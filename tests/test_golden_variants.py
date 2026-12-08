"""Golden metrics (char.) of the other Tier 1 variants: trm_only, gnn_only, simdcl_single (phase C2 D15).

tests/test_golden.py pins dualview_full to tag `phase-a`; this file pins the three other Tier 1
variants to the code of master before phase C2 touched src/ (PLAN P1), because SPEC-PHASE-C2 §2.1
asks for identical Tier 1 behavior and P4 rewires code paths all four variants use.

Golden files: tests/golden/variants/<variant>.json, recorded once with tests/golden/record.py on
CPU with one intra-op thread (torch 2.14.1). They may only be re-recorded with a written reason in
CHANGELOG.md, never to make this test pass after a code change.
"""

import json

import pandas as pd
import pytest
import torch

from golden_record import GOLDEN_DIR, golden_files
from simdcl.experiment import load_experiments
from simdcl.train import run_training

CPU = torch.device("cpu")
GOLDEN_THREADS = 1
GOLDEN_VARIANTS = ("trm_only", "gnn_only", "simdcl_single")
GOLDEN_VARIANTS_DIR = GOLDEN_DIR / "variants"
LOSS_RTOL = 1e-6  # same tolerance as tests/test_golden.py
RTOL_COLUMNS = ("train_loss", "train_rec_loss", "train_cl_trm", "train_cl_gnn", "grad_norm_mean")
UNPINNED_COLUMNS = ("epoch_time",)


@pytest.fixture
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(GOLDEN_THREADS)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _observed(out_dir) -> dict:
    metrics = pd.read_csv(out_dir / "metrics.csv").drop(columns=list(UNPINNED_COLUMNS))
    test = json.loads((out_dir / "test.json").read_text())
    return {"metrics": metrics.to_dict(orient="list"), "test": {"hr": test["hr"], "ndcg": test["ndcg"]}}


@pytest.mark.parametrize("variant", GOLDEN_VARIANTS)
def test_golden_metrics_variant(variant, inter_file, tiny_cfg, tmp_path, single_thread):
    """
    Given tiny_cfg (2 epochs) with the variant's preset from configs/experiments.json and inter_file
    When run_training runs on CPU with one intra-op thread
    Then every metrics.csv column except epoch_time and the test.json hr/ndcg equal the golden file
    (loss columns and grad_norm_mean within rtol 1e-6, everything else exactly).
    """
    # Arrange
    preset = load_experiments()["variants"][variant]
    cfg = tiny_cfg.with_overrides(**preset, variant=variant)
    out_dir = tmp_path / "run"

    # Act
    run_training(cfg, inter_file, out_dir, CPU)

    # Assert
    observed = _observed(out_dir)
    path = GOLDEN_VARIANTS_DIR / f"{variant}.json"
    golden = json.loads(golden_files({path: (json.dumps(observed, indent=2) + "\n").encode()})[path])
    for column, expected in golden["metrics"].items():
        actual = observed["metrics"][column]
        if column in RTOL_COLUMNS:
            assert actual == pytest.approx(expected, rel=LOSS_RTOL, abs=0), column
        else:
            assert actual == expected, column
    assert observed["test"] == golden["test"]
