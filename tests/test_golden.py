"""Golden metrics (char.): pins default dualview_full training on CPU to tag `phase-a`.

The constants were recorded once from the unmodified `phase-a` code (torch 2.14.1, CPU) with
`torch.set_num_threads(1)`. The thread count is fixed because CPU intra-op reductions can differ
with the number of threads, so exact equality is only meaningful with a fixed count.

The constants may only be re-recorded with a written reason in CHANGELOG.md (e.g. a torch version
change), never to make this test pass after a code change.
"""

import json

import pandas as pd
import pytest
import torch

from simdcl.train import run_training

CPU = torch.device("cpu")
GOLDEN_THREADS = 1
LOSS_RTOL = 1e-6
LOSS_COLUMNS = ("train_loss", "train_rec_loss", "train_cl_trm", "train_cl_gnn")

GOLDEN_METRICS = {
    "epoch": [1, 2],
    "train_loss": [3.765109920501709, 3.853282392024994],
    "train_rec_loss": [3.66536021232605, 3.6589652419090273],
    "train_cl_trm": [1.699910032749176, 1.6303375214338303],
    "train_cl_gnn": [2.2900784730911257, 2.2560052633285523],
    "val_hr5": [0.2, 0.2],
    "val_hr10": [0.26666666666666666, 0.23333333333333334],
    "val_hr20": [0.5333333333333333, 0.5333333333333333],
    "val_ndcg5": [0.13975120217387696, 0.13829041047924856],
    "val_ndcg10": [0.16214027097033532, 0.14940152159035966],
    "val_ndcg20": [0.22887841957401647, 0.224879807322372],
    "lambda_cl": [0.05, 0.1],
    "lr": [0.0002, 0.0002],
    "max_mem_alloc": [0, 0],
}
GOLDEN_TEST = {
    "hr": {"5": 0.06666666666666667, "10": 0.1, "20": 0.3},
    "ndcg": {"5": 0.05, "10": 0.05963549421059626, "20": 0.11128478454361738},
}


@pytest.fixture
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(GOLDEN_THREADS)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_golden_metrics_dualview_full(inter_file, tiny_cfg, tmp_path, single_thread):
    """
    Given tiny_cfg (2 epochs) and inter_file
    When run_training runs on CPU with one intra-op thread
    Then every phase A metrics.csv column except epoch_time and the test.json hr/ndcg equal the
    phase-a constants (losses within rtol 1e-6, everything else exactly); columns and keys added
    after phase A are ignored.
    """
    # Arrange
    out_dir = tmp_path / "run"

    # Act
    run_training(tiny_cfg, inter_file, out_dir, CPU)

    # Assert
    metrics = pd.read_csv(out_dir / "metrics.csv")
    for column, expected in GOLDEN_METRICS.items():
        actual = metrics[column].tolist()
        if column in LOSS_COLUMNS:
            assert actual == pytest.approx(expected, rel=LOSS_RTOL, abs=0), column
        else:
            assert actual == expected, column
    test = json.loads((out_dir / "test.json").read_text())
    assert {"hr": test["hr"], "ndcg": test["ndcg"]} == GOLDEN_TEST
