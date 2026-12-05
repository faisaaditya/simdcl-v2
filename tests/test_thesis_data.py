"""Thesis numbers file (char.): data/thesis_results.csv keeps its schema and thesis_* model names."""

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
THESIS_CSV = REPO_ROOT / "data" / "thesis_results.csv"
THESIS_COLUMNS = ["table", "dataset", "model", "metric", "value", "source", "note"]
THESIS_ROWS = 63
THESIS_MODEL_PREFIX = "thesis_"


def test_thesis_results_schema():
    # Act
    df = pd.read_csv(THESIS_CSV)

    # Assert
    assert list(df.columns) == THESIS_COLUMNS
    assert len(df) == THESIS_ROWS


def test_thesis_models_prefixed():
    """
    Given data/thesis_results.csv
    When read with pandas
    Then every model starts with thesis_ and every value is a float in (0, 1) — thesis models
    must never be confused with v2 variants (PLAN D9).
    """
    # Act
    df = pd.read_csv(THESIS_CSV)

    # Assert
    assert df["model"].str.startswith(THESIS_MODEL_PREFIX).all()
    values = df["value"].astype(float)
    assert ((values > 0) & (values < 1)).all()
