"""Config: frozen dataclass + JSON (S6, PLAN D2/D6)."""

import json
from pathlib import Path

import pytest
import torch

from simdcl.config import Config
from simdcl.train import run_training

BASE_JSON = Path(__file__).resolve().parents[1] / "configs" / "base.json"

SINGLE_DA_METHOD = ("nd",)
SINGLE_TOPK = (10,)

UNKNOWN_FIELD = "not_a_field"
OVERRIDDEN_TAU = 0.3

# Tabel 4.2 of the thesis (PLAN D6) — spot-check values
THESIS_SEQ_LEN = 20
THESIS_BATCH_SIZE = 256
THESIS_LR = 2e-4
THESIS_PHI_QUANTILE = 0.7


def test_roundtrip(tmp_path):
    # Arrange
    original = Config(da_methods=SINGLE_DA_METHOD, topks=SINGLE_TOPK)
    path = tmp_path / "config.json"

    # Act
    original.to_json(path)
    loaded = Config.from_json(path)

    # Assert
    assert loaded == original
    assert isinstance(loaded.da_methods, tuple)
    assert isinstance(loaded.topks, tuple)


def test_base_json_matches_defaults():
    # Act
    loaded = Config.from_json(BASE_JSON)

    # Assert
    assert loaded == Config()
    assert loaded.seq_len == THESIS_SEQ_LEN
    assert loaded.batch_size == THESIS_BATCH_SIZE
    assert loaded.lr == THESIS_LR
    assert loaded.phi_quantile == THESIS_PHI_QUANTILE
    assert loaded.allow_tf32 is True


def test_with_overrides_rejects_unknown_key():
    # Arrange
    cfg = Config()

    # Act / Assert
    with pytest.raises(ValueError, match=UNKNOWN_FIELD):
        cfg.with_overrides(**{UNKNOWN_FIELD: 1})


def test_from_json_rejects_unknown_key(tmp_path):
    # Arrange
    path = tmp_path / "config.json"
    Config().to_json(path)
    raw = json.loads(path.read_text())
    raw[UNKNOWN_FIELD] = 1
    path.write_text(json.dumps(raw))

    # Act / Assert
    with pytest.raises(ValueError, match=UNKNOWN_FIELD):
        Config.from_json(path)


def test_run_training_saves_used_config(inter_file, tiny_cfg, tmp_path):
    # Arrange
    cfg = tiny_cfg.with_overrides(tau=OVERRIDDEN_TAU, epochs=1)
    out_dir = tmp_path / "run"

    # Act
    run_training(cfg, inter_file, out_dir, torch.device("cpu"))

    # Assert
    assert Config.from_json(out_dir / "config.json") == cfg


UNKNOWN_VALUE = "x"
ALLOWED_VARIANTS = ("dualview_full", "trm_only", "gnn_only", "simdcl_single")
ALLOWED_CL_SCHEDULES = ("decay", "legacy_rise")


def test_unknown_variant_raises():
    # Act / Assert
    with pytest.raises(ValueError, match="variant") as exc:
        Config(variant=UNKNOWN_VALUE)
    assert all(v in str(exc.value) for v in ALLOWED_VARIANTS)


def test_unknown_cl_schedule_raises():
    # Act / Assert
    with pytest.raises(ValueError, match="cl_schedule") as exc:
        Config(cl_schedule=UNKNOWN_VALUE)
    assert all(s in str(exc.value) for s in ALLOWED_CL_SCHEDULES)


def test_with_overrides_coerces_lists():
    """
    Given JSON-style list overrides (as parsed from --overrides or experiments.json)
    When with_overrides
    Then tuple-typed fields become tuples — otherwise ("gn",) != ["gn"] and a config with the
    same values would compare unequal to the one loaded from config.json.
    """
    # Act
    cfg = Config().with_overrides(da_methods=["gn"], topks=[10])

    # Assert
    assert cfg.da_methods == ("gn",)
    assert cfg.topks == SINGLE_TOPK


DEFAULT_LAMBDA = 0.5


@pytest.mark.parametrize(
    ("variant", "field", "overrides"),
    [
        ("trm_only", "lambda_gnn", {"cl_weight": 0, "lambda_gnn": DEFAULT_LAMBDA}),
        ("simdcl_single", "lambda_gnn", {"lambda_trm": 1.0, "lambda_gnn": DEFAULT_LAMBDA}),
        ("gnn_only", "lambda_trm", {"cl_weight": 0, "lambda_trm": DEFAULT_LAMBDA}),
    ],
)
def test_variant_requires_zero_lambda(variant, field, overrides):
    """
    Given a variant without a GNN (trm_only, simdcl_single) or without a TRM (gnn_only)
    When Config is built with a non-zero weight for the missing branch
    Then ValueError names the variant and the field — config.json must record the weights the
    model really used (PLAN D2/D3).
    """
    # Act / Assert
    with pytest.raises(ValueError, match=f"{variant}.*{field}"):
        Config(variant=variant, **overrides)


NONZERO_CL_WEIGHT = 0.1


@pytest.mark.parametrize(
    ("variant", "lambdas"),
    [("trm_only", {"lambda_gnn": 0}), ("gnn_only", {"lambda_trm": 0})],
)
def test_no_cl_variants_require_zero_cl_weight(variant, lambdas):
    """
    Given trm_only or gnn_only with valid lambdas
    When Config is built with cl_weight > 0
    Then ValueError — these baselines have no contrastive term; trm_only with CL would be
    simdcl_single under another name (PLAN D3).
    """
    # Act / Assert
    with pytest.raises(ValueError, match=f"{variant}.*cl_weight"):
        Config(variant=variant, cl_weight=NONZERO_CL_WEIGHT, **lambdas)


SIMDCL_SINGLE = {"variant": "simdcl_single", "lambda_trm": 1.0, "lambda_gnn": 0}


@pytest.mark.parametrize(
    ("field", "override"),
    [("cl_weight", {"cl_weight": 0}), ("lambda_trm", {"lambda_trm": 0})],
)
def test_simdcl_single_requires_cl(field, override):
    """
    Given simdcl_single (TRM encoder + TRM contrastive term)
    When cl_weight or lambda_trm is 0
    Then ValueError — without its CL term simdcl_single is trm_only under another name (PLAN D3).
    """
    # Act / Assert
    with pytest.raises(ValueError, match=f"simdcl_single.*{field}"):
        Config(**{**SIMDCL_SINGLE, **override})


@pytest.mark.parametrize(
    "overrides",
    [
        {"variant": "dualview_full"},
        {"variant": "trm_only", "cl_weight": 0, "lambda_gnn": 0},
        {"variant": "gnn_only", "cl_weight": 0, "lambda_trm": 0},
        SIMDCL_SINGLE,
        {"variant": "dualview_full", "cl_weight": 0},  # no_cl ablation: dualview_full has no cl_weight rule
    ],
    ids=["dualview_full", "trm_only", "gnn_only", "simdcl_single", "dualview_full_no_cl"],
)
def test_valid_presets_pass(overrides):
    # Act
    cfg = Config(**overrides)

    # Assert
    assert cfg.variant == overrides["variant"]


NEGATIVE_WORKERS = -1


def test_loader_workers_default_zero_and_negative_rejected():
    """
    Given the default Config and one with loader_workers = -1
    When they are built
    Then the default is 0 (graph built in the train step, phase A behavior) and a negative count
    raises ValueError naming the field (phase B T11).
    """
    # Act / Assert
    assert Config().loader_workers == 0
    with pytest.raises(ValueError, match="loader_workers"):
        Config(loader_workers=NEGATIVE_WORKERS)
