"""Config: frozen dataclass + JSON (S6, PLAN D2/D6)."""

import json
from dataclasses import fields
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


FIXED_IMPL = "fixed"
LEGACY_IMPL = "legacy"
IMPL_FIELDS = ("graph_impl", "last_index_impl")


def test_impl_keys_default_fixed():
    """
    Given the default Config
    When it is built
    Then graph_impl and last_index_impl are "fixed": the B1/B4 fixes stay the default, the legacy
    (notebook) behavior is opt-in only (phase C2 P2).
    """
    # Act
    cfg = Config()

    # Assert
    assert (cfg.graph_impl, cfg.last_index_impl) == (FIXED_IMPL, FIXED_IMPL)


UNKNOWN_IMPL = "bogus"


@pytest.mark.parametrize("field", IMPL_FIELDS)
def test_unknown_impl_rejected(field):
    # Act / Assert
    with pytest.raises(ValueError, match=f"{field}.*{FIXED_IMPL}.*{LEGACY_IMPL}"):
        Config(**{field: UNKNOWN_IMPL})


TRM_ONLY = {"variant": "trm_only", "cl_weight": 0, "lambda_gnn": 0}
NO_GNN_PRESETS = {"trm_only": TRM_ONLY, "simdcl_single": SIMDCL_SINGLE}


@pytest.mark.parametrize("variant", list(NO_GNN_PRESETS))
def test_graph_impl_legacy_rejected_without_gnn(variant):
    """
    Given a variant without a GNN branch (trm_only, simdcl_single)
    When Config is built with graph_impl="legacy"
    Then ValueError names the variant and graph_impl — the flag would have no effect, so
    config.json would record a graph the model never built (phase C2 D6).
    """
    # Act / Assert
    with pytest.raises(ValueError, match=f"{variant}.*graph_impl"):
        Config(**NO_GNN_PRESETS[variant], graph_impl=LEGACY_IMPL)


LEGACY_WORKERS = 2


def test_graph_impl_legacy_rejected_with_loader_workers():
    """
    Given graph_impl="legacy" and loader_workers > 0
    When Config is built
    Then ValueError names both fields — DataLoader workers precompute the fixed graph, so the
    legacy flag would be silently ignored (phase C2 D6).
    """
    # Act / Assert
    with pytest.raises(ValueError, match="graph_impl.*loader_workers"):
        Config(graph_impl=LEGACY_IMPL, loader_workers=LEGACY_WORKERS)


def test_last_index_impl_legacy_allowed_for_trm_only():
    """
    Given the trm_only preset
    When Config is built with last_index_impl="legacy"
    Then it is valid — B4 lives in the TRM branch too, which tier c2 trm_only__legacy_last
    measures (phase C2 D3).
    """
    # Act
    cfg = Config(**TRM_ONLY, last_index_impl=LEGACY_IMPL)

    # Assert
    assert cfg.last_index_impl == LEGACY_IMPL


def test_base_json_has_every_config_field():
    """
    Given configs/base.json
    When its keys are compared with the Config fields
    Then they are the same set — from_json fills a missing key with its default, so
    test_base_json_matches_defaults alone cannot notice a field that base.json lacks
    (phase C2 D17).
    """
    # Act
    keys = set(json.loads(BASE_JSON.read_text()))

    # Assert
    assert keys == {f.name for f in fields(Config)}


PYTHON_BACKEND = "python"
TORCH_BACKEND = "torch"
GRAPH_BACKENDS = (PYTHON_BACKEND, TORCH_BACKEND)


def test_graph_backend_default_is_torch():
    """
    Given the default Config
    When it is built
    Then graph_backend is "torch" — flipped in its own commit after the CPU/CUDA bit-identity
    proofs and the E3 measurement (epoch time −32%); "python" stays available (phase E PLAN D3).
    """
    # Act
    cfg = Config()

    # Assert
    assert cfg.graph_backend == TORCH_BACKEND


@pytest.mark.parametrize("backend", GRAPH_BACKENDS)
def test_graph_backend_accepts_python_and_torch(backend):
    # Act
    cfg = Config(graph_backend=backend)

    # Assert
    assert cfg.graph_backend == backend


def test_unknown_graph_backend_rejected():
    # Act / Assert
    with pytest.raises(ValueError, match=f"graph_backend.*{UNKNOWN_IMPL}.*{PYTHON_BACKEND}.*{TORCH_BACKEND}"):
        Config(graph_backend=UNKNOWN_IMPL)


@pytest.mark.parametrize("backend", GRAPH_BACKENDS)
def test_graph_backend_accepted_with_legacy_graph_impl(backend):
    """
    Given graph_impl="legacy"
    When Config is built with either graph_backend
    Then it is valid, not a ValueError — the legacy path always uses legacy_build_session_graph and
    ignores graph_backend, so old c2 config.json files (which read as the default backend) still
    load (phase E PLAN D7).
    """
    # Act
    cfg = Config(graph_impl=LEGACY_IMPL, graph_backend=backend)

    # Assert
    assert (cfg.graph_impl, cfg.graph_backend) == (LEGACY_IMPL, backend)


@pytest.mark.parametrize("variant", list(NO_GNN_PRESETS))
def test_graph_backend_accepted_without_gnn(variant):
    """
    Given a variant without a GNN branch (trm_only, simdcl_single)
    When Config is built with graph_backend="torch"
    Then it is valid — no graph is built, so the backend is ignored rather than rejected (unlike
    graph_impl="legacy"): finished Tier 1 runs of these variants must keep loading (PLAN D7).
    """
    # Act
    cfg = Config(**NO_GNN_PRESETS[variant], graph_backend=TORCH_BACKEND)

    # Assert
    assert cfg.graph_backend == TORCH_BACKEND
