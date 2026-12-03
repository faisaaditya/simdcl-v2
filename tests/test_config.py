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
