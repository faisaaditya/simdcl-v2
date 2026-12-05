"""Shared fixtures (PLAN, Testing section). CPU only, small synthetic data."""

import numpy as np
import pytest
import torch

from simdcl.config import Config
from simdcl.models import SimDCLDualView
from torch_state import torch_state_guard

INTER_HEADER = "user_id:token\titem_id:token\ttimestamp:float\tnote:token"
INTER_N_USERS = 30
INTER_N_ITEMS = 40
INTER_MIN_LEN = 3
INTER_MAX_LEN = 12
INTER_SEED = 0
# Steam-like extra column: empty fields and values containing spaces
INTER_NOTES = ("", "great game", "ok", "", "would  play again")


@pytest.fixture(autouse=True)
def restore_torch_state():
    """T-4: every test leaves backend flags and torch/random/numpy RNG as it found them."""
    with torch_state_guard():
        yield


@pytest.fixture
def tiny_cfg():
    return Config(
        seq_len=5,
        d_model=16,
        n_heads=2,
        n_layers=1,
        batch_size=8,
        epochs=2,
        amp=False,
        allow_tf32=False,
        cudnn_benchmark=False,
        deterministic=True,
        eval_batch_users=4,
    )


@pytest.fixture
def inter_file(tmp_path):
    """RecBole-style tab-separated .inter file: 30 users x 3-12 interactions, 40 items (seed 0)."""
    rng = np.random.default_rng(INTER_SEED)
    lines = [INTER_HEADER]
    for u in range(INTER_N_USERS):
        n = int(rng.integers(INTER_MIN_LEN, INTER_MAX_LEN + 1))
        items = rng.integers(1, INTER_N_ITEMS + 1, size=n)
        for t, item in enumerate(items):
            note = INTER_NOTES[int(rng.integers(len(INTER_NOTES)))]
            lines.append(f"u{u}\ti{item}\t{1_000_000 + 10 * t}.0\t{note}")
    path = tmp_path / "tiny.inter"
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def tiny_model(tiny_cfg):
    torch.manual_seed(0)
    return SimDCLDualView(n_items=INTER_N_ITEMS + 1, cfg=tiny_cfg)
