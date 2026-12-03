"""Environment hygiene (S5): no notebook-only side effects in src/, backend flags come from Config."""

import re
from pathlib import Path

import pytest
import torch

from simdcl.train import set_seed

SEED = 0
REPO_ROOT = Path(__file__).resolve().parents[1]
SCANNED_DIRS = ("src", "scripts")  # scripts/ may not exist yet
FORBIDDEN = re.compile(
    r"pip install|/mnt/c|C:\\|set_per_process_memory_fraction|delim_whitespace"
    r"|globals\(\)|google\.colab|drive\.mount|DRIVE_SAVE"
)
# Single allowance: the legacy S3 fallback stays in data.py until T9 removes it.
ALLOWED_UNTIL_T9 = {("data.py", "delim_whitespace")}


@pytest.fixture
def restore_backend_flags():
    saved = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic,
    )
    yield
    (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic,
    ) = saved


def _backend_flags():
    return (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark,
    )


def test_set_seed_flags(restore_backend_flags):
    # Act / Assert — all off
    set_seed(SEED, deterministic=False, allow_tf32=False, cudnn_benchmark=False)
    assert _backend_flags() == (False, False, False)

    # Act / Assert — all on (notebook behavior)
    set_seed(SEED, deterministic=False, allow_tf32=True, cudnn_benchmark=True)
    assert _backend_flags() == (True, True, True)


def test_no_forbidden_patterns():
    # Arrange
    files = [f for d in SCANNED_DIRS for f in (REPO_ROOT / d).rglob("*.py")]

    # Act
    hits = [
        (f.name, m.group(0), lineno)
        for f in files
        for lineno, line in enumerate(f.read_text().splitlines(), start=1)
        for m in FORBIDDEN.finditer(line)
        if (f.name, m.group(0)) not in ALLOWED_UNTIL_T9
    ]

    # Assert
    assert files, "nothing scanned"
    assert hits == []
