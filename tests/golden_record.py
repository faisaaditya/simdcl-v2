"""Golden files under tests/golden/ (phase C2 PLAN P1, D5, D15): compare, or record once.

Record mode: SIMDCL_RECORD_GOLDEN=1 (see tests/golden/record.py). It never overwrites an existing
golden file and never passes: after writing all files of a test, the test fails so that only a
normal run can be green.
"""

import os
from pathlib import Path

import pytest

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
RECORD_ENV = "SIMDCL_RECORD_GOLDEN"


def golden_files(actual: dict[Path, bytes]) -> dict[Path, bytes]:
    """{golden path: actual bytes} -> {golden path: golden bytes}.

    Record mode: refuse (before writing anything) if any golden file exists, else write them all
    and fail. Normal mode: fail if a golden file is missing.
    """
    if os.environ.get(RECORD_ENV) == "1":
        existing = [str(p) for p in actual if p.exists()]
        if existing:
            pytest.fail(f"{existing}: golden sudah ada — hapus manual dan catat alasan di CHANGELOG bila "
                        f"memang perlu direkam ulang")
        for path, data in actual.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        pytest.fail(f"{[str(p) for p in actual]}: golden direkam — jalankan ulang tanpa {RECORD_ENV}")
    missing = [str(p) for p in actual if not p.exists()]
    if missing:
        pytest.fail(f"{missing}: golden belum ada — rekam dengan python tests/golden/record.py")
    return {path: path.read_bytes() for path in actual}
