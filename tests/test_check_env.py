"""scripts/check_env.py: read-only environment check against EXPECTED (phase E, E1, PLAN D4)."""

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECK_ENV_SCRIPT = REPO_ROOT / "scripts" / "check_env.py"
ENVIRONMENT_MD = REPO_ROOT / "docs" / "ENVIRONMENT.md"
REQUIREMENTS_TXT = REPO_ROOT / "requirements.txt"
EXIT_OK = 0
EXIT_MISMATCH = 1


@pytest.fixture
def check_env():
    """scripts/check_env.py loaded as a module, so main(argv) runs in-process."""
    spec = importlib.util.spec_from_file_location("check_env", CHECK_ENV_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_matching_env_exits_zero(check_env, monkeypatch, capsys):
    # Arrange
    monkeypatch.setattr(check_env, "collect", lambda: dict(check_env.EXPECTED))

    # Act
    code = check_env.main([])

    # Assert
    out = capsys.readouterr().out
    assert code == EXIT_OK
    assert all(key in out for key in check_env.EXPECTED)


def test_mismatch_lists_differences(check_env, monkeypatch, capsys):
    """
    Given torch reported without its build suffix and a different numpy
    When main runs
    Then exit 1 and both differences are listed — torch is compared as the full string
    (2.14.1 != 2.14.1+cu132), so a CPU-only or other-CUDA build is caught (PLAN D4).
    """
    # Arrange
    TORCH_NO_SUFFIX = "2.14.1"
    OTHER_NUMPY = "2.5.3"
    actual = {**check_env.EXPECTED, "torch": TORCH_NO_SUFFIX, "numpy": OTHER_NUMPY}
    monkeypatch.setattr(check_env, "collect", lambda: actual)

    # Act
    code = check_env.main([])

    # Assert
    out = capsys.readouterr().out
    assert code == EXIT_MISMATCH
    assert f"torch: expected {check_env.EXPECTED['torch']}, found {TORCH_NO_SUFFIX}" in out
    assert f"numpy: expected {check_env.EXPECTED['numpy']}, found {OTHER_NUMPY}" in out


def test_no_cuda_is_a_finding_not_a_crash(check_env, monkeypatch, capsys):
    """
    Given a machine where torch sees no CUDA device
    When main runs with the real collect
    Then exit 1 with "CUDA tidak tersedia" reported as a finding and no exception — the check
    must still run on a CPU-only box (SPEC-PHASE-E E1).
    """
    # Arrange
    monkeypatch.setattr(check_env.torch.cuda, "is_available", lambda: False)

    # Act
    code = check_env.main([])

    # Assert
    out = capsys.readouterr().out
    assert code == EXIT_MISMATCH
    assert f"gpu_name: expected {check_env.EXPECTED['gpu_name']}, found {check_env.NO_CUDA}" in out


def test_missing_package_is_reported(check_env, monkeypatch):
    # Arrange
    MISSING = "matplotlib"
    real_version = check_env.metadata.version

    def version(name):
        if name == MISSING:
            raise check_env.metadata.PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(check_env.metadata, "version", version)

    # Act
    actual = check_env.collect()

    # Assert
    assert actual[MISSING] == check_env.NOT_INSTALLED
    assert f"{MISSING}: expected {check_env.EXPECTED[MISSING]}, found {check_env.NOT_INSTALLED}" in \
        check_env.compare(actual, check_env.EXPECTED)


def test_help_subprocess(tmp_path):
    # Act
    result = subprocess.run([sys.executable, str(CHECK_ENV_SCRIPT), "--help"], cwd=tmp_path,
                            capture_output=True, text=True)

    # Assert
    assert result.returncode == EXIT_OK, result.stderr


def _table_rows(markdown: str) -> dict[str, str]:
    """First two cells of every markdown table row: | name | value | -> {name: value}."""
    rows = {}
    for line in markdown.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.lstrip().startswith("|") and len(cells) >= 2:
            rows[cells[0]] = cells[1]
    return rows


def _documented_versions(markdown: str) -> dict[str, str]:
    """docs/ENVIRONMENT.md tables -> values keyed like EXPECTED (torch row also carries CUDA and
    cuDNN; the GPU row carries the name and the compute capability)."""
    rows = _table_rows(markdown)
    documented = {"python": rows["Python"], "numpy": rows["numpy"], "pandas": rows["pandas"],
                  "scipy": rows["scipy"], "matplotlib": rows["matplotlib"], "tqdm": rows["tqdm"]}
    documented["pytest"], documented["pytest-cov"] = rows["pytest / pytest-cov"].split(" / ")
    torch_row = re.fullmatch(r"(\S+) \(CUDA (\S+), cuDNN (\d+)\)", rows["torch"])
    documented["torch"], documented["torch_cuda"], documented["cudnn"] = torch_row.groups()
    gpu_row = re.match(r"([^,]+), .*compute capability (\d+\.\d+)", rows["GPU"])
    documented["gpu_name"], documented["compute_capability"] = gpu_row.groups()
    return documented


def test_environment_doc_matches_expected(check_env):
    """
    Given the version tables of docs/ENVIRONMENT.md
    When their rows are parsed
    Then every documented version equals EXPECTED — EXPECTED in scripts/check_env.py is the source
    of truth and this test keeps the human-readable table from drifting (PLAN D4).
    """
    # Act
    documented = _documented_versions(ENVIRONMENT_MD.read_text())

    # Assert
    assert documented == {k: check_env.EXPECTED[k] for k in documented}
    assert set(check_env.EXPECTED) - set(documented) == {"cuda_available"}


def test_requirements_match_expected(check_env):
    """
    Given the == pins of requirements.txt
    When they are compared with EXPECTED restricted to PACKAGES
    Then they are equal both ways (every pin is a PACKAGES entry, every PACKAGES entry is pinned);
    the six non-package keys of EXPECTED are not pip packages and are excluded (PLAN D4).
    """
    # Arrange
    pins = dict(line.split("==", 1) for line in REQUIREMENTS_TXT.read_text().splitlines()
                if "==" in line and not line.lstrip().startswith("#"))

    # Act
    expected_pins = {k: check_env.EXPECTED[k] for k in check_env.PACKAGES}

    # Assert
    assert pins == expected_pins
