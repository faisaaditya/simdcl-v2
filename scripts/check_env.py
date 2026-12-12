"""Check the environment: python scripts/check_env.py

Prints Python, package, torch/CUDA/cuDNN and GPU versions and compares them with EXPECTED, the
verified environment (source of truth; docs/ENVIRONMENT.md and requirements.txt are kept in sync by
tests/test_check_env.py). Exit 0 if everything matches, 1 with the list of differences otherwise.
Read-only: never installs, upgrades or changes anything (CLAUDE.md rule 1, phase E PLAN D4).
"""

import argparse
import sys
from importlib import metadata

import torch

EXPECTED = {"python": "3.12.3", "torch": "2.14.1+cu132", "torch_cuda": "13.2", "cudnn": "92400",
            "cuda_available": "True", "gpu_name": "NVIDIA GeForce RTX 5060 Laptop GPU",
            "compute_capability": "12.0", "numpy": "2.5.4", "pandas": "3.1.1", "scipy": "1.18.1",
            "pytest": "9.2.0", "pytest-cov": "7.1.0", "matplotlib": "3.11.2", "tqdm": "4.70.1"}
PACKAGES = ("torch", "numpy", "pandas", "scipy", "pytest", "pytest-cov", "matplotlib", "tqdm")
NO_CUDA = "CUDA tidak tersedia"
NOT_INSTALLED = "not installed"


def collect() -> dict[str, str]:
    """Versions of this environment as strings, keyed like EXPECTED. torch is the full
    torch.__version__ (build suffix included); GPU fields are NO_CUDA without CUDA."""
    found = {"python": ".".join(map(str, sys.version_info[:3])), "torch": torch.__version__,
             "torch_cuda": str(torch.version.cuda), "cudnn": str(torch.backends.cudnn.version()),
             "cuda_available": str(torch.cuda.is_available())}
    for name in PACKAGES:
        if name == "torch":
            continue
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = NOT_INSTALLED
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        found["gpu_name"] = torch.cuda.get_device_name(0)
        found["compute_capability"] = f"{major}.{minor}"
    else:
        found["gpu_name"] = found["compute_capability"] = NO_CUDA
    return found


def compare(actual: dict, expected: dict) -> list[str]:
    """One line per key whose value differs: '<key>: expected <e>, found <a>'."""
    return [f"{key}: expected {want}, found {actual.get(key, NOT_INSTALLED)}"
            for key, want in expected.items() if actual.get(key) != want]


def main(argv=None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    actual = collect()
    for key in EXPECTED:
        print(f"{key:<20}{actual.get(key, NOT_INSTALLED)}")
    diffs = compare(actual, EXPECTED)
    if not diffs:
        print("OK: environment matches EXPECTED")
        return 0
    print(f"{len(diffs)} difference(s) from EXPECTED:")
    for line in diffs:
        print(f"  {line}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
