"""Record the phase C2 golden files once (PLAN P1): python tests/golden/record.py [pytest node ...]

Runs the golden tests with SIMDCL_RECORD_GOLDEN=1 on one intra-op thread. Record mode refuses to
overwrite an existing golden file and always ends red; run the tests again without the variable to
see them pass. Re-recording needs a manual delete and a written reason in CHANGELOG.md.
"""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_TESTS = ("tests/test_stats.py::test_summary_csvs_byte_identical_to_golden",
                "tests/test_golden_variants.py")


def main(argv=None) -> int:
    nodes = (sys.argv[1:] if argv is None else argv) or list(GOLDEN_TESTS)
    env = {**os.environ, "SIMDCL_RECORD_GOLDEN": "1"}
    return subprocess.run([sys.executable, "-m", "pytest", "-q", *nodes], cwd=REPO_ROOT, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
