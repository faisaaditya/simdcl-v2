"""Branch diagnosis of finished runs: python scripts/branch_eval.py [--runs ...] [--datasets ...]

Scores each run's best.pt with every branch_eval mode (fused, zero_gnn, zero_trm, trm_direct,
gnn_direct) and writes <results>/summary/branch_eval.csv. Thin CLI over simdcl.branch_eval
(phase C2 PLAN D8). Run dirs are only read. A GPU job: do not run beside another GPU job.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))  # package is not installed (phase B D5)

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from simdcl.branch_eval import BRANCH_EVAL_COLUMNS, evaluate_run, find_runs  # noqa: E402
from simdcl.experiment import RESULTS_ROOT, dataset_path, load_experiments  # noqa: E402

DEFAULT_RUNS = ["dualview_full", "dualview_full__no_cl"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, help="<variant>[__<tag>] run names")
    parser.add_argument("--datasets", nargs="+", default=None, help="default: every dataset found")
    parser.add_argument("--data", type=Path, default=None,
                        help="dataset file override; only when every selected run is from one dataset")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    runs = find_runs(args.results, args.runs, args.datasets)
    if not runs:
        sys.exit(f"no finished runs under {args.results} for --runs {args.runs} "
                 f"--datasets {args.datasets or 'all'}; branch_eval.csv not written")
    found_datasets = sorted({run_dir.parent.parent.name for run_dir in runs})
    if args.data is not None and len(found_datasets) > 1:
        sys.exit(f"--data serves one dataset, but the selected runs come from {found_datasets}; "
                 f"pick one with --datasets or drop --data")
    exp = load_experiments()
    device = torch.device(args.device)
    rows = []
    for run_dir in runs:
        data = args.data or dataset_path(exp, run_dir.parent.parent.name)
        rows.extend(evaluate_run(run_dir, data, device))
    out = args.results / "summary" / "branch_eval.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=BRANCH_EVAL_COLUMNS).to_csv(out, index=False)
    print(f"{out}: {len(rows)} rows from {len(runs)} runs")


if __name__ == "__main__":
    main()
