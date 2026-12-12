"""Summarize runner results: python scripts/summarize.py [--results results] [--include-tags smoke]

Writes <results>/summary/metrics_mean_std.csv, wilcoxon.csv, thesis_vs_v2.csv and
wilcoxon_analyses.csv (phase E: the "analyses" comparisons of experiments.json, Holm family
<dataset>/analysis). Thin CLI over simdcl.stats (phase B PLAN D5); no PNG, nothing under docs/.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))  # package is not installed (D5)

from simdcl.experiment import RESULTS_ROOT, load_experiments  # noqa: E402
from simdcl.stats import summary_tables  # noqa: E402

THESIS_CSV = REPO_ROOT / "data" / "thesis_results.csv"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--include-tags", nargs="*", default=[], help="e.g. smoke (excluded by default)")
    args = parser.parse_args(argv)
    out = args.results / "summary"
    out.mkdir(parents=True, exist_ok=True)
    for name, table in summary_tables(args.results, load_experiments(), THESIS_CSV,
                                      include_tags=tuple(args.include_tags)).items():
        table.to_csv(out / name, index=False)
        print(f"{out / name}: {len(table)} rows")


if __name__ == "__main__":
    main()
