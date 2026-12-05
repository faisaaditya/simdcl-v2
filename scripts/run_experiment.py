"""Run one experiment: python scripts/run_experiment.py --dataset ml-1m --variant trm_only --seed 42

Thin CLI over simdcl.experiment (phase B PLAN D5). Results go to results/<dataset>/<variant>[__<tag>]/seed<k>/.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # package is not installed (D5)

import torch  # noqa: E402

from simdcl.experiment import RunSpec, load_experiments, run_one  # noqa: E402

DEFAULT_SEED = 42


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--dataset", help="dataset name from configs/experiments.json")
    target.add_argument("--tier", help="run a whole tier from configs/experiments.json")
    parser.add_argument("--variant", default="dualview_full")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--overrides", type=json.loads, default={}, help='JSON, e.g. \'{"epochs": 2}\'')
    parser.add_argument("--tag", default=None, help="run dir suffix <variant>__<tag>; required for overrides "
                                                    "on an existing run")
    parser.add_argument("--dry-run", action="store_true", help="print the runs without training")
    parser.add_argument("--allow-dirty", action="store_true", help="run with uncommitted changes")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.tier is not None or args.dry_run:
        sys.exit("--tier and --dry-run are not implemented yet")
    exp = load_experiments()
    spec = RunSpec(tier=None, dataset=args.dataset, variant=args.variant, seed=args.seed,
                   tag=args.tag, overrides=args.overrides)
    status = run_one(spec, exp, torch.device(args.device), allow_dirty=args.allow_dirty)
    print(f"{status}: {spec}")


if __name__ == "__main__":
    main()
