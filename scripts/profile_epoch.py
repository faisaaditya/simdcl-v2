"""Profile one epoch: python scripts/profile_epoch.py --dataset ml-1m --variant dualview_full --batches 200

Prints seconds and % of the train step per segment and writes
results/profile/<dataset>_<variant>[__<tag>].json (segments, GOAA gradient check, config, env, git).
--overrides '{"graph_backend": "torch"}' changes the preset config; --tag keeps such a profile from
overwriting the untagged one (phase E PLAN D6). --overrides needs --tag, and an existing profile file is
never overwritten (phase E review M1).
With --checkpoint <best.pt> only the GOAA gradient check runs, on those weights, and is written to
results/profile/<dataset>_<variant>_goaa_<run>.json (<run> = name of the checkpoint's run dir).
Thin CLI over simdcl.profiling (phase B PLAN D5). Run alone on the GPU (CLAUDE.md).
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # package is not installed (D5)

import torch  # noqa: E402

from simdcl.experiment import (RESULTS_ROOT, RunSpec, build_config, dataset_path, env_info,  # noqa: E402
                               git_info, load_experiments)
from simdcl.profiling import goaa_check_run, profile_epoch  # noqa: E402

STEP_SEGMENTS = ("data_loading", "graph", "augment", "goaa", "forward", "backward_optimizer")
DEFAULT_SEED = 42


def profile_config(dataset: str, variant: str, overrides: dict, exp: dict):
    """Preset config for (dataset, variant) plus overrides, validated once like run_experiment."""
    return build_config(RunSpec(tier=None, dataset=dataset, variant=variant, seed=DEFAULT_SEED,
                                overrides=overrides), exp)


def profile_path(dataset: str, variant: str, tag: str | None) -> Path:
    """results/profile/<dataset>_<variant>[__<tag>].json"""
    name = f"{dataset}_{variant}" if not tag else f"{dataset}_{variant}__{tag}"
    return RESULTS_ROOT / "profile" / f"{name}.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="ml-1m")
    parser.add_argument("--variant", default="dualview_full")
    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="best.pt: run only the GOAA gradient check on these weights")
    parser.add_argument("--overrides", type=json.loads, default={}, help='JSON, e.g. \'{"graph_backend": "torch"}\'')
    parser.add_argument("--tag", default=None, help="output file suffix <dataset>_<variant>__<tag>.json")
    args = parser.parse_args(argv)
    out = profile_path(args.dataset, args.variant, args.tag)
    if args.checkpoint is None:  # checked before any work; a recorded profile is never replaced (review M1)
        if args.overrides and not args.tag:
            parser.error("--overrides needs --tag, so the untagged profile keeps its own config")
        if out.exists():
            parser.error(f"{out} already exists; use another --tag (or move the file away)")

    exp = load_experiments()
    device = torch.device(args.device)
    cfg = profile_config(args.dataset, args.variant, args.overrides, exp)
    data = dataset_path(exp, args.dataset)
    if args.checkpoint is not None:
        _checkpoint_check(args, cfg, data, device)
        return
    segments = profile_epoch(cfg, data, device, n_batches=args.batches)
    grad_check = goaa_check_run(cfg, data, device)  # manual check 2 on a fresh model

    step = sum(segments[k] for k in STEP_SEGMENTS)
    print(f"{'segment':<20}{'seconds':>10}{'% of step':>12}")
    for k in STEP_SEGMENTS:
        print(f"{k:<20}{segments[k]:>10.3f}{100 * segments[k] / step:>11.1f}%")
    print(f"{'step (sum)':<20}{step:>10.3f}")
    print(f"{'eval_val':<20}{segments['eval_val']:>10.3f}")
    print(f"{'total':<20}{segments['total']:>10.3f}  ({segments['n_batches']} batches, "
          f"{segments['graph_calls']} graph calls)")
    print(f"GOAA grad check: {grad_check}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"segments": segments, "step_seconds": step,
                               "percent_of_step": {k: 100 * segments[k] / step for k in STEP_SEGMENTS},
                               "goaa_grad_check": grad_check, "requested_batches": args.batches,
                               "config": asdict(cfg), "env": env_info(), "git": git_info()}, indent=2) + "\n")
    print(f"wrote {out}")


def _checkpoint_check(args, cfg, data, device):
    """Manual check 2 on trained weights. The config comes from the preset, as for the run that
    wrote the checkpoint; pass the matching --dataset/--variant."""
    grad_check = goaa_check_run(cfg, data, device, ckpt=args.checkpoint)
    print(f"GOAA grad check ({args.checkpoint}): {grad_check}")
    run = "_".join(args.checkpoint.resolve().parent.parts[-2:])  # e.g. dualview_full__smoke_seed42
    out = RESULTS_ROOT / "profile" / f"{args.dataset}_{args.variant}_goaa_{run}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"checkpoint": str(args.checkpoint), "goaa_grad_check": grad_check,
                               "config": asdict(cfg), "env": env_info(), "git": git_info()}, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
