"""Profile one epoch: python scripts/profile_epoch.py --dataset ml-1m --variant dualview_full --batches 200

Prints seconds and % of the train step per segment and writes
results/profile/<dataset>_<variant>.json (segments, GOAA gradient check, config, env, git).
Thin CLI over simdcl.profiling (phase B PLAN D5). Run alone on the GPU (CLAUDE.md).
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # package is not installed (D5)

import torch  # noqa: E402

from simdcl.data import SeqDataset  # noqa: E402
from simdcl.experiment import (RESULTS_ROOT, RunSpec, build_config, dataset_path, env_info,  # noqa: E402
                               git_info, load_experiments)
from simdcl.models import SimDCLDualView  # noqa: E402
from simdcl.profiling import goaa_grad_check, profile_epoch  # noqa: E402
from simdcl.train import _prepare, set_seed  # noqa: E402

STEP_SEGMENTS = ("data_loading", "graph", "augment", "goaa", "forward", "backward_optimizer")
DEFAULT_SEED = 42


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="ml-1m")
    parser.add_argument("--variant", default="dualview_full")
    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    exp = load_experiments()
    device = torch.device(args.device)
    cfg = build_config(RunSpec(tier=None, dataset=args.dataset, variant=args.variant, seed=DEFAULT_SEED), exp)
    data = dataset_path(exp, args.dataset)
    segments = profile_epoch(cfg, data, device, n_batches=args.batches)

    # Manual check 2 on a freshly initialized model and the first cfg.batch_size train samples.
    set_seed(cfg.seed, cfg.deterministic, cfg.allow_tf32, cfg.cudnn_benchmark)
    train_df, _, _, n_items = _prepare(cfg, data, device)
    model = SimDCLDualView(n_items=n_items, cfg=cfg).to(device)
    ds = SeqDataset(train_df, cfg.seq_len)
    seq = torch.stack([ds[i][1] for i in range(min(cfg.batch_size, len(ds)))])
    grad_check = goaa_grad_check(model, seq, cfg, device)

    step = sum(segments[k] for k in STEP_SEGMENTS)
    print(f"{'segment':<20}{'seconds':>10}{'% of step':>12}")
    for k in STEP_SEGMENTS:
        print(f"{k:<20}{segments[k]:>10.3f}{100 * segments[k] / step:>11.1f}%")
    print(f"{'step (sum)':<20}{step:>10.3f}")
    print(f"{'eval_val':<20}{segments['eval_val']:>10.3f}")
    print(f"{'total':<20}{segments['total']:>10.3f}  ({segments['n_batches']} batches, "
          f"{segments['graph_calls']} graph calls)")
    print(f"GOAA grad check: {grad_check}")

    out = RESULTS_ROOT / "profile" / f"{args.dataset}_{args.variant}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"segments": segments, "step_seconds": step,
                               "percent_of_step": {k: 100 * segments[k] / step for k in STEP_SEGMENTS},
                               "goaa_grad_check": grad_check, "requested_batches": args.batches,
                               "config": asdict(cfg), "env": env_info(), "git": git_info()}, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
