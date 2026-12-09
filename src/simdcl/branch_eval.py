"""Phase C2 branch diagnosis: score a trained dual-view model with each branch alone or zeroed.

Every representation comes from model.forward / model.fuse, never from a copy of the fusion
formula (PLAN D13), so `fused` is exactly what training evaluated.
"""

import json
import warnings
from pathlib import Path

import pandas as pd
import torch
from torch import Tensor

from simdcl.config import Config
from simdcl.evaluate import _eval_sequences, evaluate_fullsort
from simdcl.models import SimDCLDualView
from simdcl.stats import RUN_DIR_PATTERN
from simdcl.train import _prepare, set_seed

MODES = ("fused", "zero_gnn", "zero_trm", "trm_direct", "gnn_direct")
FUSED_REPRODUCE_TOL = 1e-6  # PLAN D10: warn above this, do not fail
CSV_TOPKS = (5, 10, 20)  # hr@k / ndcg@k columns of BRANCH_EVAL_COLUMNS
BRANCH_EVAL_COLUMNS = ["dataset", "variant", "tag", "seed", "mode", "hr@5", "hr@10", "hr@20",
                       "ndcg@5", "ndcg@10", "ndcg@20", "norm_trm", "norm_gnn", "cos_trm_gnn",
                       "w_combine_trm", "w_combine_gnn", "contrib_trm", "contrib_gnn"]


def branch_repr(model, seq: Tensor, mode: str) -> Tensor:
    """seq [B, L] -> representation [B, D] for one MODES entry: fused = forward()[0]; zero_gnn /
    zero_trm = fuse with that branch's output replaced by zeros (bias kept); trm_direct /
    gnn_direct = the branch output itself, bypassing combine. Dual-branch models only."""
    if not (model.use_trm and model.use_gnn):
        raise ValueError(f"variant {model.variant} has one branch; branch_eval needs dualview_full")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    _, z_trm, z_gnn = model.forward(seq)
    if mode == "trm_direct":
        return z_trm
    if mode == "gnn_direct":
        return z_gnn
    if mode == "zero_gnn":
        return model.fuse(z_trm, torch.zeros_like(z_gnn))
    if mode == "zero_trm":
        return model.fuse(torch.zeros_like(z_trm), z_gnn)
    return model.fuse(z_trm, z_gnn)


def _combine_blocks(model) -> tuple[Tensor, Tensor, Tensor]:
    """-> (W_trm = W[:, :d], W_gnn = W[:, d:], b) of the combine layer; concat order [TRM, GNN]."""
    d = model.d_model
    W, b = model.combine.weight, model.combine.bias
    return W[:, :d], W[:, d:], b


CONCAT_PROBE_SEED = 0
CONCAT_PROBE_ROWS = 64
CONCAT_ORDER_TOLERANCE = 0.01


@torch.no_grad()
def check_concat_order(model) -> None:
    """Assert fuse concatenates [z_trm, z_gnn] (PLAN D14). A probe z from a local CPU generator
    (global RNG untouched) goes into the TRM slot; the result must sit much closer to the TRM block's
    output than to the GNN block's: ||a - t|| < 0.01 ||a - g||. Relative, so TF32 on GPU passes."""
    W_trm, W_gnn, b = _combine_blocks(model)
    gen = torch.Generator().manual_seed(CONCAT_PROBE_SEED)
    z = torch.randn(CONCAT_PROBE_ROWS, model.d_model, generator=gen).to(W_trm.device, W_trm.dtype)
    a = model.fuse(z, torch.zeros_like(z))
    t = torch.relu(z @ W_trm.T + b)
    g = torch.relu(z @ W_gnn.T + b)
    if not (a - t).norm() < CONCAT_ORDER_TOLERANCE * (a - g).norm():
        raise AssertionError("combine concat order changed: expected [z_trm, z_gnn]")


@torch.no_grad()
def combine_weight_norms(model) -> dict[str, float]:
    """Frobenius norms of the combine weight's TRM and GNN blocks."""
    check_concat_order(model)
    W_trm, W_gnn, _ = _combine_blocks(model)
    return {"w_combine_trm": W_trm.norm().item(), "w_combine_gnn": W_gnn.norm().item()}


@torch.no_grad()
def representation_stats(model, split_df: pd.DataFrame, history_df: pd.DataFrame, cfg: Config,
                         device: torch.device) -> dict[str, float]:
    """Means over the split's users that have an input (same inputs as evaluate_fullsort):
    norm_trm / norm_gnn = ||z||, cos_trm_gnn = cosine(z_trm, z_gnn), contrib_trm / contrib_gnn =
    ||W_trm z_trm|| / ||W_gnn z_gnn||, the combine blocks' outputs without bias (PLAN D14)."""
    model.eval()
    check_concat_order(model)
    user_hist_full = history_df.groupby("user_idx")["item_idx"].apply(list).to_dict()
    users = list(split_df.groupby("user_idx")["item_idx"].apply(list).to_dict())
    z_trm_parts, z_gnn_parts = [], []
    for i in range(0, len(users), cfg.eval_batch_users):
        seq_batch, targets, _ = _eval_sequences(users[i:i + cfg.eval_batch_users], user_hist_full, cfg)
        rows = [seq for seq, target in zip(seq_batch, targets) if target is not None]
        if not rows:
            continue
        _, z_trm, z_gnn = model.forward(torch.tensor(rows, dtype=torch.long, device=device))
        z_trm_parts.append(z_trm.float())
        z_gnn_parts.append(z_gnn.float())
    z_trm, z_gnn = torch.cat(z_trm_parts), torch.cat(z_gnn_parts)
    W_trm, W_gnn, _ = _combine_blocks(model)
    return {
        "norm_trm": z_trm.norm(dim=1).mean().item(),
        "norm_gnn": z_gnn.norm(dim=1).mean().item(),
        "cos_trm_gnn": torch.cosine_similarity(z_trm, z_gnn, dim=1).mean().item(),
        "contrib_trm": (z_trm @ W_trm.float().T).norm(dim=1).mean().item(),
        "contrib_gnn": (z_gnn @ W_gnn.float().T).norm(dim=1).mean().item(),
    }


def _run_key(run_dir: Path) -> dict:
    """<results>/<dataset>/<variant>[__<tag>]/seed<k> -> dataset, variant, tag ("" = none), seed."""
    variant, _, tag = run_dir.parent.name.partition("__")
    return {"dataset": run_dir.parent.parent.name, "variant": variant, "tag": tag,
            "seed": int(RUN_DIR_PATTERN.fullmatch(run_dir.name)[1])}


def check_run(run_dir) -> Config:
    """Cheap checks on a finished run before any scoring -> its Config. ValueError naming run_dir
    when config.json is missing or unreadable, the variant has one branch, or cfg.topks does not
    match the CSV columns (code review EH1, CQ2)."""
    run_dir = Path(run_dir)
    if not (run_dir / "config.json").is_file():
        raise ValueError(f"{run_dir}: config.json not found")
    try:
        cfg = Config.from_json(run_dir / "config.json")
    except ValueError as e:
        raise ValueError(f"{run_dir}: {e}") from e
    if cfg.variant != "dualview_full":
        raise ValueError(f"{run_dir}: variant {cfg.variant} has one branch; branch_eval needs dualview_full")
    if tuple(cfg.topks) != CSV_TOPKS:
        raise ValueError(f"{run_dir}: topks {tuple(cfg.topks)} do not match the branch_eval.csv columns {CSV_TOPKS}")
    return cfg


def evaluate_run(run_dir, data_path, device: torch.device, modes=MODES) -> list[dict]:
    """Score a finished run's best.pt once per mode on its test split -> one row per mode.

    Same setup as train.evaluate_checkpoint (config.json, set_seed, _prepare, full history);
    nothing is written to run_dir. A fused result more than 1e-6 from test.json only warns
    (GPU eval is not bit-reproducible, PLAN D10)."""
    run_dir = Path(run_dir)
    cfg = check_run(run_dir)
    set_seed(cfg.seed, cfg.deterministic, cfg.allow_tf32, cfg.cudnn_benchmark)
    train_df, val_df, test_df, n_items = _prepare(cfg, data_path, device)
    model = SimDCLDualView(n_items=n_items, cfg=cfg).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    full_history = pd.concat([train_df, val_df, test_df]).reset_index(drop=True)
    key = _run_key(run_dir)
    run_stats = {**representation_stats(model, test_df, full_history, cfg, device),
                 **combine_weight_norms(model)}  # per run, repeated on every mode row
    rows = []
    for mode in modes:
        res = evaluate_fullsort(model, test_df, full_history, cfg, device,
                                repr_fn=lambda m, seq, mode=mode: branch_repr(m, seq, mode))
        rows.append({**key, "mode": mode, **{f"hr@{k}": v for k, v in res.hr.items()},
                     **{f"ndcg@{k}": v for k, v in res.ndcg.items()}, **run_stats})
    if "fused" in modes:
        _warn_if_fused_deviates(run_dir, next(r for r in rows if r["mode"] == "fused"))
    return [{c: row[c] for c in BRANCH_EVAL_COLUMNS} for row in rows]


def _warn_if_fused_deviates(run_dir: Path, fused: dict) -> None:
    test = json.loads((run_dir / "test.json").read_text())
    reported = {f"{m}@{k}": v for m in ("hr", "ndcg") for k, v in test[m].items()}
    off = {c: (fused[c], v) for c, v in reported.items() if c in fused and abs(fused[c] - v) > FUSED_REPRODUCE_TOL}
    if off:
        warnings.warn(f"{run_dir}: fused deviates from test.json by more than {FUSED_REPRODUCE_TOL} "
                      f"(branch_eval, test.json): {off}", stacklevel=2)


def find_runs(results_root, run_names, datasets=None) -> list[Path]:
    """Finished seeds <results_root>/<dataset>/<run_name>/seed<k> (test.json and best.pt present)
    for the given run names (<variant>[__<tag>]), optionally only in the given datasets; sorted.
    Interrupted dirs (seed<k>.incomplete-*) are skipped."""
    found = []
    for seed_dir in sorted(Path(results_root).glob("*/*/seed*")):
        if (seed_dir.parent.name in run_names and RUN_DIR_PATTERN.fullmatch(seed_dir.name)
                and (datasets is None or seed_dir.parent.parent.name in datasets)
                and all((seed_dir / f).is_file() for f in ("test.json", "best.pt"))):
            found.append(seed_dir)
    return found
