"""Training (notebook cells 4, 13, 14, 16).

Port of the notebook with deviations; the full list with numbers is in CHANGELOG.md. In this
module: B5 (cl_lambda decays after warm-up), S1 (augmented TRM repr is masked), pos_quantile
passed to object_filtering (B3), AMP autocast off on CPU (D7), test split evaluated once (S7),
no config column in metrics.csv, empty-loader guard, one print line per epoch instead of tqdm.
Phase B: CL branches with zero static weight are skipped (D4); metrics.csv records
scaler_skipped_steps and grad_norm_mean, test.json records n_params (D10).
Not carried over (D8): package installs, Drive autosave, GPU memory fraction, periodic cache
clearing. TF32 / cudnn.benchmark come from the config.
"""

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from simdcl.augment import augment
from simdcl.config import CL_SCHEDULES, Config
from simdcl.contrastive import debiased_info_nce, goaa, object_filtering
from simdcl.data import SeqDataset, leave_last_2_split, load_interactions, make_loader
from simdcl.evaluate import EvalResult, evaluate_fullsort
from simdcl.models import SimDCLDualView

EARLY_STOP_METRIC_K = 10  # early stopping and best.pt on val HR@10 (cell 16)


def set_seed(seed: int, deterministic: bool, allow_tf32: bool, cudnn_benchmark: bool) -> None:
    """Cell 4. Backend flags come from the config (PLAN D8); defaults True = notebook.

    deterministic=True only sets the cudnn flags (and turns benchmark off). It does not call
    torch.use_deterministic_algorithms, so CUDA runs are not bit-reproducible (gather backward
    uses atomics). Not enabled without measurement (CLAUDE.md rule 2).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = cudnn_benchmark and not deterministic
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32


def _cosine_schedule(t, T, base):
    """Cosine decay from base (t=0) to 0 (t=T), as Pers. 2-27 (B5; the notebook used 1 - cos)."""
    x = t / max(1, T)
    return base * (1 + math.cos(math.pi * x)) / 2


def cl_lambda(epoch: int, total: int, base: float, warmup: int, schedule: str = "decay") -> float:
    """= paper_adaptive_lambda (cell 13): linear warm-up, then cosine decay (thesis §3.11, B5).

    schedule="legacy_rise" keeps the notebook's base·(1−cos(πx))/2 after warm-up (rises to base
    at epoch == total), to measure the B5 effect; the warm-up is the same for both.
    An unknown schedule raises ValueError (no silent fallback to "decay").
    """
    if schedule not in CL_SCHEDULES:
        raise ValueError(f"Unknown cl schedule {schedule!r}; allowed: {CL_SCHEDULES}")
    if epoch <= warmup:
        return base * (epoch / max(1, warmup))
    if schedule == "legacy_rise":
        x = (epoch - warmup) / max(1, total - warmup)
        return base * (1 - math.cos(math.pi * x)) / 2
    return _cosine_schedule(epoch - warmup, total - warmup, base)


class EarlyStopping:
    """= PaperEarlyStopping (cell 13)."""

    def __init__(self, patience: int, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best = None
        self.early_stop = False

    def __call__(self, score: float) -> bool:
        if self.best is None or score > self.best + self.min_delta:
            self.best = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop


class Trainer:
    """= PaperTrainer (cell 14)."""

    def __init__(self, model, optimizer, scaler, cfg: Config, device: torch.device):
        self.model = model
        self.optimizer = optimizer
        self.scaler = scaler
        self.cfg = cfg
        self.device = device
        self.use_amp = cfg.amp and device.type == "cuda"  # PLAN D7
        self.accum_step = 0
        # Phase B D4: a CL branch runs only if its static weight is > 0 (never the per-epoch λ).
        self.cl_trm_on = model.use_trm and cfg.cl_weight * cfg.lambda_trm > 0
        self.cl_gnn_on = model.use_gnn and cfg.cl_weight * cfg.lambda_gnn > 0

    def _filter(self, orig, aug):
        c = self.cfg
        return object_filtering(orig, aug, phi=c.phi, adaptive=c.adaptive_phi,
                                quantile=c.phi_quantile, pos_quantile=c.pos_quantile)

    def _cl_loss(self, orig, aug):
        alpha_pos, alpha_neg, _ = self._filter(orig, aug)
        alpha_pos2, alpha_neg2, _ = self._filter(aug, orig)
        return debiased_info_nce(orig, aug, tau=self.cfg.tau,
                                 alpha_pos=alpha_pos, alpha_neg=alpha_neg,
                                 alpha_pos2=alpha_pos2, alpha_neg2=alpha_neg2)

    def compute_cl_terms(self, seq, trm_repr, gnn_repr):
        """CL terms of the active branches (D4); an inactive branch gives 0 without any work.

        For dualview_full defaults the call order (and RNG use) is the phase A one: augment,
        GOAA, TRM view, GNN view, noise TRM, noise GNN.
        """
        cfg, model = self.cfg, self.model
        zero = torch.zeros((), device=seq.device)
        if not (self.cl_trm_on or self.cl_gnn_on):
            return zero, zero
        seq_aug = augment(seq, cfg)
        trm_repr_aug = gnn_repr_aug = None
        if self.cl_trm_on:
            if cfg.use_gradient_opt and cfg.adv_steps > 0:
                optimized_emb = goaa(model, seq, seq_aug, steps=cfg.adv_steps, lr=cfg.adv_lr, eps=cfg.adv_eps)
                trm_repr_aug = model.encode_trm_from_emb(optimized_emb, seq_aug)  # mask + last real item (S1)
            else:
                trm_repr_aug = model.forward_trm(seq_aug)
        if self.cl_gnn_on:
            gnn_repr_aug = model.forward_gnn(seq_aug)

        if "gn" in cfg.da_methods:  # optional gaussian noise
            if trm_repr_aug is not None:
                trm_repr_aug = trm_repr_aug + cfg.noise_ratio * torch.randn_like(trm_repr_aug) * cfg.noise_base
            if gnn_repr_aug is not None:
                gnn_repr_aug = gnn_repr_aug + cfg.noise_ratio * torch.randn_like(gnn_repr_aug) * cfg.noise_base

        cl_trm = self._cl_loss(trm_repr, trm_repr_aug) if self.cl_trm_on else zero
        cl_gnn = self._cl_loss(gnn_repr, gnn_repr_aug) if self.cl_gnn_on else zero
        return cl_trm, cl_gnn

    def train_step(self, seq, tgt, epoch: int, graph=None) -> dict[str, float | bool | None]:
        """graph: precomputed graph of seq from a DataLoader worker (loader_workers > 0), or None."""
        cfg = self.cfg
        self.accum_step += 1
        with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
            seq_repr, trm_repr, gnn_repr = self.model(seq, graph)
            logits = self.model.rec_logits(seq_repr)
            rec_loss = F.cross_entropy(logits, tgt)
            cl_loss_trm, cl_loss_gnn = self.compute_cl_terms(seq, trm_repr, gnn_repr)
            lambda_cl = cl_lambda(epoch, cfg.epochs, base=cfg.cl_weight, warmup=cfg.cl_warmup_epochs,
                                  schedule=cfg.cl_schedule)
            loss = rec_loss + lambda_cl * (cfg.lambda_trm * cl_loss_trm + cfg.lambda_gnn * cl_loss_gnn)
            scaled_loss = loss / cfg.grad_accum_steps

        self.scaler.scale(scaled_loss).backward()
        grad_norm, skipped = None, False
        if self.accum_step % cfg.grad_accum_steps == 0:
            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                       max_norm=cfg.max_grad_norm).item()
            scale_before = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            skipped = self.scaler.get_scale() < scale_before  # inf/NaN grads: step skipped, scale backed off
            self.optimizer.zero_grad(set_to_none=True)
            self.accum_step = 0

        return {"loss": loss.item(), "rec": rec_loss.item(), "cl_trm": cl_loss_trm.item(),
                "cl_gnn": cl_loss_gnn.item(), "lambda_cl": lambda_cl,
                "grad_norm": grad_norm, "skipped": skipped}


def _lr_lambda(cfg: Config):
    def fn(epoch):  # cosine with warmup (cell 16)
        if epoch < cfg.warmup_epochs:
            return (epoch + 1) / max(1, cfg.warmup_epochs)
        t = epoch - cfg.warmup_epochs
        T = max(1, cfg.epochs - cfg.warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * t / T))
    return fn


def _prepare(cfg: Config, data_path: Path, device: torch.device):
    """Load and split the data -> (train_df, val_df, test_df, n_items). Shared by run_training
    and evaluate_checkpoint, so both see the same splits and n_items."""
    df = load_interactions(data_path)
    train_df, val_df, test_df = leave_last_2_split(df)
    return train_df, val_df, test_df, int(df["item_idx"].max() + 1)


def run_training(cfg: Config, data_path: Path, out_dir: Path, device: torch.device) -> EvalResult:
    """= run_paper_training_q1 (cell 16). Writes config.json, metrics.csv, best.pt, test.json,
    per_user_test.csv to out_dir. The test split is evaluated once (S7). test.json has
    saved_epoch, the epoch of the checkpoint in best.pt (F9)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed, cfg.deterministic, cfg.allow_tf32, cfg.cudnn_benchmark)
    cfg.to_json(out_dir / "config.json")

    train_df, val_df, test_df, n_items = _prepare(cfg, data_path, device)
    train_ds = SeqDataset(train_df, cfg.seq_len)
    if len(train_ds) < cfg.batch_size:  # T-6: checked before make_loader (0 samples fails inside it)
        raise ValueError(f"empty training loader: {len(train_ds)} samples < "
                         f"batch_size {cfg.batch_size} (drop_last=True)")
    train_loader = make_loader(train_ds, cfg.batch_size, device, workers=cfg.loader_workers)

    model = SimDCLDualView(n_items=n_items, cfg=cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda(cfg))
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    trainer = Trainer(model, optimizer, scaler, cfg, device)
    early_stopping = EarlyStopping(patience=cfg.patience)
    val_history = pd.concat([train_df, val_df]).reset_index(drop=True)
    best_path = out_dir / "best.pt"
    best_hr = -1.0
    saved_epoch = None  # epoch of the last torch.save to best.pt (F9)
    history = []

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        totals = {"loss": 0.0, "rec": 0.0, "cl_trm": 0.0, "cl_gnn": 0.0}
        lam = 0.0
        skipped_steps, grad_norms = 0, []
        for _, seq, tgt, *graph in train_loader:  # graph present only with loader_workers > 0
            seq = seq.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            out = trainer.train_step(seq, tgt, epoch, graph[0] if graph else None)
            for k in totals:
                totals[k] += out[k]
            lam = out["lambda_cl"]
            skipped_steps += out["skipped"]
            if out["grad_norm"] is not None and math.isfinite(out["grad_norm"]):
                grad_norms.append(out["grad_norm"])
        scheduler.step()

        val = evaluate_fullsort(model, val_df, val_history, cfg, device)
        elapsed = time.time() - t0
        n_batches = len(train_loader)
        row = {
            "epoch": epoch,
            "train_loss": totals["loss"] / n_batches,
            "train_rec_loss": totals["rec"] / n_batches,
            "train_cl_trm": totals["cl_trm"] / n_batches,
            "train_cl_gnn": totals["cl_gnn"] / n_batches,
            **{f"val_hr{k}": val.hr[k] for k in cfg.topks},
            **{f"val_ndcg{k}": val.ndcg[k] for k in cfg.topks},
            "lambda_cl": lam,
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_time": elapsed,
            "max_mem_alloc": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
            "scaler_skipped_steps": skipped_steps,
            "grad_norm_mean": float(np.mean(grad_norms)) if grad_norms else float("nan"),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "metrics.csv", index=False)
        print(f"epoch {epoch}/{cfg.epochs}  loss {row['train_loss']:.4f}  "
              f"val HR@{EARLY_STOP_METRIC_K} {val.hr[EARLY_STOP_METRIC_K]:.4f}  "
              f"NDCG@{EARLY_STOP_METRIC_K} {val.ndcg[EARLY_STOP_METRIC_K]:.4f}  {elapsed:.1f}s")

        score = val.hr[EARLY_STOP_METRIC_K]
        if cfg.early_stopping and early_stopping(score):
            print(f"early stopping at epoch {epoch}")
            break
        if score > best_hr + 1e-8:
            best_hr = score
            torch.save(model.state_dict(), best_path)
            saved_epoch = epoch

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    full_history = pd.concat([train_df, val_df, test_df]).reset_index(drop=True)
    test = evaluate_fullsort(model, test_df, full_history, cfg, device)
    _write_test_outputs(out_dir, test, model, saved_epoch=saved_epoch)
    return test


def _write_test_outputs(out_dir: Path, test: EvalResult, model, **extra) -> None:
    """per_user_test.csv, then test.json (hr, ndcg, n_params = trainable parameters (phase B
    D10), extra keys). test.json is the runner's "finished" marker, so it is written last (code
    review C3)."""
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    test.per_user.to_csv(out_dir / "per_user_test.csv", index=False)
    (out_dir / "test.json").write_text(json.dumps(
        {"hr": {str(k): v for k, v in test.hr.items()},
         "ndcg": {str(k): v for k, v in test.ndcg.items()},
         "n_params": n_params, **extra}, indent=2) + "\n")


def evaluate_checkpoint(cfg: Config, data_path: Path, ckpt: Path, out_dir: Path,
                        device: torch.device) -> EvalResult:
    """D13: re-evaluate a saved best.pt on test with cfg (e.g. exclude_seen=False).

    The checkpoint was selected on val with the training run's cfg, so this is not the same as
    training with cfg. The caller passes the source run's config.json plus overrides, so the
    model shape matches the checkpoint. Writes config.json, test.json (hr, ndcg, n_params; no
    saved_epoch) and per_user_test.csv to out_dir.
    """
    ckpt, out_dir = Path(ckpt), Path(out_dir)
    if not ckpt.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed, cfg.deterministic, cfg.allow_tf32, cfg.cudnn_benchmark)  # same backend flags as training
    cfg.to_json(out_dir / "config.json")
    train_df, val_df, test_df, n_items = _prepare(cfg, data_path, device)
    model = SimDCLDualView(n_items=n_items, cfg=cfg).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    full_history = pd.concat([train_df, val_df, test_df]).reset_index(drop=True)
    test = evaluate_fullsort(model, test_df, full_history, cfg, device)
    _write_test_outputs(out_dir, test, model)
    return test
