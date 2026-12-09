"""Per-segment epoch profiler and GOAA gradient check (phase B PLAN T9, SPEC §4).

train.py is not instrumented: the profiler wraps simdcl.models.batch_graph, simdcl.train.augment
and simdcl.train.goaa, and passes the Trainer a proxy GradScaler, then restores everything.
"""

import time
from contextlib import ExitStack, contextmanager

import pandas as pd
import torch
import torch.nn.functional as F

import simdcl.models
import simdcl.train
from simdcl.augment import augment
from simdcl.config import Config
from simdcl.data import SeqDataset, make_loader
from simdcl.evaluate import evaluate_fullsort
from simdcl.models import SimDCLDualView
from simdcl.train import Trainer, _lr_lambda, _prepare, set_seed

PROFILE_EPOCH = 1


@contextmanager
def _patched(module, name, wrapper_factory):
    original = getattr(module, name)
    setattr(module, name, wrapper_factory(original))
    try:
        yield
    finally:
        setattr(module, name, original)


class _ScalerProxy:
    """Delegates to the real GradScaler and records when scale() is called (start of backward)."""

    def __init__(self, scaler, clock, state):
        self._scaler, self._clock, self._state = scaler, clock, state

    def scale(self, outputs):
        self._state["scale_at"] = self._clock()
        return self._scaler.scale(outputs)

    def __getattr__(self, name):
        return getattr(self._scaler, name)


def profile_epoch(cfg: Config, data_path, device: torch.device, n_batches: int) -> dict[str, float]:
    """Train n_batches steps of epoch 1 and evaluate val once; seconds per segment.

    data_loading = time in next(loader) + host-to-device copy; graph / augment / goaa = time in
    those functions inside train steps only (graph_calls counts them; batch_graph calls during
    validation belong to eval_val); forward = step start to scaler.scale() minus graph, augment
    and goaa; backward_optimizer = scaler.scale() to the end of train_step; eval_val = one full-sort
    validation pass; total = wall time from the first batch to the end of eval_val.
    torch.cuda.synchronize() at every boundary on CUDA, so the shares are of serialized time
    (the real step is shorter; see docs/ENVIRONMENT.md → Profiling). Only loader_workers = 0
    (graph built in the step) is profiled; other values raise ValueError (code review Q1).
    graph_impl must be 'fixed': the legacy graph path bypasses batch_graph (phase C2 PLAN D16).
    """
    if cfg.loader_workers:
        raise ValueError(f"profile_epoch times loader_workers=0 only (the in-step graph path); "
                         f"got loader_workers={cfg.loader_workers}")
    if cfg.graph_impl != "fixed":
        raise ValueError(f"profile_epoch times the batch_graph path only (graph_impl='fixed'); "
                         f"got graph_impl={cfg.graph_impl!r} (phase C2 PLAN D16)")

    def clock():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    set_seed(cfg.seed, cfg.deterministic, cfg.allow_tf32, cfg.cudnn_benchmark)
    train_df, val_df, _, n_items = _prepare(cfg, data_path, device)
    loader = make_loader(SeqDataset(train_df, cfg.seq_len), cfg.batch_size, device)
    model = SimDCLDualView(n_items=n_items, cfg=cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda(cfg))  # same lr as epoch 1
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.amp and device.type == "cuda")
    state = {"in_step": False, "graph_calls": 0, "scale_at": None}
    seg = dict.fromkeys(("data_loading", "graph", "augment", "goaa", "forward", "backward_optimizer",
                         "eval_val"), 0.0)
    trainer = Trainer(model, optimizer, _ScalerProxy(scaler, clock, state), cfg, device)

    def timed(name):
        def factory(original):
            def wrapper(*args, **kwargs):
                if not state["in_step"]:
                    return original(*args, **kwargs)
                if name == "graph":
                    state["graph_calls"] += 1
                t0 = clock()
                try:
                    return original(*args, **kwargs)
                finally:
                    seg[name] += clock() - t0
            return wrapper
        return factory

    with ExitStack() as stack:
        stack.enter_context(_patched(simdcl.models, "batch_graph", timed("graph")))
        stack.enter_context(_patched(simdcl.train, "augment", timed("augment")))
        stack.enter_context(_patched(simdcl.train, "goaa", timed("goaa")))
        model.train()
        steps = 0
        t_begin = clock()
        batches = iter(loader)
        while steps < n_batches:
            t0 = clock()
            batch = next(batches, None)
            if batch is None:
                break
            _, seq, tgt = batch
            seq, tgt = seq.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
            seg["data_loading"] += clock() - t0
            inner_before = seg["graph"] + seg["augment"] + seg["goaa"]
            state["in_step"] = True
            t_start = clock()
            try:
                trainer.train_step(seq, tgt, PROFILE_EPOCH)
            finally:
                state["in_step"] = False
            t_end = clock()
            inner = seg["graph"] + seg["augment"] + seg["goaa"] - inner_before
            seg["forward"] += (state["scale_at"] - t_start) - inner
            seg["backward_optimizer"] += t_end - state["scale_at"]
            steps += 1
        t0 = clock()
        val_history = pd.concat([train_df, val_df]).reset_index(drop=True)
        evaluate_fullsort(model, val_df, val_history, cfg, device)
        seg["eval_val"] = clock() - t0
        total = clock() - t_begin
    return {**seg, "total": total, "n_batches": steps, "graph_calls": state["graph_calls"]}


def goaa_grad_check(model, seq: torch.Tensor, cfg: Config, device: torch.device) -> dict:
    """Manual check 2: one GOAA gradient (same lines as contrastive.goaa) on one augmented view,
    with autocast off ("off", fp32) and on ("on", CUDA fp16; None on CPU). Reports grad_norm and
    zero_frac = (grad == 0).float().mean() over all elements, and zero_frac_nonpad over the
    non-PAD positions of the augmented view only: PAD positions have zero gradient by design (S1),
    so fp16 underflow shows up as zero_frac_nonpad > 0 under "on"."""
    was_training = model.training
    model.eval()
    try:
        seq = seq.to(device)
        seq_aug = augment(seq, cfg)
        out = {"off": _goaa_grad(model, seq, seq_aug, autocast=False), "on": None}
        if device.type == "cuda":
            out["on"] = _goaa_grad(model, seq, seq_aug, autocast=True)
        return out
    finally:
        model.train(was_training)


def _goaa_grad(model, seq, seq_aug, autocast: bool) -> dict:
    with torch.autocast(device_type=seq.device.type, dtype=torch.float16, enabled=autocast):
        with torch.no_grad():
            original_repr = model.forward_trm(seq)
        optimized = model.item_emb(seq_aug).detach().clone().requires_grad_(True)
        opt_repr = model.encode_trm_from_emb(optimized, seq_aug)
        loss = -F.cosine_similarity(original_repr, opt_repr, dim=1).mean()
    grad = torch.autograd.grad(loss, optimized)[0]
    nonpad = grad[seq_aug != 0]  # [n_real, D]: PAD positions have zero gradient by design (S1)
    return {"grad_norm": grad.float().norm().item(), "zero_frac": (grad == 0).float().mean().item(),
            "zero_frac_nonpad": (nonpad == 0).float().mean().item() if nonpad.numel() else float("nan")}


def goaa_check_run(cfg: Config, data_path, device: torch.device, ckpt=None) -> dict:
    """goaa_grad_check on the first cfg.batch_size training samples (loader order not shuffled),
    for a freshly initialized model (ckpt=None) or the weights in ckpt (e.g. a smoke best.pt).
    The augmentation is seeded with cfg.seed, so both use the same view."""
    set_seed(cfg.seed, cfg.deterministic, cfg.allow_tf32, cfg.cudnn_benchmark)
    train_df, _, _, n_items = _prepare(cfg, data_path, device)
    model = SimDCLDualView(n_items=n_items, cfg=cfg).to(device)
    if ckpt is not None:
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    ds = SeqDataset(train_df, cfg.seq_len)
    seq = torch.stack([ds[i][1] for i in range(min(cfg.batch_size, len(ds)))])
    set_seed(cfg.seed, cfg.deterministic, cfg.allow_tf32, cfg.cudnn_benchmark)
    return goaa_grad_check(model, seq, cfg, device)
