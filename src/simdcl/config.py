"""Experiment configuration (replaces the notebook's globals, cells 3 and 16).

Defaults = Tabel 4.2 of the thesis = notebook cells 3/16 (PLAN D6).
Phase B: `variant` and `cl_schedule` (defaults = phase A), validated in `__post_init__`.
Phase C2: `graph_impl` and `last_index_impl` ("fixed" = v2, "legacy" = notebook B1/B4), same validation.
Phase E: `graph_backend` ("python" = session_graph per row, "torch" = vectorized batch_graph_torch;
bit-identical outputs, speed only). It is ignored, not rejected, when graph_impl="legacy" (the legacy
path always uses legacy_build_session_graph) and for variants without a GNN branch (no graph is
built), so finished runs whose config.json lacks the key keep loading (PLAN D7). The migration is
one-way: config files written from phase E on include graph_backend, and older code rejects them.
"""

import json
import typing
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

VARIANTS = ("dualview_full", "trm_only", "gnn_only", "simdcl_single")
CL_SCHEDULES = ("decay", "legacy_rise")
GRAPH_IMPLS = ("fixed", "legacy")  # phase C2: B1 session graph
LAST_INDEX_IMPLS = ("fixed", "legacy")  # phase C2: B4 last_nonzero
GRAPH_BACKENDS = ("python", "torch")  # phase E: session graph builder, bit-identical outputs
VARIANTS_WITHOUT_GNN = ("trm_only", "simdcl_single")
VARIANTS_WITHOUT_TRM = ("gnn_only",)
VARIANTS_WITHOUT_CL = ("trm_only", "gnn_only")


@dataclass(frozen=True)
class Config:
    seed: int = 42
    seq_len: int = 20
    batch_size: int = 256
    epochs: int = 30
    lr: float = 2e-4
    wd: float = 1e-4
    warmup_epochs: int = 2
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1
    gnn_step: int = 1
    cl_weight: float = 0.1
    cl_warmup_epochs: int = 2
    tau: float = 0.2
    lambda_trm: float = 0.5
    lambda_gnn: float = 0.5
    da_methods: tuple[str, ...] = ("nd", "mask", "gn")
    nd_rate: float = 0.1
    mask_rate: float = 0.1
    crop_min: float = 0.5
    noise_base: float = 0.1
    noise_ratio: float = 0.1
    use_gradient_opt: bool = True
    adv_steps: int = 1
    adv_lr: float = 0.1
    adv_eps: float = 0.5
    phi: float = 0.85
    adaptive_phi: bool = True
    phi_quantile: float = 0.7
    pos_quantile: float = 0.1  # B3 / PLAN D4: not in the thesis, not measured yet
    early_stopping: bool = True
    patience: int = 10
    amp: bool = True
    allow_tf32: bool = True
    cudnn_benchmark: bool = True
    deterministic: bool = False  # cudnn flags only; see train.set_seed (not bit-reproducible on GPU)
    topks: tuple[int, ...] = (5, 10, 20)
    eval_batch_users: int = 256
    exclude_seen: bool = True  # S4: block hist[:-1] in full-sort eval (thesis behavior)
    variant: str = "dualview_full"  # phase B: model variant (PLAN D1/D3)
    cl_schedule: str = "decay"  # phase B: "decay" (B5 fix, default) or "legacy_rise" (notebook)
    loader_workers: int = 0  # phase B T11: > 0 builds the seq graph in DataLoader workers
    graph_impl: str = "fixed"  # phase C2: "legacy" = notebook session graph without alias (B1)
    last_index_impl: str = "fixed"  # phase C2: "legacy" = notebook last_nonzero (B4), both branches
    graph_backend: str = "python"  # phase E: session graph builder, bit-identical outputs (PLAN D3, D7)

    def __post_init__(self):
        _validate(self)

    def to_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n")

    @classmethod
    def from_json(cls, path: Path) -> "Config":
        raw = json.loads(Path(path).read_text())
        _reject_unknown(raw)
        return cls(**_coerce(raw))

    def with_overrides(self, **kw) -> "Config":
        _reject_unknown(kw)
        return replace(self, **_coerce(kw))


def _reject_unknown(keys) -> None:
    unknown = sorted(set(keys) - {f.name for f in fields(Config)})
    if unknown:
        raise ValueError(f"Unknown Config field(s): {unknown}")


def _coerce(raw: dict) -> dict:
    """JSON lists -> tuples for tuple-typed fields (from_json and with_overrides)."""
    hints = typing.get_type_hints(Config)
    return {k: tuple(v) if typing.get_origin(hints[k]) is tuple else v for k, v in raw.items()}


def _validate(cfg: "Config") -> None:
    if cfg.variant not in VARIANTS:
        raise ValueError(f"Unknown variant {cfg.variant!r}; allowed: {VARIANTS}")
    if cfg.cl_schedule not in CL_SCHEDULES:
        raise ValueError(f"Unknown cl_schedule {cfg.cl_schedule!r}; allowed: {CL_SCHEDULES}")
    if cfg.graph_impl not in GRAPH_IMPLS:
        raise ValueError(f"Unknown graph_impl {cfg.graph_impl!r}; allowed: {GRAPH_IMPLS}")
    if cfg.last_index_impl not in LAST_INDEX_IMPLS:
        raise ValueError(f"Unknown last_index_impl {cfg.last_index_impl!r}; allowed: {LAST_INDEX_IMPLS}")
    if cfg.graph_backend not in GRAPH_BACKENDS:
        raise ValueError(f"Unknown graph_backend {cfg.graph_backend!r}; allowed: {GRAPH_BACKENDS}")
    if cfg.loader_workers < 0:
        raise ValueError(f"loader_workers must be >= 0 (got {cfg.loader_workers})")
    if cfg.graph_impl == "legacy" and cfg.loader_workers > 0:
        raise ValueError(f"graph_impl='legacy' needs loader_workers=0: workers build the fixed graph "
                         f"(got loader_workers={cfg.loader_workers})")
    if cfg.graph_impl == "legacy" and cfg.variant in VARIANTS_WITHOUT_GNN:
        raise ValueError(f"variant {cfg.variant} has no GNN branch: graph_impl must be 'fixed' "
                         f"(got {cfg.graph_impl!r})")
    if cfg.variant in VARIANTS_WITHOUT_GNN and cfg.lambda_gnn != 0:
        raise ValueError(f"variant {cfg.variant} has no GNN branch: lambda_gnn must be 0 "
                         f"(got {cfg.lambda_gnn})")
    if cfg.variant in VARIANTS_WITHOUT_TRM and cfg.lambda_trm != 0:
        raise ValueError(f"variant {cfg.variant} has no TRM branch: lambda_trm must be 0 "
                         f"(got {cfg.lambda_trm})")
    if cfg.variant in VARIANTS_WITHOUT_CL and cfg.cl_weight != 0:
        raise ValueError(f"variant {cfg.variant} has no contrastive term: cl_weight must be 0 "
                         f"(got {cfg.cl_weight})")
    if cfg.variant == "simdcl_single" and not (cfg.cl_weight > 0 and cfg.lambda_trm > 0):
        raise ValueError(f"variant simdcl_single needs its TRM contrastive term: cl_weight and "
                         f"lambda_trm must be > 0 (got {cfg.cl_weight}, {cfg.lambda_trm})")
