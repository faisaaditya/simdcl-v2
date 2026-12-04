"""Experiment configuration (replaces the notebook's globals, cells 3 and 16).

Defaults = Tabel 4.2 of the thesis = notebook cells 3/16 (PLAN D6).
"""

import json
import typing
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path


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

    def to_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n")

    @classmethod
    def from_json(cls, path: Path) -> "Config":
        raw = json.loads(Path(path).read_text())
        _reject_unknown(raw)
        hints = typing.get_type_hints(cls)
        kwargs = {
            k: tuple(v) if typing.get_origin(hints[k]) is tuple else v
            for k, v in raw.items()
        }
        return cls(**kwargs)

    def with_overrides(self, **kw) -> "Config":
        _reject_unknown(kw)
        return replace(self, **kw)


def _reject_unknown(keys) -> None:
    unknown = sorted(set(keys) - {f.name for f in fields(Config)})
    if unknown:
        raise ValueError(f"Unknown Config field(s): {unknown}")
