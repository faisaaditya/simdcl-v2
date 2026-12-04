# Environment and measurements

Verified environment (CLAUDE.md, 2026-12-03; re-checked 2026-12-04). Do not reinstall or
upgrade anything (CLAUDE.md rule 1).

## Hardware / system

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB, driver 621.47 |
| Host | Windows 11, 16 GB RAM |
| Linux | Ubuntu 24.04 on WSL 2 (kernel 6.18.58.1-microsoft-standard-WSL2) |

## Software (`~/venvs/ai`)

| Package | Version |
|---|---|
| Python | 3.12.3 |
| torch | 2.14.1+cu132 (CUDA 13.2, cuDNN 92400) |
| numpy | 2.5.4 |
| pandas | 3.1.1 |
| scipy | 1.18.1 |
| pytest / pytest-cov | 9.2.0 / 7.1.0 |

## Measurements

### Smoke run — ml-1m, 2 epochs, GPU (2026-12-04)

- **Config:** `configs/base.json` with `epochs=2` (only difference; seed 42, batch 256,
  `amp`/`allow_tf32`/`cudnn_benchmark` true, `deterministic` false).
- **Code:** commit `155c383` (inferred: the run started after that commit and before any
  later one; the phase A code does not record the commit hash yet, the phase B runner will).
- **Output:** `results/smoke/ml-1m/` (`metrics.csv`, `test.json`, `config.json`), not in git.

| Epoch | train_loss | val HR@10 | val NDCG@10 | λ_CL | epoch_time | max_mem_alloc |
|---|---|---|---|---|---|---|
| 1 | 7.347 | 0.1177 | 0.0625 | 0.05 | 241.7 s | 178,815,488 B (178.8 MB = 170.5 MiB) |
| 2 | 6.587 | 0.2111 | 0.1114 | 0.10 | 226.3 s | 178,815,488 B |

Test after 2 epochs: HR@10 0.2022, NDCG@10 0.1105.

Notes:
- `epoch_time` covers training **and** the validation full-sort evaluation of that epoch.
- `max_mem_alloc` is `torch.cuda.max_memory_allocated` in bytes, reset at the start of each
  epoch; it includes the validation peak. 0.18 GB of 8 GB: GPU memory is not the limit, which
  points to the bottleneck being on the CPU side (per-batch graph building in Python, GOAA,
  evaluation loop). **Not profiled yet** — see the phase B backlog (profiling one epoch).
- Loss is finite and decreasing; no OOM.

### Manual checks after code review (2026-12-04)

| # | Check | Status |
|---|---|---|
| 1 | B6: `object_filtering` threshold under AMP | Done: before B6 AMP 0.85 / fp32 0.0028879810; after B6 AMP 0.0028848641 (see CHANGELOG B6) |
| 2 | GOAA gradient underflow under fp16 autocast (`grad.norm`, zero fraction, AMP on vs off, one batch) | **Pending** — no result recorded yet |
| 3 | AMP stability: `isfinite(loss)` and no NaN gradients over ~100 AMP steps | Partly covered: smoke loss finite over 2 epochs; gradient NaN check pending |
| 4 | `epoch_time` vs the notebook (B2 keeps dropout on; ~30–45% slower TRM branch on CPU) | **Pending** — needs a notebook timing on the same machine |
