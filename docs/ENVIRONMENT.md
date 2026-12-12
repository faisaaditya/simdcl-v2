# Environment and measurements

Verified environment (CLAUDE.md, 2026-12-03; re-checked 2026-12-04 and 2026-12-11). Do not reinstall or
upgrade anything (CLAUDE.md rule 1).

`EXPECTED` in `scripts/check_env.py` is the source of truth for the versions below; these tables
are kept in sync by `tests/test_check_env.py`. Run `python scripts/check_env.py` (read-only) to
compare the current environment: exit 0 = everything matches.

## Hardware / system

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB, driver 621.47, compute capability 12.0 |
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
| matplotlib | 3.11.2 |
| tqdm | 4.70.1 |

## Measurements

### Smoke run — ml-1m, 2 epochs, GPU (2026-12-04)

- **Config:** `configs/base.json` with `epochs=2` (only difference; seed 42, batch 256,
  `amp`/`allow_tf32`/`cudnn_benchmark` true, `deterministic` false).
- **Code:** commit `93e635f` (inferred: the run started after that commit and before any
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

### Profiling — ml-1m, `dualview_full`, 200 batches, GPU (phase B, 2026-12-05)

- **Command:** `python scripts/profile_epoch.py --dataset ml-1m --variant dualview_full --batches 200 --device cuda`
  (first step of the sequential chain in `results/phase-b-gpu.log`; no other GPU job running).
- **Code:** commit `5196075` (clean tree, from `results/profile/ml-1m_dualview_full.json`);
  `configs/base.json` defaults, seed 42, epoch 1 learning rate. Driver 621.47.
- **Method:** `time.perf_counter()` with `torch.cuda.synchronize()` at every segment boundary;
  `train.py` not instrumented (wrappers + GradScaler proxy, `src/simdcl/profiling.py`). `graph`
  counts only calls inside train steps (400 = 2 per batch); `forward` excludes graph, augment
  and GOAA.

| Segment | Seconds (200 batches) | % of train step |
|---|---|---|
| data_loading | 3.445 | 18.2% |
| graph (session graph building) | 3.320 | 17.6% |
| augment | 0.573 | 3.0% |
| goaa | 2.134 | 11.3% |
| forward | 5.730 | 30.3% |
| backward_optimizer | 3.679 | 19.5% |
| **train step (sum)** | **18.882** | 100% |
| eval_val (one full-sort validation pass) | 1.964 | — |
| total | 20.852 | — |

Reading the shares: every segment boundary calls `torch.cuda.synchronize()`, so the profiler
serializes CPU and GPU work and the shares are of that serialized time (94 ms per step here),
not of a real step (≈ 54 ms: 209.6 s mean epoch_time minus ~2 s validation over ≈ 3,836 batches
of 256). In a real run graph building and data loading partly overlap with GPU work, which is
why moving them to DataLoader workers saved 7.4% and not the ≈ 27% upper bound (T11 below).

Decision (D14, developer): `forward` is ≥ 30% (by 0.3 points) but is model compute, not overhead,
so it is not optimized. T11 instead targets data_loading + graph (≈ 36% of the step, CPU work
that can overlap with the GPU): graph building in the DataLoader `collate_fn` with
`num_workers > 0`, kept only if the smoke `epoch_time` drops by ≥ 15%. See CHANGELOG.

### Smoke runs phase B — ml-1m, 2 epochs, seed 42, GPU (2026-12-05)

- **Command:** `python scripts/run_experiment.py --dataset ml-1m --variant <v> --seed 42
  --overrides '{"epochs": 2}' --tag smoke --device cuda`, the four variants in sequence after
  profiling (same chain, `results/phase-b-gpu.log`).
- **Code:** commit `5196075`, `dirty: false` (from each run's `git.json`). Output
  `results/ml-1m/<variant>__smoke/seed42/`, not in git; tag `smoke` is excluded from
  `results/summary/` by default (checked: `scripts/summarize.py` → 0 v2 rows).
- No OOM, `train_loss` finite in every epoch of every variant.

| Variant | epoch_time ep1 / ep2 | max_mem_alloc | scaler_skipped_steps ep1 / ep2 | grad_norm_mean ep1 / ep2 | test HR@10 | test NDCG@10 | n_params |
|---|---|---|---|---|---|---|---|
| dualview_full | 206.4 / 214.5 s | 178,811,904 B (170.5 MiB) | 1 / 3 | 1.769 / 2.889 | 0.2023 | 0.1106 | 392,320 |
| trm_only | 53.3 / 47.2 s | 115,835,904 B (110.5 MiB) | 0 / 3 | 0.863 / 1.420 | 0.2200 | 0.1233 | 338,496 |
| gnn_only | 68.6 / 66.7 s | 94,963,712 B (90.6 MiB) | 0 / 0 | 0.331 / 0.424 | 0.0609 | 0.0308 | 282,816 |
| simdcl_single | 106.1 / 106.4 s | 154,803,712 B (147.6 MiB) | 0 / 2 | 0.947 / 1.400 | 0.2379 | 0.1342 | 338,496 |

Notes:
- `epoch_time` includes the validation pass; best epoch = 2 for all four (2 epochs only).
- These are 2-epoch smoke numbers, not results: no comparison between variants is drawn from
  them, and no config default was changed because of them (SPEC §8).
- `dualview_full` matches the phase A smoke run closely (test HR@10 0.2023 vs 0.2022;
  `deterministic` is false, so bitwise equality is not expected). Its epoch is ~10% faster
  than phase A (mean 210.5 s vs 234.0 s); not attributed to a cause (one run each).

### `loader_workers` measurement (phase B T11) — ml-1m, `dualview_full`, 2 epochs, seed 42, GPU (2026-12-05)

- **Command:** `python scripts/run_experiment.py --dataset ml-1m --variant dualview_full --seed 42
  --overrides '{"epochs": 2, "loader_workers": N}' --tag smoke_lwN --device cuda` for N = 0, 2, 4,
  in one sequential chain (`results/phase-b-t11-gpu.log`, no other GPU job).
- **Code:** commit `c686f61`, `dirty: false`. Saving = 1 − mean epoch_time / mean epoch_time (N = 0).

| loader_workers | epoch_time ep1 / ep2 | mean | saving vs 0 | max_mem_alloc | scaler_skipped_steps | val NDCG@10 ep2 | test HR@10 / NDCG@10 |
|---|---|---|---|---|---|---|---|
| 0 (baseline) | 208.3 / 210.9 s | 209.6 s | — | 178,811,904 B | 1 / 2 | 0.1116 | 0.2030 / 0.1108 |
| 2 | 192.5 / 195.8 s | 194.2 s | **7.4%** | 178,811,904 B | 1 / 2 | 0.1125 | 0.2022 / 0.1107 |
| 4 | 229.6 / 206.3 s | 218.0 s | **−4.0%** | 178,811,904 B | 1 / 2 | 0.1118 | 0.2025 / 0.1106 |

Decision: below the 15% threshold → **default stays `loader_workers = 0`**; no `defaults` block in
`configs/experiments.json`. Metrics differ slightly between the three GPU runs because
`deterministic` is false on GPU; on CPU with the same seed 0 and 2 workers are identical
(`test_optimized_matches_reference_validation_metrics`). One run per setting: the 4-worker
epoch 1 (229.6 s) is the slowest epoch measured, so ±10 s run-to-run noise is plausible; the
cause is not investigated.

### Phase E — `graph_backend` python vs torch — ml-1m, `dualview_full`, seed 42, GPU (2026-12-12)

- **Code:** commit `01eee14` (clean tree; `git.json` of every run), before the default flip, so each
  run sets the backend with `--overrides`. Driver 621.47.
- **Chain:** `local-dev/tickets/SIMDCL-V2-E/e3_chain.sh` (local, not in the repo), run with `nohup`
  after checking that no runner (`pgrep`) and no other GPU process (`nvidia-smi`) was active; log in
  `results/phase-e-e3-gpu.log`. Order: CUDA bit-identity tests
  (`SIMDCL_CUDA_TESTS=1 pytest -q tests/test_graph.py -k cuda` → 3 passed, 0 skipped), then for
  python, torch, python, torch:
  - `python scripts/profile_epoch.py --dataset ml-1m --variant dualview_full --batches 200 --device cuda --overrides '{"graph_backend": "<b>"}' --tag e3_<b>_<i>`
  - `python scripts/run_experiment.py --dataset ml-1m --variant dualview_full --seed 42 --overrides '{"epochs": 2, "graph_backend": "<b>"}' --tag smoke_e3_<b>_<i> --device cuda`,
    with `nvidia-smi --query-gpu=utilization.gpu -l 1` sampled during the run.

| Run | epoch_time ep1 (s) | epoch_time ep2 (s) | GPU util. mean | profiler: graph (s / % of step) | peak GPU mem |
|---|---|---|---|---|---|
| python 1 | 188.89 | 185.04 | 19.7% | 2.57 / 21.3% | 171 MiB |
| torch 1 | 126.34 | 125.68 | 28.8% | 0.63 / 7.5% | 171 MiB |
| python 2 | 183.38 | 190.00 | 19.9% | 2.45 / 23.6% | 171 MiB |
| torch 2 | 125.31 | 125.82 | 29.0% | 0.48 / 6.2% | 171 MiB |

Saving `1 − torch/python`: pair 1 33.1% / 32.1%, pair 2 31.7% / 33.8% (ep1 / ep2); mean 32.4% / 32.9%.
Noise floor (same backend): python 1 vs 2 −2.9% / +2.7%, torch 1 vs 2 −0.8% / +0.1%. The profiler
shares are of serialized time (see the phase B profiling note) and are used for composition only;
for that reason no per-step speed-up is derived from them, only the per-epoch one (plan D6).
Validation metrics differ between backends only within the same-backend noise (`deterministic: false`).
Outputs: `results/ml-1m/dualview_full__smoke_e3_*`, `results/profile/ml-1m_dualview_full__e3_*.json`,
`results/profile/e3_gpu_util_*.csv`; the phase B profile file was not overwritten.

### Manual checks after code review (2026-12-04)

| # | Check | Status |
|---|---|---|
| 1 | B6: `object_filtering` threshold under AMP | Done: before B6 AMP 0.85 / fp32 0.0028879810; after B6 AMP 0.0028848641 (see CHANGELOG B6) |
| 2 | GOAA gradient underflow under fp16 autocast (`grad.norm`, zero fraction, AMP on vs off, one batch) | **Done (2026-12-05), underflow found.** `scripts/profile_epoch.py`, ml-1m, first 256 train sequences, one GOAA step. Fresh model: grad_norm off 0.136628 / on 0.136638; zero fraction at non-PAD positions off 0 / on **3.89%**. Smoke `dualview_full` best.pt: grad_norm 0.089081 / 0.089078; non-PAD zeros off 0 / on **3.77%**. All-element zero fraction (incl. PAD rows, always 0 by S1) 24.7% off / 27.5–27.6% on. The norm is unchanged to 4–5 digits, so the lost elements are tiny, but fp16 does flush part of the GOAA gradient to zero. Not fixed in phase B; phase C backlog: run GOAA in fp32, measured before/after |
| 3 | AMP stability: `isfinite(loss)` and no NaN gradients over ~100 AMP steps | Mostly covered (2026-12-05): phase B smoke runs, loss finite for all four variants; `scaler_skipped_steps` (GradScaler steps skipped for inf/NaN gradients) 0–3 per epoch, see the phase B smoke table. Occasional skips are how GradScaler calibrates its scale; a sustained rise in a long run would be the signal to look at |
| 4 | `epoch_time` vs the notebook (B2 keeps dropout on; ~30–45% slower TRM branch on CPU) | **Pending** — needs a notebook timing on the same machine |
