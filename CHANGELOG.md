# Changelog

Every behavior change gets an entry here (CLAUDE.md rule 5).

IDs: B1–B6 and S1–S7 are the bugs in `SPEC-V2.md` §3–4. "PLAN Dn" and task numbers "Tn"
refer to decisions and tasks in the local phase A plan, which is not part of the repo; each
entry states the decision it relies on.

## [Unreleased]

### Phase E: environment check, single-view CL test, torch session graph (2026-12-12)

Spec: `SPEC-PHASE-E.md`; plan decisions D1–D7 are in the local phase E plan. Golden tests pass
without re-recording, and `wilcoxon.csv` / `metrics_mean_std.csv` are byte-identical to before.

- **E1 `scripts/check_env.py`** (new, read-only): prints Python, torch (with build suffix), CUDA,
  cuDNN, GPU name and compute capability and the package versions, and exits 1 on any difference from
  `EXPECTED`. `EXPECTED` is the source of truth for `docs/ENVIRONMENT.md` and `requirements.txt`, kept
  in sync by tests (D4). `ENVIRONMENT.md` now lists matplotlib and tqdm too.
- **E2 `trm_only` vs `simdcl_single`**: new `analyses` block in `configs/experiments.json` and
  `results/summary/wilcoxon_analyses.csv` from `scripts/summarize.py`, Holm family `<dataset>/analysis`
  separate from Tier 1, untagged runs only (D5). Existing summary tables are unchanged. CL in the
  single-view model lowers NDCG@10 slightly (lfm1b r = 0.106, p = 0.0047; steam r = 0.127,
  p = 9.2e-5; ml-1m p = 0.22).
- **E3 vectorized session graph:** `graph.batch_graph_torch` builds the batch graph in torch on the
  batch's device, bit-identical to `session_graph` (property test with 50,000 sequences, float32
  division table, edge cases; CPU and CUDA, D1). New config key `graph_backend` (`"python"` |
  `"torch"`) selects it through `graph.batch_graph(seq, backend)` (D2). It is ignored for
  `graph_impl = "legacy"` and variants without a GNN (D7), and `collate_with_graph`
  (`loader_workers > 0`) keeps the python version. `scripts/profile_epoch.py` takes `--overrides` and
  `--tag` (D6).
- **Default `graph_backend` is `"torch"`** (separate commit, D3). Measured on ml-1m `dualview_full`,
  two alternating pairs: epoch time −32.4% (ep1) / −32.9% (ep2), same-backend noise ±2.9%; see
  `docs/ENVIRONMENT.md`. Old `config.json` files without the key load with the default, and finished
  Tier 1 and c2 runs are still skipped by the runner (G8, regression tests).
  The migration is one-way: config files written from phase E on include `graph_backend`, and code
  from before phase E rejects them (`Unknown Config field(s)`), so do not run an older checkout against
  a results tree written by this version.
- **E4 docs:** MIT `LICENSE`, README License section and phase E notes, `docs/RESULTS.md` sections 7
  (`trm_only` vs `simdcl_single`) and 8 (torch session graph), RESULTS-NOTES §6, ENVIRONMENT phase E
  measurement.
- **Code review fixes:** `scripts/profile_epoch.py` exits with a usage error before any work when
  `--overrides` is given without `--tag` or when the output profile already exists, so a recorded
  profile (such as the phase B baseline) is never replaced. `experiments.json` `analyses` entries with
  `base == run` or a duplicated pair are rejected (the Holm family size must be exact).
  `collate_with_graph` names `backend="python"` explicitly (no behavior change). Test hardening: the
  CUDA opt-in fails loudly without CUDA, exhaustive small-width bit-identity, comparator length check.
- Tests: 456 passed, 3 CUDA tests skipped unless `SIMDCL_CUDA_TESTS=1`; line coverage 99%.

### Phase C2: branch diagnosis tools (2026-12-09)

Plan decisions D1–D17 are in the local phase C2 plan; how to read the outputs, the spec corrections and
the backlog are in `docs/RESULTS-NOTES.md`. **Default behavior is unchanged**: the golden tests
(`tests/test_golden.py`, the Tier 1 variant goldens and the summarize CSVs) pass without re-recording.

- **Spec corrections** (`SPEC-PHASE-C2.md`): fusion is `relu(combine(cat[z_trm, z_gnn]))`, not a fixed
  0.5/0.5 mix, and `lambda_trm` / `lambda_gnn` are CL loss weights only, so H2 is reworded; spec T3
  (fusion) is dropped from this phase; tier c2 has 18 runs, not 27; baselines are per run, not per tier.
- **New config keys** `graph_impl` and `last_index_impl` (`"fixed"` | `"legacy"`, default `"fixed"`).
  `"legacy"` reproduces the notebook's B1 (session graph without alias) / B4 (`mask.sum − 1` last index,
  in both branches) verbatim from `src/simdcl/legacy.py`; the D14 all-PAD guard is kept.
  `graph_impl = "legacy"` is rejected for variants without a GNN and with `loader_workers > 0`.
  Old `config.json` files without the keys load with the defaults, so finished runs are still skipped
  by the runner (G8, regression test).
  The migration is one-way: config files written from phase C2 on include the two keys, and code from
  before phase C2 rejects them (`Unknown Config field(s)`), so do not run an older checkout against a
  results tree written by this version.
- `configs/base.json` now lists every `Config` field (`loader_workers: 0`, `graph_impl`,
  `last_index_impl` added), guarded by a test. No behavior change: the values are the defaults.
- `SimDCLDualView.fuse(z_trm, z_gnn)` is the single fusion formula, used by `forward`; all last-index
  lookups go through `self._last`. Outputs and `state_dict` are unchanged.
- `evaluate_fullsort(..., repr_fn=None)`: optional representation override; input construction moved to
  `_eval_sequences` with identical behavior.
- **`simdcl.branch_eval` + `scripts/branch_eval.py`:** eval-only scoring of finished `dualview_full` runs
  per mode (`fused`, `zero_gnn`, `zero_trm`, `trm_direct`, `gnn_direct`) plus representation norms,
  cosine, combine weight norms and per-branch contributions → `<results>/summary/branch_eval.csv`.
  Run dirs are only read. `--data` is refused for runs from several datasets; an empty selection exits
  non-zero without overwriting an existing CSV. Before any scoring, every selected run is checked
  (readable `config.json`, `dualview_full`, `topks` = 5/10/20, and without `--data` a known dataset whose
  file exists); problems are listed and nothing is scored. A failure while scoring is re-raised naming
  the run dir and data file; the CSV is written only when every run succeeds (code review EH1, CQ2).
- **Per-run baselines in `summarize`:** a run in `configs/experiments.json` may list `"baselines"`
  (default `["dualview_full"]`); `wilcoxon.csv` then has one row per "baseline vs run". A baseline
  without results in a dataset now skips only its own comparisons (before: the whole dataset was skipped
  when `dualview_full` was missing). Holm families stay (dataset, tier); no new columns. A
  `"baselines"` entry that is not an untagged variant of `experiments.json` raises `ValueError`
  instead of silently dropping its comparisons (code review EH2).
- **Tier c2** (priority 5, 18 runs): `dualview_full__legacy` (both flags legacy; baselines `trm_only`,
  `dualview_full`) and `trm_only__legacy_last` (`last_index_impl = "legacy"`; baseline `trm_only`).
- `profile_epoch` raises `ValueError` for `graph_impl = "legacy"` (it only times `batch_graph`).
- Tests: golden files for the summarize CSVs and for the Tier 1 variants `trm_only`, `gnn_only`,
  `simdcl_single` (recorded from master before `src/` changed; record mode refuses to overwrite).
- **Decision:** `no_cl` 9/9 finished, not significant against `dualview_full` on any dataset; the rest of
  Tier 2a and all of Tier 2b are not run (numbers in `docs/RESULTS-NOTES.md` §6).

### Measurements and decisions (phase B, 2026-12-05)

- **Profiling** (`docs/ENVIRONMENT.md` → Profiling; ml-1m, `dualview_full`, 200 batches, GPU,
  commit `5196075`): % of train step — forward 30.3%, backward + optimizer 19.5%, data loading
  18.2%, graph building 17.6%, GOAA 11.3%, augmentation 3.0%.
- **Optimization decision (D14, developer):** forward is the only segment ≥ 30% (by 0.3 points),
  but it is model compute, not overhead, so **forward is not optimized** (that T11 is cancelled).
  T11 is redefined: build the session graph in the DataLoader `collate_fn` with
  `num_workers > 0` (data loading + graph ≈ 36% of the step, CPU work that can overlap with the
  GPU), with golden test and CPU same-seed validation metrics identical, and kept only if the
  ml-1m `dualview_full` smoke `epoch_time` drops by ≥ 15%; otherwise cancelled with the numbers.
- **GOAA gradient under AMP (manual check 2):** fp16 autocast flushes 3.8–3.9% of the non-PAD
  GOAA gradient elements to zero (0% in fp32), on a fresh model and on the smoke `best.pt`; the
  gradient norm is unchanged to 4–5 digits. Recorded only; no code change in phase B. Phase C
  backlog: run GOAA in fp32 and measure before/after.
- **GPU smoke runs** of the four variants (2 epochs, ml-1m, seed 42, tag `smoke`): finite loss,
  no OOM, 0–3 GradScaler-skipped steps per epoch, peak memory 91–171 MiB; numbers in
  `docs/ENVIRONMENT.md`. No config default changed.
- Tests: 276 passed on CPU after the code review fixes below; `pytest --cov=src` total 98%.
- **T11 result (`loader_workers`, `docs/ENVIRONMENT.md`):** dualview_full ml-1m 2-epoch smoke,
  mean epoch_time 209.6 s (0 workers), 194.2 s (2, **−7.4%**), 218.0 s (4, +4.0%); below the 15%
  threshold, so the default stays 0 and no `defaults` block is added to `configs/experiments.json`.
  The option stays available. Phase C backlog: with `loader_workers > 0` on long runs, watch for a
  fork deadlock (no epoch log line for far longer than the normal epoch_time); fallback
  `loader_workers = 0`. Also phase C backlog: GOAA in fp32 (see the GOAA entry above).

### Changed

- **CL branches with zero static weight are skipped** (phase B PLAN D4). A branch's CL term
  is computed only if `cl_weight · lambda_<branch> > 0` and the model has that branch;
  `augment` runs only if at least one branch is active, GOAA only if the TRM branch is
  active. Inactive terms are logged as 0. The decision uses the static config weights, never
  the per-epoch λ_CL (which is 0 at the last epoch since B5), so the RNG stream does not
  change during a run. The objective is unchanged (the skipped terms were multiplied by 0),
  and the default `dualview_full` keeps the phase A call order and RNG use (golden test
  unchanged). All four variants now train end to end (`trm_only`, `gnn_only`: no augment, no
  GOAA; `simdcl_single`: TRM CL with GOAA only).
  - **RNG note:** configs that zero a weight — `no_cl` (`cl_weight = 0`), `cl_trm_only`,
    `cl_gnn_only` — no longer draw the random numbers of the skipped work (augmentation,
    GOAA, dropout in the skipped view, Gaussian noise of the skipped branch). Same objective,
    but a different random stream than the notebook's runs of the same ablation, so results
    are not bit-comparable with them.

- `cl_lambda` raises `ValueError` for an unknown `schedule` (during and after warm-up)
  instead of silently using `decay` — the same bug class as the B6 silent fallback. Through
  `Config` this could not happen (`cl_schedule` is validated); it protects direct callers.
  Added after the T3 review.

- **T-6** (phase B, `SPEC-PHASE-B.md` §7) — **reverses** the phase A entry "An empty training
  loader no longer crashes" below. `run_training` now raises
  `ValueError("empty training loader: <n> samples < batch_size <b> (drop_last=True)")` when the
  training set has fewer samples than `batch_size`, checked before the `DataLoader` is built.
  Previous behavior: with 0 samples, `make_loader` (`shuffle=True`) already raised torch's
  `ValueError: num_samples should be a positive integer value, but got num_samples=0`; with
  1 … batch_size − 1 samples, `drop_last=True` gave an empty loader and the epoch averages
  divided by `max(1, 0)`, so training ran without a single optimizer step and still wrote
  `best.pt`. The epoch averages now divide by `len(train_loader)` (never 0 after the check).
  Runs with at least `batch_size` training samples are unchanged.

- Port data/graph/model code from the notebook into `src/simdcl` (`config.py`, `data.py`,
  `graph.py`, `models.py`). Notebook globals become a frozen `Config` dataclass passed as a
  parameter; `configs/base.json` = `Config()`. Behavior is unchanged, **bugs included**
  (B1, B4, S3 are fixed in later commits). Model attribute names are kept, so `state_dict`
  keys match the notebook. `load_interactions` returns only `user_idx, item_idx, timestamp`
  and no longer prints; `n_items` is passed by the caller.
- Port contrastive/augment/evaluate/train from the notebook (`contrastive.py`, `augment.py`,
  `evaluate.py`, `train.py`; cells 4, 11–16). Behavior is unchanged, **bugs included**
  (B2, B3, S1, S2, S4 are fixed in later commits). `evaluate_fullsort` additionally returns
  per-user rank / NDCG (`per_user_test.csv`).
- **S5:** Removed `!pip install`, Google Drive autosave, `set_per_process_memory_fraction(0.8)`,
  `torch.cuda.empty_cache()` every 50 batches. TF32/`cudnn.benchmark` are kept as config
  `allow_tf32`/`cudnn_benchmark` (default True = notebook). Each epoch records `epoch_time`
  and `max_mem_alloc`.
- **S6:** Hyperparameter overrides through `globals()` replaced by a frozen `Config` dataclass
  + `configs/base.json`; `config.json` in the output = the config actually used.
- **S7:** Test split evaluated once per run (the notebook evaluated it in
  `run_paper_training_q1` and again in `run_single_experiment`).
- **D7:** AMP autocast is off on CPU (the notebook ran `autocast(device_type=DEVICE.type)`
  unconditionally, i.e. bf16 autocast on CPU). CUDA behavior is unchanged.
- `metrics.csv` no longer has the notebook's `config` column (JSON per row); the config is in
  `config.json` next to it.
- An empty training loader no longer crashes: `lambda_cl` is logged as 0 and the epoch averages
  divide by at least 1 (the notebook raised `NameError` on `lam`).
- tqdm progress bars replaced by one `print` line per epoch (loss, val HR@10/NDCG@10, time);
  evaluation prints nothing.

#### Hyperparameters (`configs/base.json`)

Source: Tabel 4.2 skripsi (checked by the author against the thesis document, 2026-12-03)
= notebook cells 3/16, unless marked "from code (notebook cell 16)" or another cell.

| Field | Value | Source |
|---|---|---|
| `seed` | 42 | Tabel 4.2 = cell 3 |
| `seq_len` | 20 | Tabel 4.2 = cell 3 |
| `d_model` | 64 | Tabel 4.2 = cell 16 |
| `batch_size` | 256 | Tabel 4.2 = cell 3 |
| `epochs` | 30 | Tabel 4.2 = cell 3 |
| optimizer | AdamW | Tabel 4.2 = cell 16 |
| `lr` | 2e-4 | Tabel 4.2 = cell 3 |
| `wd` | 1e-4 | Tabel 4.2 = cell 3 |
| schedule | cosine + warmup, `warmup_epochs` 2 | Tabel 4.2 = cells 3/16 |
| `grad_accum_steps` | 1 | Tabel 4.2 = cell 3 |
| `cl_weight` | 0.1 | Tabel 4.2 = cell 3 |
| `cl_warmup_epochs` | 2 | Tabel 4.2 = cell 3 |
| `tau` | 0.2 | Tabel 4.2 = cell 3 |
| `lambda_trm`, `lambda_gnn` | 0.5, 0.5 | Tabel 4.2 = cell 3 |
| `da_methods` | nd, mask, gn | Tabel 4.2 = cell 3 |
| `nd_rate`, `mask_rate` | 0.1, 0.1 | Tabel 4.2 = cell 16 |
| `noise_base`, `noise_ratio` | 0.1, 0.1 | Tabel 4.2 = cell 3 |
| `use_gradient_opt` | true | Tabel 4.2 = cell 3 |
| `adv_steps`, `adv_lr`, `adv_eps` | 1, 0.1, 0.5 | Tabel 4.2 = cell 3 |
| `adaptive_phi`, `phi_quantile`, `phi` | true, 0.7, 0.85 | Tabel 4.2 = cell 3 |
| `early_stopping`, `patience` | true, 10 (on HR@10) | Tabel 4.2 = cells 3/16 |
| `n_heads` | 4 | from code (notebook cell 16) |
| `n_layers` | 2 | from code (notebook cell 16) |
| `dropout` | 0.1 | from code (notebook cell 16) |
| `gnn_step` | 1 | from code (notebook cell 16) |
| `max_grad_norm` | 1.0 | from code (notebook cell 14, `clip_grad_norm_`) |
| `crop_min` | 0.5 | from code (notebook cell 12 default) |
| `topks`, `eval_batch_users` | (5, 10, 20), 256 | from code (notebook cell 15) |
| `amp`, `allow_tf32`, `cudnn_benchmark` | true, true, true | notebook behavior (PLAN D7/D8) |
| `deterministic` | false | notebook behavior. Only sets the cudnn flags (`cudnn.deterministic`, benchmark off); it does **not** call `torch.use_deterministic_algorithms`, so GPU runs are not bit-reproducible (`gather` backward uses atomics). Not enabled without measurement (rule 2) |
| `pos_quantile` | 0.1 | **not in the thesis** — B3 / PLAN D4; not measured, phase C compares {0, 0.1} (0 = thesis behavior) |
| `exclude_seen` | true | **not a thesis hyperparameter** — S4; true = thesis/notebook evaluation |

### Added

- **`loader_workers`** config field (phase B T11, default 0 = unchanged behavior). With
  `loader_workers > 0` the training DataLoader uses that many worker processes, whose
  `collate_fn` (`data.collate_with_graph`) also builds the session graph of `seq` (CPU tensors
  only; moved to the device in the main process); `forward(seq, graph)` / `train_step(..., graph)`
  then skip `batch_graph` for `seq`. The graph of the augmented view is still built inside the
  train step (augmentation uses the device RNG; moving it would change the numbers), so the
  **upper bound is ≈ 27% of the train step** (data loading 18.2% + half of graph building 17.6%),
  not 36%. `persistent_workers` is False on purpose: persistent workers skip the per-epoch
  `_base_seed` draw from the global torch RNG and shift every later random number (caught by
  `test_optimized_matches_reference_validation_metrics`: epoch 2 `train_loss` differed). With the
  same seed on CPU, `loader_workers` 0 and 2 give identical metrics. Evaluation is unchanged.
  Workers are forked (Linux default); Python warns that forking a multi-threaded process may
  deadlock — none seen in tests. Whether the default changes is decided from GPU numbers.
- Summary: every `smoke_*` tag (e.g. `smoke_lw2`) is excluded like `smoke` unless
  `--include-tags smoke` (D12).

- **Epoch profiler** `scripts/profile_epoch.py` over `src/simdcl/profiling.py` (`SPEC-PHASE-B.md`
  §4): seconds and % of the train step for data loading, graph building (train step only),
  augmentation, GOAA, forward, backward + optimizer, plus one validation pass, written to
  `results/profile/<dataset>_<variant>.json` with config, env and git info; `train.py` is not
  instrumented (wrappers and a GradScaler proxy, restored afterwards). Also the manual check 2
  helper `goaa_grad_check` (GOAA gradient norm and zero fraction with autocast off/on; "on" needs
  CUDA). Results and the optimization decision are recorded after the GPU run.
- GOAA gradient check (manual check 2, amended after T9 review): also reports `zero_frac_nonpad`
  (zero fraction at the non-PAD positions of the augmented view; PAD rows are always zero, S1),
  and `scripts/profile_epoch.py --checkpoint <best.pt>` runs the check on trained weights
  (output `results/profile/<dataset>_<variant>_goaa_<run>.json`). Compare autocast "on" with
  "off": fp32 `zero_frac_nonpad` is not exactly 0 on real data.

- **Summary script** `scripts/summarize.py` over `src/simdcl/stats.py` (`SPEC-PHASE-B.md` §3,
  phase B PLAN D8, D9, D12). Reads every finished run `results/<dataset>/<variant>[__<tag>]/seed<k>/`
  (other layouts — phase A `results/smoke/`, `profile/`, `summary/`, `*.incomplete-*` — are
  ignored) and writes `results/summary/`:
  - `metrics_mean_std.csv`: per (dataset, variant, tag) mean and std (ddof = 1) of every test
    HR/NDCG@k, and `n_seeds`;
  - `wilcoxon.csv`: `dualview_full` (no tag) vs every other (variant, tag) of the same dataset,
    on per-user NDCG@10 averaged over seeds (users inner-joined), `scipy.stats.wilcoxon` with
    `zero_method="pratt"`, two-sided; columns `family, dataset, comparison, stat, p, p_holm,
    n_users, n_nonzero, median_diff, mean_diff, rank_biserial, frac_pos, frac_neg, frac_zero,
    n_seeds_base, n_seeds_other` (the last two added by the code review fix below).
    `rank_biserial` uses the ranks of |diff| over the nonzero diffs only, while p uses pratt
    ranks. All diffs zero → `stat = 0, p = 1, r = 0`.
  - **Holm–Bonferroni per family = (dataset, tier of the comparison run)**, e.g. `ml-1m/1`,
    `ml-1m/2a` (tier from `configs/experiments.json` via `(variant, tag)`; runs in no tier →
    `<dataset>/untiered`). This **amends SPEC §3** ("per dataset"; the SPEC text is updated in
    a later phase B commit): Tier 1 p-values do not change when later tiers finish.
  - **Eval-only runs** (`exclude_seen_false`) are excluded from the Wilcoxon table (same
    checkpoint, different evaluation protocol) but appear in the mean ± std table.
  - `thesis_vs_v2.csv`: long format with `origin ∈ {thesis, v2}`; thesis rows from
    `data/thesis_results.csv` as-is (`thesis_*` names, notes kept), v2 rows named `variant` or
    `variant__tag`. Thesis models are never mapped to v2 variants.
  - Runs tagged `smoke` are excluded unless `--include-tags smoke`. An empty results directory
    gives empty tables (and the thesis rows) instead of an error. No PNG, nothing under `docs/`.

- **Experiment tiers** in `configs/experiments.json` (`SPEC-PHASE-B.md` §6 as amended, phase
  B PLAN D6, D7, D13), each with a `priority`; seeds 42/43/44, datasets steam, lfm1b-tracks,
  ml-1m: Tier `1` = the four variants (36 runs); `2a` = `no_cl`, `no_adaptive_phi`,
  `pos_quantile_0`, `cl_schedule_legacy` (36); `2b` = `cl_trm_only`, `cl_gnn_only` (the
  notebook's renormalized weights, Tabel 4.7), `no_adv`, `no_struct_aug`, `no_noise` (45);
  `3` = `adv_steps_2`, `cl_trm_only_norenorm`, `cl_gnn_only_norenorm` (27 train) and
  `exclude_seen_false` as eval-only on lfm1b-tracks (3). Every `(variant, tag)` belongs to one
  tier. `scripts/run_experiment.py --tier T` runs a tier sequentially (`--tier 2` = 2a then
  2b); `--dry-run` prints one line per run and `tier <t>: <n> runs` per sub-tier (with the
  train/eval-only split when mixed) without training. Eval-only runs need the Tier 1 run of
  the same dataset/seed first. No tier was run in phase B.

- **Experiment runner** `scripts/run_experiment.py` (thin CLI) over `src/simdcl/experiment.py`
  (`SPEC-PHASE-B.md` §2, phase B PLAN D5, D10, D11, D13). One run = (dataset, variant, seed,
  tag, overrides) → `results/<dataset>/<variant>[__<tag>]/seed<k>/` with `config.json`,
  `env.json` (python, platform, WSL flag, torch, CUDA, cuDNN, GPU, driver via `nvidia-smi`,
  `"unknown"` if unavailable), `git.json` (commit, dirty), `metrics.csv`, `test.json`,
  `per_user_test.csv`, `best.pt` and `train.log` (stdout teed to the file and the console), plus
  one row in `results/runs.csv` (`dataset, variant, tag, seed, mode, best_epoch, test_hr5, test_hr10,
  test_hr20, test_ndcg5, test_ndcg10, test_ndcg20, n_params, total_time_s, commit`; `best_epoch` = `saved_epoch`). This closes
  the rule 5 gap noted in `docs/ENVIRONMENT.md` (phase A runs did not record the commit hash).
  - Config = `configs/base.json` → variant preset from `configs/experiments.json` →
    `--overrides` → seed, validated once on the result. `configs/experiments.json` holds the
    dataset paths (resolved against the repo root, never the CWD) and the four presets.
  - Refuses to run on a dirty working tree unless `--allow-dirty` (recorded in `git.json`).
  - Resume: a run with `test.json` is skipped; an existing run dir whose `config.json` differs
    from the requested config is refused (`RuntimeError`, "use --tag"), so ad-hoc overrides can
    never be mistaken for a Tier result; an interrupted run (no `test.json`) is renamed to
    `seed<k>.incomplete-<timestamp>` and restarted. Nothing is deleted, and every path is
    checked to resolve inside `results/` (symlinks included).
  - `mode = "eval_only"` re-evaluates the finished no-tag run of the same dataset/variant/seed
    with `evaluate_checkpoint`, using that run's `config.json` plus the spec's overrides (D13);
    `ValueError` if the source run has no `test.json`.

- **Eval-only re-evaluation** `train.evaluate_checkpoint(cfg, data_path, ckpt, out_dir,
  device)` (phase B PLAN D13): loads a saved `best.pt` and evaluates the test split with
  `cfg`, for the Tier 3 `exclude_seen_false` runs on LFM1b. Writes `config.json`, `test.json`
  (`hr`, `ndcg`, `n_params`; no `saved_epoch`, since nothing is trained) and
  `per_user_test.csv`; a missing checkpoint raises `FileNotFoundError` before anything is
  written. **Caveat:** the checkpoint was selected on val with the training run's config
  (`exclude_seen=true`), so this is **not** equivalent to a full training run with
  `exclude_seen=false`. The caller passes the source run's `config.json` plus overrides, so
  the model shape matches the checkpoint. Data loading and splitting moved into a shared
  `_prepare` helper (no behavior change; golden test unchanged).
- `test.json` gets `saved_epoch`: the epoch of the last `torch.save` to `best.pt` (last strict
  val HR@10 improvement, by more than 1e-8). It can differ from the argmax of `val_hr10` in
  `metrics.csv`: `EarlyStopping` counts an improvement smaller than its `min_delta` (1e-4) as
  no improvement, and if that exhausts the patience, the loop breaks before the save step of
  that epoch, so the best-scoring epoch is logged but not saved.

- **Per-epoch AMP/gradient metrics and parameter count** (`SPEC-PHASE-B.md` §2, PLAN D10).
  `metrics.csv` gets `scaler_skipped_steps` (optimizer steps skipped by `GradScaler` because
  of inf/NaN gradients, detected as a lower scale after `update()`; always 0 on CPU, where the
  scaler is disabled) and `grad_norm_mean` (mean of the finite pre-clipping gradient norms
  returned by `clip_grad_norm_`; NaN if none). `test.json` gets `n_params` (trainable
  parameters). Existing columns and keys are unchanged.

- **Model variants** (`SPEC-PHASE-B.md` §2, phase B PLAN D1). `SimDCLDualView` creates only
  the branches `cfg.variant` uses: `dualview_full` = TRM + GNN + `combine` (unchanged: same
  `state_dict` keys and module creation order, so the same initialization for a given seed;
  golden test unchanged); `trm_only` and `simdcl_single` = `item_emb`, `pos_emb`, `trm`;
  `gnn_only` = `item_emb`, `gnn`. Parameter counts are therefore honest:
  n(full) = n(trm_only) + n(gnn_only) − n(item_emb) + n(combine). `forward` returns
  `(seq_repr, trm_out or None, gnn_out or None)`; with one branch `seq_repr` is that branch's
  output (no `combine` layer). `forward_trm`/`encode_trm_from_emb` and `forward_gnn` raise
  `RuntimeError("variant <v> has no TRM/GNN branch")` when the branch is absent.
  - **Naming caveat:** `trm_only` is **not** canonical SASRec: no causal mask, and the
    cross-entropy loss is applied at the last position only. `simdcl_single` is the same model
    as `trm_only` plus the TRM contrastive term.
  - The thesis baseline numbers (`thesis_SASRec`, `thesis_BERT4Rec`, `thesis_GCSAN` in
    `data/thesis_results.csv`, Tabel 4.12–4.14) come from code that is not in this repo
    (none of these names occurs in `legacy/fullcodeskripso.ipynb`), so they are not
    comparable run-for-run with the v2 variants.

- **Phase B config fields** (`SPEC-PHASE-B.md` §2/§5, phase B PLAN D1–D3), both in
  `configs/base.json`; the defaults reproduce phase A exactly (golden test unchanged):
  - `variant` ∈ `dualview_full` (default), `trm_only`, `gnn_only`, `simdcl_single`. The field
    is validated in `Config` and used by the model and the trainer.
  - `cl_schedule` ∈ `decay` (default, the B5-fixed `base·(1+cos(πx))/2`) and `legacy_rise`
    (the notebook's `base·(1−cos(πx))/2`, rising to `base` at the last epoch; cell 13), to
    measure the B5 effect in phase C. The warm-up is the same for both.
  - `Config.__post_init__` raises `ValueError` for: an unknown `variant` or `cl_schedule`;
    `lambda_gnn ≠ 0` with a variant without GNN (`trm_only`, `simdcl_single`);
    `lambda_trm ≠ 0` with `gnn_only`; `cl_weight ≠ 0` with `trm_only`/`gnn_only`;
    `simdcl_single` with `cl_weight ≤ 0` or `lambda_trm ≤ 0`. `dualview_full` has no
    `cl_weight` rule, so the `no_cl` ablation (`cl_weight = 0`) stays valid. Rationale: the
    saved `config.json` must show the weights the model really used, and `trm_only` vs
    `simdcl_single` must be distinguishable by config, not only by name.
  - `Config.with_overrides` converts JSON lists to tuples for tuple-typed fields
    (`da_methods`, `topks`), as `from_json` already did, so `--overrides`/`experiments.json`
    values compare equal to a reloaded `config.json`.

- `docs/ENVIRONMENT.md`: verified environment and measurements. First GPU smoke run (ml-1m,
  `base.json` with `epochs=2`, commit `93e635f`): train_loss 7.347 → 6.587 (finite),
  epoch_time 241.7 s / 226.3 s (training + validation), `max_mem_alloc` 178.8 MB
  (0.18 of 8 GB), test HR@10 0.2022. Low GPU memory suggests a CPU-side bottleneck; not
  profiled yet (phase B). Manual checks 2–4 from the code review are tracked there.
- **S4** — `Config.exclude_seen` (default `true`, `configs/base.json`). `true` = thesis /
  notebook behavior: full-sort evaluation blocks every item in the user's history `hist[:-1]`,
  so a repeat target (common in LFM1b) can never be hit. `false` blocks nothing extra and is
  meant for reporting LFM1b in phase C. PAD (index 0) stays blocked in both modes through
  `model.rec_logits`. Default results are unchanged.

### Fixed — phase B code review (2026-12-05)

- **Wilcoxon over shared seeds only** (`stats.wilcoxon_table`): each comparison now averages
  per-user NDCG@10 over the seeds present in **both** runs; before, an interrupted tier could
  pair a 3-seed mean with a 1-seed one. `wilcoxon.csv` gains `n_seeds_base` and `n_seeds_other`
  (seeds each run has), so a mismatch is visible.
- **No shared users → NaN** (`stats.paired_wilcoxon`): `stat`, `p` and `rank_biserial` are NaN
  instead of `p = 1` ("no data" is not "no difference"); `holm` leaves NaN p-values as NaN and
  counts only finite p-values in the family size m.
- **`test.json` is written last** (`train._write_test_outputs`): it marks a finished run, so a
  kill between the writes no longer leaves a "finished" run without `per_user_test.csv`;
  `stats.collect` also skips run dirs without `per_user_test.csv` instead of crashing.
- **`train.log` gets stderr and the crash traceback** (`experiment.run_one`): stderr is teed
  like stdout, and an exception's traceback is written to the log (the console still gets it
  from the caller).
- **`profile_epoch` rejects `loader_workers > 0`** with a `ValueError`: it times the in-step
  graph path only and used to profile that path silently for any config.
- **G8 compares the whole `Config`, on purpose** (`experiment.run_one`), including speed-only
  fields such as `loader_workers`: an existing run dir with any other setting is refused; use a
  new `--tag` when a setting changes.
- Tests added for code review findings: shared-user pairing (T1), the exact `batch_size`
  boundary of the T-6 guard (T2), early stopping end to end with `saved_epoch` (T3), a crash
  inside `run_one` (T7), and a SIGALRM guard so a forked-worker deadlock fails the
  `loader_workers=2` test instead of hanging the suite (T9).

### Fixed

- **T-8** (phase B, `SPEC-PHASE-B.md` §7) — `debiased_info_nce` silently ignored `alpha_neg`
  when `alpha_neg2` was missing, and `alpha_pos` without `alpha_pos2` (and vice versa). A
  one-sided pair now raises `ValueError("<name> and <name>2 must be given together")`. Calls
  with both weights of a pair, or neither, are unchanged; `Trainer` always passes both pairs.

- **B6** (found in code review, SPEC amendment 2026-12-04) — under CUDA autocast,
  `avg_sim = (a @ o.t()).mean(1)` is fp16; `torch.quantile` rejects fp16 with `RuntimeError`,
  and `adaptive_phi`'s catch-all `except Exception` silently returned `phi = 0.85`. Every
  CUDA+AMP run, **the thesis notebook included**, therefore used a fixed φ = 0.85 for the
  negative filter (`alpha_neg`); `pos_quantile` filtering was unaffected (`s_pos` stays fp32).
  Measured on the RTX 5060 by the developer (`object_filtering` threshold, same inputs,
  `phi_quantile` 0.7): before (c1d2d3d) under AMP = **0.85** (fallback), before in fp32 =
  0.0028879810, after under AMP = **0.0028848641** (= the fp32 quantile up to fp16 rounding
  of `avg_sim`). On CPU, the test's fp16 input gave 0.85 before vs 0.681 after. CPU tests
  could not see it because AMP is off on CPU (D7). Now `adaptive_phi` casts to float32 before `quantile`, falls
  back to `phi` only for empty input or a non-finite result, and lets other errors propagate.
  **Impact on the thesis:** in the GPU runs, the full model and the `no_adaptive_phi` ablation
  both used φ = 0.85, so their difference in the ablation table (Tabel 4.10) is likely
  run-to-run noise rather than the effect of adaptive φ. **Changes training behavior on GPU;
  effect not measured** (phase C).
- **S3** — `load_interactions` used the python-engine sniffer (`sep=None`) with a
  `delim_whitespace=True` fallback. The sniffer parses the datasets correctly but is slow, and
  the fallback is dead code that raises `TypeError` in pandas 3, so any sniffer failure crashed
  loading. Now `pd.read_csv(path, sep="\t")` (RecBole format, PLAN D11). **Deviation from
  SPEC §4 S3** (`sep=r"\s+"`): that fails on `steam.inter` with
  `ParserError: Expected 11 fields in line 25, saw 13` (fields contain spaces); re-checked
  2026-12-04. Column detection, reindexing and the `debug` subset are unchanged; no filtering
  was added.

  Dataset check (one run of `load_interactions` on the T9 code, 2026-12-04; 3.3 s and 0.9 GB
  peak RSS for all three; yelp not loaded):

  | Dataset | users | items | inter | `user_idx.max()+1` | `item_idx.max()+1` | Tabel 3.1 (user / item / inter) |
  |---|---|---|---|---|---|---|
  | ml-1m | 6040 | 3706 | 1000209 | 6040 | 3707 | 6041 / 3707 / 1000209 |
  | lfm1b-tracks | 5358 | 6629 | 845942 | 5358 | 6630 | 5359 / 6630 / 845942 |
  | steam | 26247 | 9327 | 341270 | 26247 | 9328 | 26248 / 9328 / 341270 |

  Conclusion on the "+1 because of PAD" hypothesis: interactions match exactly. Items:
  **confirmed** — Tabel 3.1 = unique items + 1 = `item_idx.max()+1`, i.e. it counts PAD
  (index 0). Users: Tabel 3.1 is also unique users + 1 for all three datasets, but this loader
  has no PAD user (`user_idx` is 0-based, `user_idx.max()+1` = unique users), so the user +1
  is **not explained by this code**. Likely explanation: RecBole's `[PAD]` convention, which
  reserves id 0 for both the user and the item field (not verified).
- **S2** — `crop` and `reorder` built `items + pad` (right padding), while the rest of the
  pipeline (`last_nonzero`, the TRM padding mask, the session graph) assumes left padding.
  Example: crop of `[0,0,3,4,5]` keeping `[3,4]` gave `[3,4,0,0,0]`, now `[0,0,0,3,4]`. Now
  `pad + items`; probabilities, window and `crop_min` are unchanged. Not in the default
  `da_methods` (`nd, mask, gn`), so default training is unaffected. Interpretation of SPEC §4
  S2 ("semua augmentasi mempertahankan item terbaru di posisi akhir"): tested literally for
  crop/reorder (last position real, items contiguous at the right end); nd/mask may drop the
  last item by design, so for them the test checks only that items are not shifted.
- **S1** — the CL view ignored the padding mask. `goaa` ran `model.trm(x)` without
  `src_key_padding_mask` (its anchor was already masked through `forward_trm`), and
  `Trainer.compute_cl_terms` read the augmented TRM representation as `model.trm(x)[:, -1]`,
  also unmasked, i.e. a PAD position for any row whose last position is PAD (nd/mask holes).
  Both now go through `model.encode_trm_from_emb(emb, seq_aug)`, which applies the mask and
  `last_nonzero` (B4). Example (tiny model, no augmentation, zero-step GOAA, rows
  `[1,2,3,4,0]`, `[0,1,2,3,4]`, `[0,0,5,6,7]`, `[8,9,0,10,0]`): `cl_trm` 1.1157 (before) vs
  0.4404 (after, = loss with the view's masked representation). Changing the PAD embedding no
  longer changes GOAA's output at real positions. **Changes training behavior** (CL term).
- **B5** (found during T2b, SPEC amendment 2026-12-04) — after warm-up, `cl_lambda` used
  `base·(1−cos(πx))/2`, which *rises* from 0 to `base` instead of decaying (thesis §3.11:
  "warm-up dan cosine decay"; Pers. 2-27 uses `(1+cos)/2`). Now `base·(1+cos(πx))/2`,
  x = (epoch−warmup)/(total−warmup); the warm-up, `cl_weight`, `cl_warmup_epochs` and the lr
  scheduler are unchanged. λ_CL with 30 epochs, warm-up 2, base 0.1:

  | epoch | before | after |
  |---|---|---|
  | 2 | 0.10000 | 0.10000 |
  | 3 | 0.00031 | 0.09969 |
  | 4 | 0.00125 | 0.09875 |
  | 10 | 0.01883 | 0.08117 |
  | 16 | 0.05000 | 0.05000 |
  | 29 | 0.09969 | 0.00031 |
  | 30 | 0.10000 | 0.00000 |

  **Changes training behavior; effect not measured** (rule 2). The hypothesis that the old
  schedule explains Steam's best epoch 4 and `no_cl` ≈ baseline (Tabel 4.6) is in the phase C
  backlog.
- **B3** — debiased InfoNCE (AQF). Before: `alpha_pos` was computed but never used, and
  `alpha_neg` also weighted the positive pair (diagonal of `alpha_mat[:B, B:]`), so a
  filtered positive left the denominator and the loss could go negative (B=1 with
  `alpha_neg = [0]`: `log(1e-12) + s⁺/τ ≈ −27.6 + s⁺/τ`, e.g. −30.5). Now (PLAN D4):

  ```
  l_i = -log( e^{s(i,i⁺)/τ} / ( e^{s(i,i⁺)/τ} + Σ_{k≠i, k same view} e^{s(i,k)/τ} + Σ_{k≠i⁺, k other view} α_neg[k]·e^{s(i,k)/τ} ) )
  L   = Σ_i α_pos[i]·l_i / max(1, Σ_i α_pos[i])
  ```

  - the positive pair and the intra-view negatives always stay in the denominator, so
    `l_i ≥ 0`; `alpha_neg` only filters **cross-view** negatives (same threshold as before:
    quantile `phi_quantile` of the average similarity, or `phi` when `adaptive_phi=False`);
  - `alpha_pos[i] = cos(z_i, z̃_i) ≥ quantile(cos(z, z̃), pos_quantile)`: an anchor whose own
    positive is unusually dissimilar is dropped from the mean; always quantile-based, also when
    `adaptive_phi=False` (D9); no active anchor → loss 0 (still differentiable).
  - **New parameter** `pos_quantile = 0.1` (`Config`, `configs/base.json`; not in the
    thesis). With the legacy definition (same threshold), excluding anchors would drop about
    70% of them. `pos_quantile=0.1` drops about 10% of anchors per batch by construction and
    **has not been measured**; the `pos_quantile ∈ {0, 0.1}` comparison (0 = thesis behavior)
    is required in phase C.
- **B2** — `goaa` (GOAA) called `model.eval()` and never restored the mode. Because
  `run_training` calls `model.train()` only at the start of each epoch, every batch after the
  first one in an epoch ran with dropout off. `goaa` now saves `model.training` and restores
  it in a `try/finally`, so the mode is restored also when GOAA raises.
- **B1** — the GNN branch did not use the graph structure: `A` rows were indexed by unique
  node while `hidden` was indexed by sequence position (left-padded), and `A_in` was not
  transposed, so the last item's node never received messages. Example `[0,0,1,2,3]`: the old
  `A[2, :5]` (last item) was all 0, and changing the item before the last (`2 → 7`) left the
  GNN output bit-identical. Now SR-GNN style: `session_graph` returns `(alias, A, nodes)`, the
  GNN propagates over unique-item embeddings (`item_emb(nodes)`), and `alias` maps nodes back
  to positions before `last_nonzero`; `A_in = (uA / colsum).T` (row i = incoming neighbours).
  Differences kept or introduced (PLAN D10):
  - **changed vs. notebook:** a single repeated item (`[0,0,0,5,5]`) now gets a self-loop, as in
    SR-GNN; the notebook returned `A = 0` whenever there was ≤ 1 unique item;
  - **kept from the thesis, differs from SR-GNN:** edge weights are transition counts, not
    binary edges (Pers. 2-15);
  - **kept from the thesis, differs from SR-GNN:** items are linked across PAD holes left by
    nd/mask, because PAD is dropped before building transitions (Pers. 2-31).
- **B4** — `last_nonzero` took index `count(nonzero) − 1`, which is only correct for right
  padding; the data is left-padded, so short or holed sequences read a PAD position.
  Examples: `[0,0,0,7,9]` → position 1 (old) vs 4 (new); `[0,3,0,5,0]` → 1 vs 3. Now the last
  non-PAD position (`argmax(mask · arange(L))`; an all-PAD row → 0). Affects `forward_trm`,
  `forward_gnn` and evaluation for every sequence shorter than `seq_len` or with holes.
- **Augmentation never empties a non-empty sequence (D12)** — `augment` no longer empties a sequence that has items: if nd/mask drop every item,
  the original's last non-PAD item is restored at its position. **Changes training
  behavior:** for a length-1 prefix, the chance of being emptied was 1 − 0.9·0.9 ≈ 19%
  (nd 0.1, then mask 0.1).
- **No NaN / crash for all-PAD rows in the TRM encoder (D14)** — `encode_trm_from_emb` unmasks the last position for all-PAD rows only. Before: NaN
  for such rows in eval + `no_grad` (nested-tensor fast path, torch 2.14.1) and
  `RuntimeError: to_padded_tensor: at least one constituent tensor should have non-zero numel`
  when the whole batch is all-PAD. Rows with items are unaffected (verified bit-identical
  with and without an all-PAD row in the batch, with and without `no_grad`).
