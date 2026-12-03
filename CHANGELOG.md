# Changelog

Every behavior change gets an entry here (CLAUDE.md rule 5).

## [Unreleased]

### Changed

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
| `deterministic` | false | notebook behavior |

### Fixed
