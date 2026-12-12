# Results

All runs use the same pipeline. Data is split leave-last-2-out with left padding to length 20. Metrics are full-sort HR@K and NDCG@K over all items, with seen items excluded. Each configuration is run with seeds 42, 43 and 44, and the tables report mean ± standard deviation over those seeds.

Statistics are paired Wilcoxon signed-rank tests on per-user NDCG@10, averaged over the seeds that both runs share. `zero_method="pratt"` is used, Holm correction is applied per (dataset, tier) family, and effect sizes are rank-biserial r. The single-view CL test in section 7 is a separate family per dataset (`<dataset>/analysis`), so it does not change any Tier 1 p_holm. Sources: `results/summary/metrics_mean_std.csv`, `wilcoxon.csv`, `wilcoxon_analyses.csv` and `branch_eval.csv`.

Variants:

| Variant | Encoder(s) | CL objective |
|---|---|---|
| `trm_only` | bidirectional Transformer (no causal mask; not canonical SASRec) | no |
| `gnn_only` | SR-GNN session graph | no |
| `simdcl_single` | Transformer | yes (single view) |
| `dualview_full` | Transformer + GNN, fused by `relu(Linear(cat[z_trm, z_gnn]))` | yes (dual view) |

## 1. Tier 1: main comparison (HR@10 / NDCG@10)

| Variant | lfm1b-tracks | ml-1m | steam |
|---|---|---|---|
| trm_only | **0.3542 ± 0.0024 / 0.2794 ± 0.0016** | **0.3272 ± 0.0023 / 0.1929 ± 0.0015** | **0.1244 ± 0.0002** / 0.0615 ± 0.0006 |
| simdcl_single | 0.3531 ± 0.0022 / 0.2767 ± 0.0004 | 0.3269 ± 0.0024 / 0.1913 ± 0.0010 | 0.1190 ± 0.0008 / 0.0591 ± 0.0005 |
| dualview_full | 0.3267 ± 0.0033 / 0.2574 ± 0.0025 | 0.3106 ± 0.0033 / 0.1831 ± 0.0019 | 0.1222 ± 0.0007 / **0.0616 ± 0.0006** |
| gnn_only | 0.2623 ± 0.0022 / 0.1982 ± 0.0036 | 0.2303 ± 0.0003 / 0.1331 ± 0.0009 | 0.1182 ± 0.0005 / 0.0588 ± 0.0003 |

Relative to `trm_only`, `dualview_full` scores:
- lfm1b-tracks: −7.7% HR@10, −7.9% NDCG@10
- ml-1m: −5.1% HR@10, −5.1% NDCG@10
- steam: −1.8% HR@10, +0.1% NDCG@10

Wilcoxon tests for `dualview_full` against each other variant:

| Dataset | vs trm_only | vs simdcl_single | vs gnn_only |
|---|---|---|---|
| lfm1b-tracks | worse, r = −0.45, p_holm ≈ 1.8e-31 | worse, r = −0.40, p_holm ≈ 2.7e-27 | better, r = 0.57, p_holm ≈ 3.0e-81 |
| ml-1m | worse, r = −0.15, p_holm ≈ 5.3e-8 | worse, r = −0.12, p_holm ≈ 9.7e-4 | better, r = 0.41, p_holm ≈ 1.7e-62 |
| steam | n.s., p_holm = 0.66 | better, r = 0.12, p_holm ≈ 2.9e-7 | better, r = 0.06, p_holm ≈ 1.4e-4 |

**Convergence.** On lfm1b and ml-1m, most runs reach their best validation epoch between epochs 16 and 30. On Steam, the Transformer variants peak at epochs 3–5 and `gnn_only` at epochs 17–27.

## 2. Contrastive learning: `dualview_full` vs `dualview_full__no_cl`

| Dataset | with CL | without CL | Wilcoxon |
|---|---|---|---|
| lfm1b-tracks | 0.3267 / 0.2574 | 0.3304 ± 0.0031 / 0.2602 ± 0.0024 | p = 0.078, r = −0.08 |
| ml-1m | 0.3106 / 0.1831 | 0.3108 ± 0.0031 / 0.1837 ± 0.0007 | p = 0.70, r = −0.01 |
| steam | 0.1222 / 0.0616 | 0.1253 ± 0.0012 / 0.0630 ± 0.0011 | p = 0.23, r = −0.06 |

None of the differences is significant, and the version without CL is slightly better on every dataset. Even without CL, the dual-view model stays below `trm_only` on lfm1b (−6.7% HR@10) and ml-1m (−5.0%). Because of this result, the remaining CL component ablations (Tier 2a/2b) were not run.

## 3. Branch diagnostics (`branch_eval`, eval-only on the checkpoints above)

The table shows the NDCG@10 drop when one branch input to the fusion layer is set to zero. It also shows the cosine similarity between the two branch representations and the GNN's share of the effective fusion input, ‖W_gnn·z_gnn‖ / (‖W_trm·z_trm‖ + ‖W_gnn·z_gnn‖).

| Dataset | CL | without GNN | without TRM | cos(z_trm, z_gnn) | GNN input share |
|---|---|---|---|---|---|
| lfm1b | yes | −1.5% | −13% | 0.63 | 22% |
| lfm1b | no | −18% | −94% | ≈ 0 | 53% |
| ml-1m | yes | −6% | −55% | 0.39 | 20% |
| ml-1m | no | −14% | −85% | ≈ 0 | 28% |
| steam | yes | −0.1% | −31% | 0.67 | 1% |
| steam | no | +0.7% | −23% | ≈ 0 | 16% |

How to read this table:
- Zeroing a branch feeds the fusion layer an input it never saw during training. A drop therefore measures how much the model depends on that branch, not how good the remaining branch is on its own.
- The input share measures magnitude, not usefulness.
- With CL, the two branches align and become largely redundant.
- Without CL, the model relies on both branches, yet it is still worse than `trm_only`.
- On Steam, the GNN is effectively ignored.

## 4. Restoring the v1 bugs (tier c2)

`legacy` reproduces bug B1 (session-graph construction) and bug B4 (last-position read-out under left padding) verbatim from the original v1 notebook. Under B1, the GNN read-out never receives a graph message.

| Variant | lfm1b-tracks | ml-1m | steam |
|---|---|---|---|
| trm_only | 0.3542 / 0.2794 | 0.3272 / 0.1929 | 0.1244 / 0.0615 |
| trm_only__legacy_last | 0.3558 ± 0.0017 / 0.2790 ± 0.0012 | 0.3274 ± 0.0020 / 0.1910 ± 0.0018 | 0.1251 ± 0.0015 / 0.0633 ± 0.0013 |
| dualview_full | 0.3267 / 0.2574 | 0.3106 / 0.1831 | 0.1222 / 0.0616 |
| dualview_full__legacy | 0.3304 ± 0.0023 / 0.2595 ± 0.0027 | 0.3062 ± 0.0009 / 0.1787 ± 0.0010 | 0.1226 ± 0.0014 / 0.0615 ± 0.0011 |

Wilcoxon tests (NDCG@10, Holm per dataset/c2):
- **`dualview_full__legacy` vs `trm_only`:** worse on lfm1b (r = 0.39, p_holm ≈ 3e-25) and on ml-1m (r = 0.19, p_holm ≈ 4e-12); tied on steam (p_holm = 0.66).
- **`dualview_full__legacy` vs `dualview_full`:** not significant on any dataset (p_holm = 0.51, 0.098 and 0.66).
- **`trm_only__legacy_last` vs `trm_only`:** not significant on lfm1b (p_holm = 0.56) or ml-1m (p_holm = 0.098); better on steam (r = 0.10, p_holm ≈ 5e-5).

Here r is computed as baseline minus run, so a positive r means the legacy run is worse.

**Hypothesis H1 is rejected.** H1 held that the v1 model behaved like a Transformer because its GNN branch was effectively disabled by bugs. Restoring the bugs does not bring the dual-view model back to Transformer level, and a graph-blind GNN performs the same as one with a correct graph.

## 5. v1 reported results vs v2 (HR@10 / NDCG@10)

| | lfm1b-tracks | ml-1m | steam |
|---|---|---|---|
| v1: dual-view model (1 run) | 0.3561 / 0.2791 | 0.3248 / 0.1861 | 0.1316 / 0.0681 |
| v1: SimDCL | 0.3272 / 0.2424 | 0.3210 / 0.1813 | 0.1434 / 0.0751 |
| v1: SASRec | (copied from ML-1M; invalid) | 0.2942 / 0.1670 | 0.1356 / 0.0696 |
| v1: GCSAN | 0.2968 / 0.2105 | 0.2750 / 0.1599 | 0.1296 / 0.0669 |
| v1: BERT4Rec | 0.2419 / 0.1133 | 0.1280 / 0.0593 | 0.1173 / 0.0582 |
| v2: trm_only | 0.3542 / 0.2794 | 0.3272 / 0.1929 | 0.1244 / 0.0615 |
| v2: dualview_full | 0.3267 / 0.2574 | 0.3106 / 0.1831 | 0.1222 / 0.0616 |

Three observations:
- On ml-1m, the v2 Transformer branch is +11.2% HR@10 and +15.5% NDCG@10 above the v1 SASRec baseline.
- v1's dual-view numbers on lfm1b are almost identical to v2's `trm_only`.
- The v2 `dualview_full` is −8.2% / −7.8% below v1's dual-view model on lfm1b and −4.4% / −1.6% below it on ml-1m.

Known inconsistencies in the v1 tables, such as the SASRec LFM row duplicated from ML-1M, are recorded alongside the transcribed results in `data/`.

## 6. Not isolated

The remaining gap between v2 `dualview_full` and v1's dual-view model is not explained. These factors were not isolated:
- the other fixes (B2, B3, B5, B6)
- AMP and GOAA numerical behaviour
- v1's single seed
- possible differences in the v1 runs' configuration

Further experiments were deliberately not run: learned or weighted fusion, frozen-branch probes, and the remaining CL ablations. See `docs/RESULTS-NOTES.md` (Backlog).

## 7. Contrastive learning in the single-view model: `trm_only` vs `simdcl_single`

Source: `results/summary/wilcoxon_analyses.csv`. Each dataset has its own Holm family `<dataset>/analysis` with one comparison, so p = p_holm. `mean_diff` is `trm_only` − `simdcl_single` in per-user NDCG@10, and r > 0 means `trm_only` is higher.

| Dataset | p = p_holm | rank-biserial r | mean_diff | users better with `trm_only` / with `simdcl_single` |
|---|---|---|---|---|
| lfm1b-tracks | 0.0047 | 0.106 | +0.0027 | 11.4% / 9.7% |
| ml-1m | 0.22 | 0.034 | +0.0015 | 17.5% / 16.6% |
| steam | 9.2e-5 | 0.127 | +0.0024 | 6.9% / 6.1% |

In the single-view Transformer, CL slightly lowers NDCG@10. The difference is significant on lfm1b-tracks and Steam and not on ml-1m, and the effect is small in all three. This adds a nuance to section 2: CL does not help in either architecture.

## 8. Performance: vectorized session graph (phase E)

`graph.batch_graph_torch` builds the SR-GNN session graph for a whole batch in torch. Its output is bit-identical to the python `session_graph`:
- a property test on 50,000 random sequences, an exhaustive float32 division table and edge cases, on CPU and on CUDA, plus one chunk under autocast;
- also on CUDA with `torch.use_deterministic_algorithms(True)`;
- the golden tests pass with the torch backend without re-recording.

Measured on the RTX 5060 Laptop GPU at commit `e5fe658`, on ml-1m `dualview_full`, seed 42, as 2-epoch smoke runs. The runs alternated python, torch, python, torch, with no other GPU job running.

| Run | epoch 1 (s) | epoch 2 (s) | mean GPU utilisation |
|---|---|---|---|
| python 1 | 188.89 | 185.04 | 19.7% |
| torch 1 | 126.34 | 125.68 | 28.8% |
| python 2 | 183.38 | 190.00 | 19.9% |
| torch 2 | 125.31 | 125.82 | 29.0% |

- Epoch time falls by 32.4% (epoch 1) and 32.9% (epoch 2), averaged over the two pairs. Per pair: 33.1% / 32.1% and 31.7% / 33.8%.
- Run-to-run noise with the same backend: python 1 vs python 2 ±2.9%, torch 1 vs torch 2 ≈ 0.8% (−0.82% / +0.11%).
- Profiler (200 batches, composition only): session-graph construction takes 21–24% of a step with python and 6–8% with torch. Peak GPU memory is unchanged (171 MiB).
- No per-step speed-up is reported, only per epoch. The profiler synchronises the GPU at every segment boundary, so its step times are serialised CPU + GPU time, not the time of a real step; epoch time is the end-to-end measurement (phase E plan D6).
- Validation and test metrics differ between the backends by the same order as two runs with the same backend: val NDCG@10 at epoch 2 differs by at most 4.46e-4 within a backend and at most 4.71e-4 across backends. `deterministic` is off in `configs/base.json`, so GPU runs are not bit-reproducible even with the same backend.
- The speed-up applies fully when the graph is built in the model's forward pass (`loader_workers = 0`, the setting of every reported run). With `loader_workers > 0` the speed-up applies only partly: the main batch's graph is built by the DataLoader with the python version, while the augmented view and evaluation still use torch.

`graph_backend` defaults to `"torch"`. Runs finished before phase E were built with the python version. Their `config.json` has no `graph_backend` key and now reads as `"torch"`, which changes nothing because the two graphs are identical.
