# SimDCL v2: a reproducible re-examination of dual-view contrastive learning for sequential recommendation

This repository rebuilds the model from my thesis, *"Dual View Contrastive Learning dalam Sistem Rekomendasi Sekuensial melalui Penggabungan SASRec dan GNN"* (2026). It then tests whether the thesis's claims hold under a stricter protocol: one shared pipeline for every model, three seeds per configuration, and paired statistical tests per user.

**The short answer is no.** In a single pipeline, a plain bidirectional Transformer branch is the best variant on all three datasets. The dual-view fusion, the contrastive-learning objective and the session graph add nothing measurable. The thesis's reported advantage cannot be reproduced, and the two thesis-era bugs that I restored on purpose do not explain it either.

## Key findings

All numbers are means over seeds 42–44. Statistical tests are Wilcoxon signed-rank tests on per-user NDCG@10 with Holm correction. Full tables are in [docs/RESULTS.md](docs/RESULTS.md).

1. **The dual-view model is worse than its own Transformer branch.** Compared with `trm_only`:
   - On lfm1b-tracks, `dualview_full` scores −7.7% HR@10 and −7.9% NDCG@10 (rank-biserial r = −0.45, p_holm ≈ 2e-31).
   - On ml-1m, it scores −5.1% on both metrics (r = −0.15, p_holm ≈ 5e-8).
   - On Steam, the two are tied (p_holm = 0.66).
2. **Contrastive learning has no measurable effect.** Removing the CL objective (`no_cl`) changes NDCG@10 by |r| ≤ 0.08, which is not significant on any dataset. Branch diagnostics show what CL does do: it pulls the two branch representations together (cosine 0.39–0.67 with CL, about 0 without). That makes the branches redundant without making the model more accurate.
3. **The session graph adds no information.** With the thesis's graph bug restored (B1), the GNN read-out never receives a graph message. That model scores the same as the one with a correct graph on all three datasets.
4. **The thesis-era bugs do not explain the thesis numbers.** Restoring B1 (graph construction) and B4 (last-position read-out under left padding) still leaves the dual-view model well below `trm_only` and below the thesis's reported numbers.
5. **The likeliest explanation is a weak baseline from a different pipeline.** On ml-1m, the thesis's SASRec baseline (HR@10 0.2942) is 11.2% below the Transformer branch trained in this pipeline (0.3272). Under the same pipeline and multiple seeds, the thesis's margin disappears.

## What v2 adds over the thesis code

- **Bug fixes B1–B6** in the original notebook, each with a test that fails before the fix. Examples: the session-graph construction (B1), the last-position read-out under left padding (B4), and an adaptive φ that was effectively inactive under GPU + AMP (B6). See [CHANGELOG.md](CHANGELOG.md).
- **A reproducible experiment runner.** It refuses dirty trees, records `env.json` and `git.json`, skips finished runs, renames interrupted ones, and refuses to reuse a run directory whose config differs.
- **A statistics layer.** It computes mean ± std over seeds, paired Wilcoxon tests per user, Holm correction per (dataset, tier) family, rank-biserial effect sizes and the share of users who gain or lose.
- **Diagnostics.** `branch_eval` evaluates trained checkpoints with one branch removed or used directly, and reports the effective input of each branch to the fusion layer. Optional `legacy` flags reproduce the thesis bugs verbatim from the notebook. A golden test proves the port matches the notebook's own functions.
- **Testing.** 380 tests (99% line coverage at the last full measurement). Golden tests pin the default behaviour of every Tier 1 variant and the summary output, and every phase was checked by an independent code review.

## Repository layout

```
src/simdcl/        model, graph, training, evaluation, statistics, runner, profiling,
                   legacy port (legacy.py), branch diagnostics (branch_eval.py)
scripts/           run_experiment.py, summarize.py, branch_eval.py
configs/           base.json (defaults), experiments.json (variants and tiers)
data/              thesis_results.csv (tables transcribed from the thesis, with known inconsistencies noted)
legacy/            the original thesis notebook (read-only reference)
docs/              RESULTS.md, RESULTS-NOTES.md (working notes), ENVIRONMENT.md
tests/             pytest suite, including golden files
```

## Reproducing the results

```bash
source ~/venvs/ai/bin/activate          # Python 3.12, torch 2.14.1+cu132

pytest -q                               # 380 tests

# one run
python scripts/run_experiment.py --dataset ml-1m --variant trm_only --seed 42 --device cuda

# a whole tier (finished runs are skipped)
python scripts/run_experiment.py --tier 1 --device cuda
python scripts/run_experiment.py --tier c2 --dry-run      # list without training

# summaries and branch diagnostics
python scripts/summarize.py
python scripts/branch_eval.py --runs dualview_full dualview_full__no_cl --device cuda
```

Datasets are not included. The expected locations are configured in `configs/experiments.json`.

Hardware used: an RTX 5060 Laptop GPU (8 GB) and a Ryzen 7 260 under WSL2 (Ubuntu 24.04). Training is CPU-bound: GPU utilisation stays below 30%, and the profiler attributes about 36% of each step to data loading and session-graph construction.

## Lessons learned

- **Single-seed ablations are noise at this effect size.** The thesis's Steam ablations span ±0.0015 HR@10 around the full model, while the seed-to-seed standard deviation here is 0.0002–0.0008. Three seeds and a paired test changed several conclusions.
- **Baselines must come from the same pipeline.** The thesis's largest margins came from comparing against baselines trained elsewhere.
- **Diagnose mechanisms, not just metrics.** Branch removal at inference, branch representation statistics and verbatim bug restoration turned "the model is worse" into specific, falsifiable explanations. One of them (H1, the graph bug) was rejected by data.
- **Reproduction needs tests that fail first.** Golden files, mutation checks and test-first fixes caught a weak test (`contrib_trm ≈ 0`) and two silent-dropping bugs before they reached GPU runs.
- **Experiment hygiene matters.** An accidental double launch and a power loss were both recoverable only because the runner records configs, skips finished runs and refuses mismatched reruns.

## Limitations and future work

- Fixes B2, B3, B5 and B6, AMP settings and the thesis's single seed were not isolated. The remaining gap to the thesis numbers is therefore unexplained.
- `trm_only` is a bidirectional Transformer without a causal mask, not canonical SASRec.
- On Steam, the B4 read-out bug *improved* the Transformer branch slightly (r ≈ 0.10). One hypothesis is that, without a causal mask, the read position acts as a summary token. Pooling or a summary token is worth testing.
- Not run: learned or weighted fusion, frozen-branch probes, and the remaining CL component ablations. The latter were deliberately skipped because CL as a whole showed no effect.
- Precomputing session graphs would remove a large share of the CPU bottleneck.

## Thesis reference

Faisa Aditya Athallah, *Dual View Contrastive Learning dalam Sistem Rekomendasi Sekuensial melalui Penggabungan SASRec dan GNN*, 2026.
