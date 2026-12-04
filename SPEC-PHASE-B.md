# SPEC — SimDCL-Parallel Dual-View v2 · Fase B

Fase B membuat repo **siap menjalankan eksperimen**: baseline, runner, statistik, profiling, dan sisa backlog fase A.
Fase B **tidak** menjalankan matriks eksperimen (itu fase C) dan tidak menulis README hasil (fase D).

Prasyarat: tag `phase-a` di `master` (145 tes hijau). Kerjakan di branch baru `feat/SIMDCL-V2/phase-b` dari `master`.
Prinsip kerja di `CLAUDE.md` (aturan 1–5) tetap berlaku penuh.

---

## 1. Varian model (baseline)

Semua varian memakai **pipeline training, data, evaluasi, dan Config yang sama** dengan `dualview_full`, supaya perbedaan hasil hanya berasal dari arsitektur/objective.
Varian dipilih lewat field config baru `variant`.

| `variant` | Encoder | Contrastive learning | Catatan |
|---|---|---|---|
| `dualview_full` | Transformer + GNN + fusion | dua cabang (CL trm + CL gnn) | model usulan (default, = fase A) |
| `trm_only` | Transformer saja | tidak ada | pembanding "temporal saja" |
| `gnn_only` | SR-GNN (B1 sudah benar) saja | tidak ada | pembanding "struktural saja" |
| `simdcl_single` | Transformer saja | debiased CL satu cabang (AQF + GOAA + noise) | pembanding SimDCL single-view |

Kejujuran penamaan:
- `trm_only` **bukan SASRec kanonik**: encoder-nya tidak memakai causal mask dan loss-nya cross-entropy di posisi terakhir, bukan loss per posisi. Tulis ini di docstring dan CHANGELOG. SASRec kanonik (causal mask, loss per posisi) boleh ditambahkan sebagai varian opsional `sasrec_canonical` — Tier 3, tidak wajib di fase B.
- Angka SASRec/BERT4Rec/GCSAN di Tabel 4.12–4.14 skripsi berasal dari implementasi yang kodenya tidak ada di repo; jangan dibandingkan langsung tanpa catatan.

Untuk varian tanpa cabang tertentu, parameter cabang itu **tidak dibuat** (bukan sekadar tidak dipakai), supaya jumlah parameter yang dilaporkan jujur.

## 2. Runner eksperimen

`scripts/run_experiment.py` — satu run = (dataset, variant, seed, overrides).

```
python scripts/run_experiment.py --dataset ml-1m --variant dualview_full --seed 42 [--overrides '{"pos_quantile": 0}'] [--tag <nama>]
python scripts/run_experiment.py --tier 1            # jalankan semua run tier 1 dari configs/experiments.json
```

- Output ke `results/<dataset>/<variant>[__<tag>]/seed<k>/`:
  - `config.json` (final), `env.json` (python, torch, CUDA, cuDNN, GPU, driver, OS/WSL), `git.json` (commit hash + flag *dirty*; **tolak berjalan** bila working tree dirty kecuali `--allow-dirty`)
  - `metrics.csv` per epoch: kolom fase A + `scaler_skipped_steps` (langkah yang dilewati GradScaler karena inf/NaN) + `grad_norm_mean`
  - `test.json`, `per_user_test.csv`, `best.pt` (di `.gitignore`)
- **Resume:** run yang sudah punya `test.json` dilewati; run yang terputus diulang dari awal (tidak ada resume tengah-epoch).
- Log per run ke `results/.../train.log`; satu baris ringkasan per run ke `results/runs.csv` (dataset, variant, tag, seed, best_epoch, test HR/NDCG@{5,10,20}, waktu total, commit).
- `configs/experiments.json`: daftar tier (lihat §6), bukan YAML.

Menutup celah aturan 5 yang tercatat di `docs/ENVIRONMENT.md` (commit run smoke hanya disimpulkan).

## 3. Statistik dan ringkasan

`scripts/summarize.py` (dependency: pandas, numpy, scipy — sudah ada; matplotlib opsional untuk grafik).

- Tabel mean ± std (atas seed) HR/NDCG@{5,10,20} per (dataset, variant, tag).
- **Uji signifikansi:** NDCG@10 per user dirata-ratakan atas seed, lalu Wilcoxon signed-rank berpasangan (`scipy.stats.wilcoxon`) antara `dualview_full` dan tiap pembanding per dataset; koreksi Holm–Bonferroni atas jumlah pembanding per dataset. Laporkan statistik, p mentah, p terkoreksi, dan ukuran efek (median selisih per user).
- Tabel "skripsi vs v2": angka skripsi dimasukkan sebagai konstanta bersumber (Tabel 4.4, 4.12–4.14) di satu file data, bukan di kode.
- Output: `results/summary/*.csv` dan, bila matplotlib dipakai, `results/summary/*.png`. Tidak menulis ke `docs/` (itu fase D).

## 4. Profiling (sebelum optimasi apa pun)

`scripts/profile_epoch.py` — memecah waktu satu run pendek (mis. 200 batch ml-1m, `dualview_full`, config default) menjadi: data loading, bangun graf sesi, forward, GOAA, backward + optimizer step, evaluasi validasi.

- Timer berbasis `time.perf_counter()` dengan `torch.cuda.synchronize()` di batas segmen, atau `torch.profiler` (bagian dari torch, bukan dependency baru).
- Sekaligus menjawab **cek manual 2** dari review kode: untuk satu batch, norm dan fraksi nol gradien GOAA dengan autocast **on vs off**.
- Hasil dicatat di `docs/ENVIRONMENT.md` (bagian Profiling).

**Gerbang keputusan:** optimasi (mis. bangun graf di `DataLoader` worker, cache graf per sampel) **hanya** dikerjakan bila profiling menunjukkan segmen itu dominan, dan sebagai task terpisah dengan angka sebelum/sesudah. Optimasi tidak boleh mengubah hasil numerik di luar toleransi yang dinyatakan (mis. metrik validasi identik dengan seed sama di CPU).

## 5. Opsi config untuk eksperimen fase C

- `cl_schedule: "decay" | "legacy_rise"` (default `"decay"` = B5 fixed). `legacy_rise` mereproduksi jadwal notebook untuk memisahkan efek B5.
- `pos_quantile` sudah ada (0 = perilaku skripsi, 0.1 = default v2) — cukup dipakai lewat `--overrides`.
- `exclude_seen` sudah ada.

Setiap opsi baru: default = perilaku fase A, tes bahwa default tidak mengubah hasil, entri CHANGELOG.

## 6. `configs/experiments.json` (isi, belum dijalankan)

- **Tier 1:** `trm_only`, `gnn_only`, `simdcl_single`, `dualview_full` × {steam, lfm1b-tracks, ml-1m} × seed {42, 43, 44}.
- **Tier 2 (ablation, dualview_full):** `no_cl` (cl_weight 0), `no_adaptive_phi`, `cl_trm_only`, `cl_gnn_only`, `no_adv` (adv_steps 0), `no_struct_aug` (da_methods ["gn"]), `no_noise` (noise_ratio 0), `pos_quantile_0`, `cl_schedule_legacy`.
- **Tier 3 (opsional):** `exclude_seen=false` untuk lfm1b-tracks; `sasrec_canonical` bila dibuat.

## 7. Backlog fase A yang masuk fase B

Dari review kode fase A (tes di luar Test Plan fase A, kini disetujui):
- T-2: crop/reorder benar-benar mengubah urutan (`not torch.equal`).
- T-3: cabang non-GOAA `compute_cl_terms` (`use_gradient_opt=False`) dan cabang `gn` dites deterministik.
- T-4: pemulihan flag backend/RNG sebagai fixture autouse di `conftest.py`.
- T-5: penyebut HR/NDCG — user riwayat ≤ 1 dilewati; split kosong → 0.
- T-6: loader kosong → **raise `ValueError`** (bukan diam-diam loss 0), dengan tes.
- T-8: `alpha_neg` tanpa `alpha_neg2` → raise, dengan tes.
- T-9: `data.py` tanpa kolom user/item → `ValueError`, dan timestamp sintetis, dengan tes.
- P-1 (opsional, hanya bila profiling menunjukkan relevan): threshold sebagai tensor untuk mengurangi sinkronisasi host.

## 8. Di luar cakupan fase B

- Menjalankan Tier 1–3 (fase C). Fase B boleh menjalankan **satu run pendek per varian** (mis. 2 epoch ml-1m) sebagai smoke test GPU, dicatat di `docs/ENVIRONMENT.md`.
- README, `docs/RESULTS.md`, tabel akhir skripsi vs v2 (fase D).
- Mengubah hyperparameter default, batch size, atau TF32/benchmark tanpa data profiling (aturan 2).
- Serving, ONNX, FAISS, MLflow.

## 9. Definition of done

- [ ] `pytest` hijau di CPU (tes fase A + fase B), coverage dilaporkan (target lunak ≥ 85%).
- [ ] Keempat varian Tier 1 jalan 2 epoch di GPU tanpa NaN; angka waktu/memori per varian di `docs/ENVIRONMENT.md`.
- [ ] `run_experiment.py --tier 1 --dry-run` mencetak 36 run yang benar tanpa melatih.
- [ ] `summarize.py` menghasilkan tabel + uji Wilcoxon dari hasil sintetis di tes.
- [ ] Profiling tercatat; keputusan optimasi (dilakukan/tidak) beserta alasannya di CHANGELOG.
- [ ] Setiap perubahan perilaku punya entri CHANGELOG; tidak ada `pip install`, path Windows, atau setting tanpa angka pendukung.
