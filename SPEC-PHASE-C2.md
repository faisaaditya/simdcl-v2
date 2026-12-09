# SPEC fase C2: Diagnosis kontribusi cabang GNN dan fusi

Proyek: simdcl-v2 · Branch: `feat/SIMDCL-V2/phase-c2` · Ticket: SIMDCL-V2-C2
Prasyarat: tag `phase-b`, Tier 1 lengkap (36/36), `no_cl` (Tier 2a dipersempit) sedang berjalan atau sudah selesai.

## 0. Latar belakang

Hasil Tier 1 (rata-rata 3 seed, Wilcoxon NDCG@10 per user, Holm):

| Dataset | dualview_full vs trm_only | gnn_only vs trm_only (HR@10) |
|---|---|---|
| lfm1b-tracks | lebih buruk, −7,8% HR@10, r = −0,45, p_holm ≈ 2e-31 | 0,262 vs 0,354 |
| ml-1m | lebih buruk, −5,1% HR@10, r = −0,15, p_holm ≈ 5e-8 | 0,230 vs 0,327 |
| steam | setara, p = 0,66 | 0,118 vs 0,124 |

"Model usulan" di skripsi untuk lfm1b (HR@10 0,3561, NDCG@10 0,2791) hampir identik dengan trm_only v2 (0,3542 / 0,2794). Semua ablation skripsi di lfm1b juga berada di level Transformer.

## 1. Hipotesis

- **H1 (graph legacy):** di kode skripsi, cabang GNN praktis tidak berkontribusi karena bug B1 (session graph) dan/atau B4 (`last_nonzero`). Akibatnya "model usulan" berperilaku seperti Transformer. Setelah bug diperbaiki di v2, GNN ikut bekerja, dan karena lemah, ia menurunkan kinerja fusi.
- **H2 (fusi):** fusi berbobot tetap 0,5/0,5 antara cabang kuat (TRM) dan lemah (GNN) menurunkan kinerja. Fusi berbobot yang lebih kecil untuk GNN, atau bobot yang dipelajari, akan memulihkan kinerja minimal setara trm_only.
- **H3 (CL):** dijawab oleh run `no_cl`, bukan bagian dari fase ini.

## 2. Prinsip dan aturan wajib

1. **Perilaku default tidak berubah.** Semua perilaku baru berada di balik key config yang default-nya sama persis dengan perilaku v2 saat ini. Ini dibuktikan dengan golden test: loss batch pertama dan metrik konfigurasi Tier 1 identik dengan sebelum perubahan.
2. **Kompatibilitas G8.** Key config baru tidak boleh membuat run Tier 1 yang sudah selesai ditolak atau diulang. Perbandingan config di runner memperlakukan key yang tidak ada di `config.json` lama sebagai bernilai default. Wajib ada test-nya.
3. **Kembangkan di git worktree terpisah**, bukan di working tree utama:
   ```bash
   git worktree add ../simdcl-v2-c2 -b feat/SIMDCL-V2/phase-c2
   ```
   Alasannya: runner menolak tree yang dirty, dan loop `no_cl` membaca kode dari working tree utama setiap kali sebuah run dimulai. **Jangan merge ke master selama ada loop eksperimen yang berjalan.**
4. Jangan menjalankan job GPU (smoke, profiling, golden test GPU) bersamaan dengan loop eksperimen. Test unit di CPU boleh.
5. Kode legacy di-port **verbatim** dari `legacy/fullcodeskripso.ipynb`, ditempatkan di `src/simdcl/legacy.py`, dan dibuktikan dengan golden test terhadap fungsi notebook pada fixture kecil. Jangan "memperbaiki" kode legacy.
6. TDD sesuai CLAUDE.md. Setiap perubahan dicatat di CHANGELOG.

## 3. Tugas

### T0: Verifikasi semantik `lambda_trm` / `lambda_gnn` (tanpa kode)
- Tentukan apakah keduanya adalah bobot fusi representasi, bobot loss CL per view, atau keduanya. n_params trm_only = simdcl_single = 338.496 < dualview 392.320, yang mengisyaratkan bahwa keduanya ikut menentukan arsitektur.
- Bandingkan dengan pemakaian `LAMBDA_TRM` / `LAMBDA_GNN` di notebook skripsi (misalnya ablation `cl_trm_only`).
- Laporkan apakah `cl_trm_only` (Tier 2b) identik dengan `simdcl_single`. Kalau identik, tandai sebagai duplikat di `experiments.json`.
- Keluaran: bagian "Semantik lambda" di `docs/RESULTS-NOTES.md`. T3 bergantung pada jawaban ini.

### T1: Evaluasi per cabang, eval-only (prioritas pertama, tanpa training)
- Script `scripts/branch_eval.py`: memuat `best.pt` run dualview, lalu mengevaluasi test set (full-sort, protokol sama) dalam tiga mode: `fused` (default), `trm_only_rep`, dan `gnn_only_rep`.
- Statistik representasi pada test set: rata-rata norma L2 `z_trm` dan `z_gnn`, serta rata-rata kosinus antara keduanya.
- Keluaran `results/summary/branch_eval.csv` dengan kolom `dataset, variant, tag, seed, mode, hr@{5,10,20}, ndcg@{5,10,20}, norm_trm, norm_gnn, cos_trm_gnn`.
- Jalankan untuk 9 run `dualview_full` Tier 1 dan, kalau sudah ada, 9 run `dualview_full__no_cl`.
- Test: mode `fused` mereproduksi `test.json` run asal (toleransi 1e-6). Mode cabang ditolak untuk varian tanpa cabang tersebut.

### T2: Flag legacy
- `graph_impl: "fixed" | "legacy"` (B1) dan `last_index_impl: "fixed" | "legacy"` (B4). Default `"fixed"`.
- Port verbatim dari notebook. Golden test: output fungsi legacy sama dengan fungsi notebook pada fixture yang mencakup padding kiri, lubang PAD, dan item berulang.
- Test bahwa `"legacy"` benar-benar berbeda dari `"fixed"` pada fixture yang memicu bug (mutation check).

### T3: Fusi
- Bergantung pada T0. Kalau `lambda_*` adalah bobot fusi, pakai key itu untuk sweep. Kalau bukan, tambahkan `fusion_w_trm` dan `fusion_w_gnn` dengan default yang mereproduksi perilaku sekarang.
- `fusion: "fixed" | "gated"`. Mode `gated` memakai dua skalar yang dipelajari, dinormalisasi dengan softmax, diinisialisasi setara (0,5/0,5). Bobot hasil belajar dicatat per epoch sebagai kolom **tambahan di akhir** `metrics.csv`, tanpa menggeser kolom yang sudah ada.
- Test: `gated` dengan bobot dibekukan di 0,5/0,5 sama dengan `fixed`. Bobot berubah setelah satu langkah optimizer.

### T4: Registrasi eksperimen dan statistik
- `experiments.json` tier `c2`, semuanya varian `dualview_full`, 3 dataset × 3 seed:

  | Tag | Override | Run | Prioritas |
  |---|---|---|---|
  | `legacy` | `graph_impl=legacy`, `last_index_impl=legacy` | 9 | 1 |
  | `fuse82` | fusi 0,8 (TRM) / 0,2 (GNN) | 9 | 2 |
  | `gated` | `fusion=gated` | 9 | 2 |

- `summarize.py`: tambahkan opsi baseline per tier, sehingga untuk tier `c2` setiap varian dibandingkan dengan **`trm_only`** dan `dualview_full`. Famili Holm tetap per (dataset, tier).
- `--dry-run --tier c2` menampilkan tepat 27 run.

## 4. Urutan eksekusi dan titik henti

1. T0 + T1 + T2 + T3 + T4 di worktree, lewat pipeline agentic-sdlc (plan → review → TDD → code review).
2. Tunggu `no_cl` 9/9 selesai, lalu merge dan beri tag `phase-c2`.
3. **T1 branch_eval** (menit). **Titik henti A:** review hasilnya.
4. **c2/legacy** (sekitar 12–15 jam). **Titik henti B:** keputusan lanjut ke fuse82/gated.
5. **c2/fuse82 + c2/gated** (sekitar 25–30 jam, opsional).

## 5. Cara membaca hasil

| Hasil | Interpretasi |
|---|---|
| T1: `trm_only_rep` dari model dual ≈ trm_only | Cabang TRM sehat. Penurunan berasal dari pencampuran dengan representasi GNN (mendukung H2) |
| T1: `trm_only_rep` dari model dual < trm_only | Training bersama ikut melemahkan cabang TRM, bukan hanya fusinya |
| T1: `norm_gnn` jauh lebih besar dari `norm_trm` | GNN mendominasi skor meski bobotnya 0,5. Ini penjelasan mekanistik |
| c2/legacy ≈ trm_only dan ≈ angka skripsi | **H1 didukung**: keunggulan skripsi berasal dari GNN yang tidak aktif |
| c2/legacy ≈ dualview_full | H1 ditolak. Selisih skripsi vs v2 berasal dari hal lain (protokol, data) |
| gated: bobot GNN → ~0 dan ≈ trm_only | GNN tidak menambah informasi pada data ini |
| gated atau fuse82 > trm_only (signifikan) | Fusi bisa membantu bila berbobot tepat. Ini klaim positif untuk README |

## 6. Definition of Done

- Semua test lulus, coverage tidak turun dari fase B.
- Golden test perilaku default identik.
- Test kompatibilitas G8: run Tier 1 lama tetap dilewati, tidak ditolak.
- `branch_eval.csv` lengkap untuk run dualview yang ada.
- `--dry-run --tier c2` menampilkan 27 run.
- CHANGELOG, `docs/RESULTS-NOTES.md` (semantik lambda + hasil T1), dan README backlog diperbarui.
- Tidak ada merge selama loop eksperimen berjalan.
