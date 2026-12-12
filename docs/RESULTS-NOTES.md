# Catatan hasil fase C2: diagnosis kontribusi cabang GNN dan fusi

Spec: `SPEC-PHASE-C2.md`. Rujukan "spec T0–T4" menunjuk tugas di spec itu; "D<n>" menunjuk keputusan
plan fase C2 (lokal, tidak di repo), yang ringkasannya ada di bawah dan di `CHANGELOG.md`.

## 1. Koreksi spec

- **Premis H2 salah.** SPEC §1 mengasumsikan fusi berbobot tetap 0,5/0,5. Di kode (v2
  `SimDCLDualView.fuse`, notebook sel 10 `SimDCLPaper.forward`) fusinya adalah
  `relu(combine(cat[z_trm, z_gnn]))` dengan `combine = nn.Linear(2d, d)` yang dilatih. `lambda_trm` /
  `lambda_gnn` hanya bobot loss CL (bagian 2), bukan bobot fusi.
- **H2 dirumuskan ulang:** "pada fusi concat+Linear, cabang GNN yang lemah menurunkan kinerja — baik
  lewat lapisan combine maupun lewat interferensi saat training bersama".
- **Spec T3 (fusi) dihapus dari fase ini.** Bentuk fusi (fuse82 / gated / weighted) diputuskan setelah
  titik henti A, dari hasil spec T1 (bagian 5 dan 6).
- **Mode spec T1 diganti** agar cocok dengan fusi concat: `fused`, `zero_gnn`, `zero_trm`, `trm_direct`,
  `gnn_direct` (bagian 4).
- **Tier c2 = 18 run, bukan 27:** `dualview_full__legacy` (9) lalu `trm_only__legacy_last` (9), 3 dataset ×
  3 seed. `run_experiment.py --tier c2 --dry-run` mencetak `tier c2: 18 runs` (SPEC §6 menyebut 27).
- **Baseline per run, bukan per tier** (spec T4 meminta opsi baseline per tier): setiap run di
  `configs/experiments.json` boleh memuat `"baselines"` (default `["dualview_full"]`).
  `dualview_full__legacy` dibandingkan dengan `trm_only` dan `dualview_full`; `trm_only__legacy_last`
  hanya dengan `trm_only`. Famili Holm tetap `(dataset, tier)`, jadi famili `<dataset>/c2` berisi tiga
  perbandingan dan p_holm tier lain tidak berubah. Baseline yang belum punya hasil di suatu dataset
  hanya melewatkan perbandingan terhadap baseline itu.

## 2. Semantik lambda (spec T0)

1. `lambda_trm` / `lambda_gnn` hanya bobot loss CL:
   `loss = rec_loss + lambda_cl · (lambda_trm · cl_loss_trm + lambda_gnn · cl_loss_gnn)`
   (v2 `Trainer.train_step`; notebook sel 14, `cfg.get('lambda_trm', LAMBDA_TRM) * cl_loss_trm + ...`).
2. Fusi = `relu(combine(cat[z_trm, z_gnn]))` di v2 maupun notebook; tidak ada fusi 0,5/0,5.
3. Jumlah parameter ditentukan oleh `variant`, bukan lambda. Selisih `dualview_full` − `trm_only` =
   392.320 − 338.496 = 53.824 = GNN 45.568 (`w_ih` 24.576 + `w_hh` 12.288 + bias 384 + dua edge linear
   8.320) + `combine` 8.256.
4. Lambda 0 tidak mematikan cabang. Sejak fase B D4 hanya komputasi loss CL cabang itu yang dilewati;
   pada `dualview_full` cabang GNN tetap ada di forward, di `combine`, dan di loss rekomendasi.
   - **Cek duplikat Tier 2b:** `cl_trm_only` (λ 1/0, 392.320 param) ≠ `simdcl_single` (338.496 param,
     tanpa cabang GNN); `cl_gnn_only` (λ 0/1) tidak punya padanan karena `gnn_only` mewajibkan
     `cl_weight = 0`. **Tidak ada duplikat.**
   - Di notebook, ablation `cl_trm_only` / `cl_gnn_only` dikomentari (sel 20), jadi skripsi tidak punya
     angka pembanding untuk keduanya.

## 3. Flag legacy (spec T2)

Dua key `Config` baru, default `"fixed"` (perilaku v2, golden test tidak berubah):

| Key | `"legacy"` berarti | Berlaku di |
|---|---|---|
| `graph_impl` | B1: graph sesi notebook (`_cached_graph`, sel 10) — matriks `A [L, 2L]` tanpa alias; baris A diindeks node, tetapi GNN dijalankan pada `item_emb(seq)` per posisi | `forward_gnn` |
| `last_index_impl` | B4: `last_nonzero` notebook (sel 5, duplikat identik di sel 8) — indeks `mask.sum(1) − 1`, salah untuk sesi left-padded yang lebih pendek dari `seq_len` dan untuk sesi berlubang | cabang TRM (`forward_trm`, `encode_trm_from_emb`, termasuk jalur GOAA) dan cabang GNN |

legacy = B1 + B4 verbatim dari notebook; guard D14 untuk baris all-PAD dipertahankan (bukan bagian dari B1/B4).

- Kode ada di `src/simdcl/legacy.py`; test membandingkannya dengan fungsi yang diambil langsung dari
  `legacy/fullcodeskripso.ipynb` (berdasarkan nama, via `ast`), jadi port tidak bisa diam-diam menyimpang.
- **Validasi (D6):** `graph_impl = "legacy"` ditolak untuk varian tanpa GNN (`trm_only`, `simdcl_single`)
  dan bersama `loader_workers > 0` (worker loader menghitung graph fixed, sehingga legacy akan diabaikan
  tanpa pesan). `last_index_impl = "legacy"` boleh untuk semua varian.
- `profile_epoch` menolak `graph_impl = "legacy"`, karena profiler hanya mengukur `batch_graph` dan
  waktu graph legacy akan tercatat sebagai forward.
- Flag tidak menambah parameter dan tidak menggeser urutan RNG inisialisasi, jadi checkpoint dapat
  dimuat lintas flag.
- **Akibat B1 pada read-out GNN (sifat kode, bukan hasil eksperimen):** baris A legacy diindeks node
  (urutan kemunculan pertama) dan hanya terisi untuk node yang punya edge keluar, sedangkan posisi read-out
  `p` selalu ≥ `n_node − 1` (sama dengan `n_node − 1` hanya bila tidak ada item berulang, dan node itu adalah
  item terakhir, tanpa edge keluar). Jadi `A[p] = 0`: pesan ke posisi read-out selalu nol untuk berapa pun
  `gnn_step`, dan keluaran cabang GNN legacy hanyalah sel GRU atas embedding **satu posisi** (satu item, atau
  PAD bila B4 bertemu left padding); graph tidak
  menyumbang informasi, dengan `last_index_impl` apa pun. Dikunci oleh
  `test_graph_impl_legacy_readout_independent_of_graph` (dan 0 dari 20.000 sesi acak, L = 20, dengan
  pengulangan dan lubang). Ini mekanisme konkret untuk H1 ("cabang GNN praktis tidak berkontribusi");
  c2/legacy menguji dampaknya pada metrik.

## 4. Cara membaca branch_eval (spec T1)

`scripts/branch_eval.py` memuat `config.json` + `best.pt` setiap run `dualview_*` yang selesai, lalu
mengevaluasi split test dengan protokol full-sort yang sama persis dengan training (`evaluate_fullsort`
dengan `repr_fn`). Keluaran: `<results>/summary/branch_eval.csv`, satu baris per (run, mode). Tidak ada
training dan dir run tidak diubah.

### Mode (kolom `hr@k`, `ndcg@k`)

| Mode | Representasi yang diberi skor | Dibaca sebagai |
|---|---|---|
| `fused` | `forward()[0]` = `fuse(z_trm, z_gnn)` | Harus = `test.json` run itu (CPU: ±1e-6; GPU: peringatan bila > 1e-6, D10). Pemeriksaan kewarasan. |
| `zero_gnn` | `fuse(z_trm, 0)` | Penurunan `fused` → `zero_gnn` = seberapa model terlatih **bergantung** pada masukan GNN. |
| `zero_trm` | `fuse(0, z_gnn)` | Idem untuk TRM. |
| `trm_direct` | `z_trm` langsung, tanpa `combine` | Apakah ruang representasi TRM sendiri masih cocok dengan embedding item. |
| `gnn_direct` | `z_gnn` langsung, tanpa `combine` | Idem untuk GNN. |

Catatan pembacaan:

- `zero_*` mengganti satu masukan `combine` dengan nol, sementara bias dan bobot lain tetap. Ini masukan
  yang tidak pernah dilihat `combine` saat training, jadi penurunannya mengukur ketergantungan, bukan
  kualitas cabang yang tersisa secara mandiri.
- `*_direct` memberi skor representasi cabang terhadap embedding item yang dilatih untuk keluaran fusi.
  Keluaran fusi melewati ReLU (non-negatif), representasi cabang tidak. Karena itu `trm_direct` dari
  model dual tidak setara dengan `trm_only` yang dilatih sendiri: `trm_direct` rendah belum berarti cabang
  TRM rusak. Pembanding yang adil untuk "apakah cabang TRM sehat" tetap `trm_only` vs `fused`, ditambah
  pola `zero_gnn`.
- Kegunaan cabang dibaca dari mode-mode ini (penurunan HR/NDCG saat cabang dihapus atau diisolasi),
  **bukan** dari statistik di bawah.

### Statistik (sama di setiap baris mode satu run; rata-rata atas user test yang punya target)

| Kolom | Definisi | Cara membaca |
|---|---|---|
| `norm_trm`, `norm_gnn` | rata-rata `‖z‖` | Dipengaruhi skala. `norm_trm ≈ √d` karena keluaran encoder melewati LayerNorm (√16 = 4 di data tiny; ≈ 8 di run nyata dengan d = 64); keluaran GNN tidak dinormalisasi. **Jangan dibandingkan langsung sebagai "kepentingan".** |
| `cos_trm_gnn` | rata-rata cosine(`z_trm`, `z_gnn`) | Seberapa searah kedua representasi; ≈ 0 berarti informasinya berbeda arah, bukan berarti salah satunya tidak berguna. |
| `w_combine_trm`, `w_combine_gnn` | norma Frobenius `W[:, :d]` dan `W[:, d:]` dari `combine` | Besar bobot saja, tanpa skala masukan; kurang bermakna dibanding `contrib_*`. |
| `contrib_trm`, `contrib_gnn` | rata-rata `‖W[:, :d] · z_trm‖` dan `‖W[:, d:] · z_gnn‖` (tanpa bias) | Besar masukan efektif tiap cabang ke `combine`. Skala sudah termasuk: selisih skala bukan pengganggu bagi `contrib_*`, melainkan bagian dari yang diukur. Tetapi `contrib_*` mengukur **besaran, bukan kegunaan**: cabang dengan kontribusi besar bisa saja menambah derau. Kegunaan dibaca dari `zero_*` dan `*_direct`. |

Urutan concat `[z_trm, z_gnn]` diperiksa saat runtime sebelum `W` dipotong menjadi blok TRM / GNN; bila
urutan berubah, `branch_eval` berhenti dengan `AssertionError("combine concat order changed ...")`
daripada diam-diam menukar kolom.

### Membaca `trm_only__legacy_last` vs `trm_only` (Wilcoxon famili `<dataset>/c2`)

- **≈ (tidak signifikan):** B4 tidak berpengaruh di TRM pada data ini. Efek yang terlihat pada
  `dualview_full__legacy` lalu berasal dari jalur GNN (B1, dan B4 di cabang GNN).
- **Berbeda (signifikan):** B4 juga mengubah TRM, sehingga selisih skripsi vs v2 sebagian berasal dari
  cabang TRM, bukan hanya dari GNN.
- B4 hanya bekerja pada sesi yang lebih pendek dari `seq_len` (left-padded) atau berlubang. Pada sesi
  penuh kedua implementasi identik. Besar efeknya bergantung pada proporsi sesi pendek di tiap dataset.

### Membaca `dualview_full__legacy` (H1, SPEC §5)

- ≈ `trm_only` dan ≈ angka skripsi → H1 didukung: keunggulan skripsi berasal dari GNN yang praktis tidak aktif.
- ≈ `dualview_full` → H1 ditolak; selisih skripsi vs v2 berasal dari hal lain (protokol, data).

## 5. Hasil spec T1

*Diisi setelah titik henti A.* Belum ada angka: `results/` hanya ada di working tree utama dan
`branch_eval` dijalankan setelah merge.

`branch_eval` adalah **job GPU**: jangan jalankan bersamaan dengan loop eksperimen atau job GPU lain
(CLAUDE.md). Dari working tree utama setelah merge:

```bash
cd ~/AI-ENGINEERING/projects/simdcl-v2 && source ~/venvs/ai/bin/activate
(
pgrep -f "[s]cripts/run_experiment.py" && { echo "Ada loop eksperimen jalan — tunggu dulu"; exit 1; }
python scripts/branch_eval.py --runs dualview_full dualview_full__no_cl --device cuda
)
# setelah c2/legacy selesai:
(
pgrep -f "[s]cripts/run_experiment.py" && { echo "Ada loop eksperimen jalan — tunggu dulu"; exit 1; }
python scripts/branch_eval.py --runs dualview_full dualview_full__no_cl dualview_full__legacy --device cuda
)
```

Tanda kurung siku pada `[s]cripts/...` membuat pola regex tetap cocok dengan proses runner, tetapi tidak dengan baris perintah `pgrep` itu sendiri atau shell `bash -c '...'` yang memuatnya (tanpa itu guard selalu berhenti di dalam `nohup bash -c`). Subshell `( ... )` membuat `exit 1` hanya menghentikan blok itu, bukan terminal interaktif. Tanpa run yang
cocok, script keluar dengan kode ≠ 0 dan tidak menimpa `branch_eval.csv` lama. Opsi `--data PATH` hanya
diterima bila semua run yang dipilih berasal dari satu dataset (pilih dengan `--datasets`).

## 6. Backlog dan keputusan

### Keputusan (2026-12-09)

- **`no_cl` selesai 9/9.** `dualview_full` vs `dualview_full__no_cl` tidak signifikan di ketiga dataset
  (lfm1b p = 0,078, r = −0,08; ml-1m p = 0,70, r = −0,01; steam p = 0,23, r = −0,06); `no_cl` sedikit
  lebih baik.
- **Sisa Tier 2a dan seluruh Tier 2b tidak dijalankan**: keduanya mengablasi detail komponen CL yang
  secara keseluruhan tidak berefek.
- Selisih `dualview_full` vs `trm_only` tetap ada tanpa CL, sehingga fokus fase C2 adalah GNN/fusi.

### Fase E — E3 backend graf torch (pengukuran 2026-12-12)

- **Graf bit-identik.** `batch_graph_torch` menghasilkan `alias`, `A` dan `nodes` yang bit-identik dengan
  `session_graph`: property test 50.000 sekuens, tabel pembagian float32, dan kasus tepi di CPU dan CUDA
  (CUDA: 3 passed, 0 skipped), plus satu chunk di bawah `torch.autocast`.
- **Juga di bawah setelan deterministik (CUDA).** Dengan `torch.use_deterministic_algorithms(True)` tidak
  ada error dan hasilnya bit-identik (5.122 baris: 5 batch × 1.024 + 2 kasus tepi); begitu pula dengan flag
  yang dipasang `Config(deterministic=True)`. Catatan: `deterministic=True` di repo ini hanya memasang
  flag cuDNN (`train.set_seed`), bukan `use_deterministic_algorithms`.
- **Waktu epoch −32,4% (ep1) / −32,9% (ep2)**, rata-rata 2 pasang run smoke 2 epoch, ml-1m
  `dualview_full` seed 42, urutan python, torch, python, torch: python 186,1 / 187,5 s → torch
  125,8 / 125,8 s per epoch. Noise antar-run backend yang sama: python_1 vs python_2 ±2,9%
  (torch_1 vs torch_2 ≈ 0,8%: −0,82% / +0,11%). Tidak ada angka per langkah: profiler menyinkronkan GPU di
  setiap batas segmen, jadi waktunya serial CPU + GPU, bukan langkah nyata (keputusan D6).
- **Profiler (200 batch, komposisi saja):** graph building 21–24% langkah dengan python, 6–8% dengan
  torch. Utilisasi GPU rata-rata selama run smoke: python ≈ 20%, torch ≈ 29%. Memori GPU puncak sama
  (171 MiB).
- **Metrik end-to-end** (val/test NDCG@10) berbeda antara python dan torch dalam orde yang sama dengan
  noise antar-run backend yang sama (val NDCG@10 epoch 2: ≤ 4,46e-4 di dalam satu backend, ≤ 4,71e-4
  antar-backend), karena `deterministic=false` di `base.json`
  membuat run GPU tidak bit-reproducible sekalipun backend-nya sama.
- **Kapan berlaku.** `graph_backend = "torch"` (default sejak fase E) berlaku saat graf dibangun di
  `forward_gnn`, yaitu dengan `loader_workers = 0`, setelan semua run yang dilaporkan (semua 67 `config.json` run
  di `results/<dataset>/<run>/seed*/`: 63 run yang dilaporkan + 4 run smoke fase E). Dengan `loader_workers > 0` percepatan hanya
  berlaku sebagian: graf batch utama dibangun `collate_with_graph` di DataLoader dengan versi python
  (keputusan D2), sedangkan view augmentasi dan evaluasi tetap memakai torch.
- **D7: diabaikan, bukan ditolak.** `graph_backend` diabaikan untuk `graph_impl = "legacy"` (jalur legacy
  selalu memakai `legacy_build_session_graph`) dan untuk varian tanpa GNN (`trm_only`,
  `simdcl_single`). Run sebelum fase E dibangun dengan versi python; `config.json`-nya tidak punya kunci
  `graph_backend` dan kini terbaca `"torch"`. Tidak ada dampak karena kedua graf bit-identik; run Tier 1
  (36) dan c2 (18) tetap di-skip oleh runner (diperiksa setelah flip default).
- **E2 selesai** (`trm_only` vs `simdcl_single`, `results/summary/wilcoxon_analyses.csv`): famili Holm
  `<dataset>/analysis` dengan satu perbandingan per dataset (p = p_holm), terpisah dari famili Tier 1.
  Nama famili mengikuti spec fase E; catatan backlog lama mengusulkan `1x`. Hasil: CL di single-view
  sedikit menurunkan NDCG@10 (lfm1b r = 0,106, p = 0,0047; steam r = 0,127, p = 9,2e-5; ml-1m tidak
  signifikan, p = 0,22); efek kecil.
- **Pemetaan SHA commit.** History ditulis ulang dua kali pada 2026-12-12: (1) menghapus nama institusi
  dari dua versi lama README.md, (2) menghapus trailer co-author otomatis dari pesan commit. Isi kode di
  setiap commit tidak berubah. File di `results/` (tidak ter-track: `git.json`, `runs.csv`, JSON profiler)
  masih mencatat SHA asli; dokumen memakai SHA baru:

  | SHA di `results/` | SHA sekarang | Commit |
  |---|---|---|
  | `7684e06` | `5196075` | profiling fase B |
  | `95c2e3b` | `c686f61` | `loader_workers` (fase B) |
  | `90eb12e` | `05de2f8` | merge fase B (tag `phase-b`) |
  | `a5b2db2` | `a6a9040` | merge fase C2 (tag `phase-c2`, `v2.0`) |
  | `e5fe658` | `01eee14` | pengukuran fase E |

### Backlog fase C

Analisis dan model:

- **Keputusan fusi setelah titik henti A** (fuse82 / gated / weighted) — **sengaja tidak dilakukan**
  (fase E): session graph tidak menambah informasi (c2/legacy), sehingga fusi berbobot paling baik
  hanya menyamai `trm_only`.
- **Probe cabang** — **ditunda** (di luar lingkup spec fase E): latih ulang hanya kepala skor di atas `z_trm` / `z_gnn` yang dibekukan (encoder dan
  embedding tidak diubah). Ini uji kualitas cabang yang lebih andal daripada `trm_direct` / `gnn_direct`,
  yang memberi skor representasi cabang terhadap embedding item yang dilatih untuk keluaran fusi
  (bagian 4).
- **Selesai di fase E (E2), famili `<dataset>/analysis`; lihat di atas.** **Wilcoxon `trm_only` vs `simdcl_single`** (efek CL di arsitektur TRM; belum pernah diuji, baru
  dibandingkan lewat mean ± std). Rekomendasi: famili analitis terpisah, mis. `<dataset>/1x`, dengan
  Holm sendiri, supaya p_holm Tier 1 yang sudah dilaporkan tidak berubah. **Jangan** lewat `"baselines"`
  di Tier 1: itu menambah perbandingan ke famili `<dataset>/1`. Catatan implementasi: lookup tier
  memakai `(variant, tag)` dan setiap pasangan hanya boleh ada di satu tier
  (`test_variant_tag_unique_across_tiers`), jadi famili `1x` perlu didefinisikan sebagai daftar pasangan
  perbandingan (mis. blok terpisah di `experiments.json`), bukan dengan mendaftarkan ulang
  `simdcl_single` sebagai run tier lain.
- **GOAA dalam fp32** (dari fase B: fp16 autocast membuat 3,8–3,9% elemen gradien GOAA menjadi nol) —
  **sengaja tidak dilakukan** (fase E): CL tidak membantu di kedua arsitektur yang memakai GOAA (dual-view:
  tidak berefek; single-view: sedikit menurunkan NDCG@10, E2), sehingga presisi GOAA tidak diprioritaskan.

Infrastruktur dan operasional:

- **Temuan code review fase E yang ditunda** (2026-12-12):
  - `graph.batch_graph_torch`: `sum[sum == 0] = 1` memakai indeks boolean, yang di CUDA memaksa sinkronisasi
    device→host (2 per panggilan); `clamp_(min=1)` memberi hasil bit-identik tanpa sinkronisasi. Belum
    diukur di GPU, jadi graph.py tidak diubah sekarang; ukur dulu (`torch.cuda.set_sync_debug_mode`,
    `epoch_time`) dan jalankan ulang tes CUDA (review L3).
  - `first_pos` membangun tensor int64 B×L×L, perantara terbesar; tidak berarti di L = 20, relevan bila
    `seq_len` naik (`argmax` pada mask uint8 sebagai alternatif; review L4).
  - `profile_epoch.py --checkpoint` mengabaikan `--tag` tanpa pesan; sebaiknya ditolak (review L1).
  - `check_env.collect()` yang asli (string torch lengkap dengan sufiks build) dan `compare()` untuk kunci
    yang tidak ada belum dites (review L12).

- **Loader evaluasi bersama (code review CQ1, ditunda):** `branch_eval.evaluate_run` menyalin urutan muat
  `train.evaluate_checkpoint` (`set_seed`, `_prepare`, model, `load_state_dict`, riwayat penuh). Helper
  bersama di `train.py` akan menjamin keduanya identik, tetapi `train.py` termasuk Must NOT Modify di fase ini.
  Sementara itu penyimpangan dijaga oleh peringatan D10, test `fused` = `test.json` dan test per mode.
- **Bottleneck CPU — ditangani di fase E (E3)** dengan session graph tervektorisasi (graph building
  21–24% → 6–8% per langkah, epoch −32%; lihat di atas), bukan dengan precompute. Catatan lama: utilisasi GPU < 30%; profiling fase B: graph building 17,6% + data loading 18,2%
  per langkah. Precompute / cache session graph per sesi (bukan per batch) untuk menguranginya; ukur
  `epoch_time` sebelum/sesudah dan jaga golden test.
- **Risiko fork deadlock bila `loader_workers > 0`** (fase B): pada run panjang, waspadai baris log epoch
  yang tidak muncul jauh melewati `epoch_time` normal; fallback `loader_workers = 0` (default).
- **`train.log` kosong** (temuan fase C): progres run hanya tercatat di `metrics.csv`. Periksa tee
  stdout ke `train.log` pada run lewat `run_experiment.py`.
- **Pemulihan pengaturan Windows** (sleep, pause update) setelah semua eksperimen selesai.
