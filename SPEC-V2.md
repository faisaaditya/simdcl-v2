# SPEC — SimDCL-Parallel Dual-View v2

Spesifikasi untuk mengubah notebook skripsi menjadi repo portofolio yang rapi, teruji, dan jujur.
Input untuk `/agentic-sdlc:sdlc-start` di Claude Code (WSL, `~/AI-ENGINEERING/projects/simdcl-v2/`).

---

## 0. Prinsip kerja (wajib dipatuhi)

1. **Jangan instal ulang komponen yang sudah terverifikasi.** Tidak ada `pip install` di kode/notebook. Semua dependency di bawah sudah ada di `~/venvs/ai`.
2. **Jangan mengubah konfigurasi tanpa pengukuran.** Setiap perubahan setting sistem/training harus didahului angka (memori, waktu, metrik) yang membenarkannya.
3. **Pisahkan Windows dan Linux.** Repo, dataset, dan hasil hanya di filesystem WSL. Tidak ada path `/mnt/c` atau path Windows di kode.
4. **Minimalkan dependency.** Hanya paket di §1. Tambahan baru butuh alasan tertulis.
5. **Dokumentasikan perubahan.** Setiap perubahan perilaku masuk `CHANGELOG.md`; setiap hasil disimpan bersama config, seed, dan commit hash.

## 1. Lingkungan terverifikasi (2026-12-03)

| Komponen | Versi |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop, 8 GB, compute capability (12, 0) |
| OS | Ubuntu 24.04 via WSL (Windows 11 host), RAM host 16 GB |
| Python env | `~/venvs/ai` |
| torch | 2.14.1+cu132 (CUDA 13.2, `cuda.is_available() = True`) |
| numpy / pandas / scipy | 2.5.4 / 3.1.1 / 1.18.1 |
| pytest / pytest-cov | 9.2.0 / 7.1.0 |
| matplotlib / tqdm | 3.11.2 / 4.70.1 (opsional) |

`requirements.txt` hanya **mencatat** versi di atas (pin), bukan perintah instal ulang.
Paket lain di env (mlflow, faiss-cpu, fastapi, onnxruntime) **tidak dipakai di v2**; disimpan untuk fase serving.

> Catatan dokumentasi: Tabel 4.1 skripsi menulis PyTorch 2.2.1 + CUDA 12.1. Versi itu tidak mendukung GPU compute capability 12.0. Catat di `docs/ENVIRONMENT.md` bahwa v2 dijalankan dengan versi di atas.

## 2. Struktur repo

```
simdcl-v2/
├── README.md               # ringkasan, hasil, cara menjalankan, Lessons learned
├── CHANGELOG.md
├── requirements.txt        # pin versi terverifikasi
├── configs/
│   ├── base.json           # hyperparameter skripsi (Tabel 4.2); JSON, bukan YAML (aturan 4: pyyaml tidak diizinkan)
│   └── experiments.json    # daftar varian (§5)
├── src/simdcl/
│   ├── data.py             # load, reindex, leave-last-2 split, dataset
│   ├── graph.py            # session graph (SR-GNN benar: alias + transpose)
│   ├── models.py           # Transformer encoder, GNN, SimDCLDualView, baseline
│   ├── contrastive.py      # AQF, debiased InfoNCE, GOAA
│   ├── augment.py
│   ├── train.py
│   ├── evaluate.py         # full-sort HR/NDCG + metrik per-user
│   └── stats.py            # agregasi seed + uji signifikansi
├── scripts/
│   ├── check_env.py        # cetak versi/GPU, hanya-baca
│   ├── run_experiment.py   # 1 run: dataset × varian × seed
│   └── summarize.py        # tabel & grafik dari results/
├── tests/                  # §3 dan §4
├── docs/
│   ├── ENVIRONMENT.md
│   └── RESULTS.md
├── datasets/               # .gitignore
└── results/                # .gitignore; 1 folder per run
```

## 3. Perbaikan bug utama (tiap bug = tes gagal dulu, lalu perbaikan)

### B1 — Cabang GNN tidak memakai struktur graf
**Masalah:** baris adjacency diindeks per node unik, sedangkan `hidden` per posisi urutan (dengan left-padding); A_in tidak di-transpose. Akibatnya node posisi terakhir tidak pernah menerima pesan tetangga.
**Perbaikan:** ikuti SR-GNN: embedding per node unik → propagasi → petakan balik ke posisi via `alias`; `A_in` = tetangga masuk (transpose).
**Tes:**
- `test_last_item_receives_messages`: untuk urutan pendek (left-pad), urutan berulang, dan urutan penuh-unik, baris adjacency untuk node item terakhir memiliki tetangga masuk bila ada transisi menuju item itu.
- `test_alias_maps_positions_to_nodes`: `alias[pos]` menunjuk node yang itemnya sama dengan `seq[pos]`.
- `test_gnn_output_depends_on_neighbors`: mengubah item sebelum item terakhir mengubah output GNN pada posisi terakhir.

### B2 — Dropout mati setelah batch pertama
**Masalah:** `gradient_optimization_embedding` memanggil `model.eval()` tanpa mengembalikan mode.
**Perbaikan:** simpan `was_training`, kembalikan `model.train(was_training)` di akhir (gunakan `try/finally`).
**Tes:** `test_goaa_preserves_training_mode`: `model.training` tetap `True` setelah GOAA.

### B3 — AQF hanya setengah
**Masalah:** `alpha_pos` tidak dipakai; `alpha_neg` juga menghapus pasangan positif dari penyebut → loss bisa negatif.
**Perbaikan:** pasangan positif selalu ada di penyebut; `alpha_neg` hanya menyaring negatif; `alpha_pos` menimbang (atau mengecualikan) anchor yang positifnya dinilai false positive. Dokumentasikan rumus final di README.
**Tes:**
- `test_cl_loss_nonnegative` (batch acak, berbagai alpha).
- `test_positive_always_in_denominator`.
- `test_alpha_pos_changes_loss`: mengubah `alpha_pos` mengubah nilai loss.

### B4 — `last_nonzero` mengasumsikan right-padding
**Masalah:** indeks diambil sebagai `count(nonzero)-1`; data memakai left-padding, sehingga urutan pendek/berlubang membaca posisi PAD (mis. `[0,0,0,7,9]` → posisi 1).
**Perbaikan:** indeks posisi non-PAD terakhir (`argmax(mask * arange(L))`); augmentasi tidak boleh mengosongkan urutan yang punya item.
**Tes:** `test_left_padded`, `test_with_holes`, `test_full`, `test_all_pad`, `test_augment_keeps_at_least_one_item`, `test_encode_all_pad_is_finite`, `test_last_position_ignores_padding_embedding`.

### B5 — Jadwal λ_CL naik setelah warm-up, bukan cosine decay
**Masalah:** setelah warm-up, `paper_adaptive_lambda` memakai `cosine_schedule` = `base·(1−cos(πx))/2`, yang **naik** dari 0 ke `base`. Skripsi §3.11 menulis "Bobot contrastive loss λCL juga memiliki jadwal warm-up dan cosine decay tersendiri", dan rumus lr (Pers. 2-27) memakai `(1+cos)/2`. Akibatnya (30 epoch, warm-up 2, base 0,1) λ_CL = 0,1 di epoch 2, ≈0,0003 di epoch 3, ≈0,0013 di epoch 4, lalu naik lagi ke 0,1 di epoch 30: CL hampir mati di awal training.
**Perbaikan:** setelah warm-up, `λ = base·(1+cos(πx))/2` dengan `x = (epoch−warmup)/(total−warmup)`; warm-up linear tidak berubah.
**Tes:** `test_cl_lambda_warmup_unchanged`, `test_cl_lambda_never_exceeds_base_after_warmup`, `test_cl_lambda_decreases_monotonically_after_warmup`, `test_cl_lambda_reaches_zero_at_last_epoch`.
**Catatan:** dampak yang dihipotesiskan (Steam terbaik di epoch 4; `no_cl` ≈ baseline di Tabel 4.6) belum diukur; diverifikasi di fase C.

### B6 — Adaptive φ mati diam-diam pada run GPU dengan AMP
**Masalah:** di bawah autocast CUDA, `avg_sim` bertipe fp16; `torch.quantile` hanya menerima float32/float64 dan melempar `RuntimeError`, yang ditangkap `except Exception` di `adaptive_phi` lalu dikembalikan sebagai `phi = 0,85` tanpa peringatan. Semua run CUDA+AMP (termasuk notebook skripsi) memakai φ tetap 0,85 (terkonfirmasi di RTX 5060, 2026-12-04). Tes CPU tidak menangkapnya karena AMP mati di CPU.
**Perbaikan:** cast `sims` ke float32 sebelum `quantile`; fallback ke `phi` hanya untuk input kosong atau hasil non-finite, error lain diteruskan.
**Tes:** `test_adaptive_phi_handles_half_precision_input`, `test_adaptive_phi_raises_on_invalid_quantile`, `test_adaptive_phi_falls_back_on_empty_or_non_finite`.
**Catatan:** pada run GPU skripsi, model penuh dan ablasi `no_adaptive_phi` sama-sama memakai φ = 0,85, sehingga selisih keduanya di tabel ablasi (Tabel 4.10) kemungkinan hanya variasi antar-run; belum diukur, diverifikasi di fase C.

## 4. Perbaikan sekunder

| ID | Masalah | Perbaikan | Tes |
|---|---|---|---|
| S1 | GOAA: `trm(x)[:, -1]` tanpa padding mask | pakai `src_key_padding_mask` + `last_nonzero` | representasi tidak berubah bila hanya padding diubah |
| S2 | `crop`/`reorder` menghasilkan right-padding | konsisten left-padding | semua augmentasi mempertahankan item terbaru di posisi akhir |
| S3 | `pd.read_csv(delim_whitespace=True)` — argumen ini dihapus di pandas 3 | pakai `sep="\t"` (format RecBole). Catatan: `sep=r"\s+"` gagal pada steam.inter (ParserError baris 25, field berisi spasi); gunakan `sep="\t"` | loader membaca file `.inter` contoh |
| S4 | Evaluasi selalu memblokir item yang pernah dilihat (target repeat di LFM1b mustahil kena) | flag `exclude_seen` (default `true` = sesuai skripsi); laporkan juga `false` untuk LFM1b | tes kedua mode |
| S5 | `!pip install`, autosave Google Drive, `set_per_process_memory_fraction(0.8)`, TF32/benchmark tanpa dasar | hapus; ganti dengan pengukuran (§6) | — |
| S6 | Override hyperparameter lewat `globals()` | config eksplisit (dataclass `Config` + `configs/base.json`; JSON, bukan YAML — aturan 4: pyyaml tidak diizinkan) yang diteruskan ke fungsi | config tersimpan identik dengan yang dipakai |
| S7 | Evaluasi test dihitung dua kali | sekali saja | — |

## 5. Eksperimen

**Seeds:** 3 (42, 43, 44). **Dataset:** Steam, LFM1b-tracks, MovieLens-1M (statistik sama dengan Tabel 3.1).

**Tier 1 — perbandingan utama (jalankan dulu):**
- `sasrec` — Transformer saja, tanpa CL
- `gnn_only` — SR-GNN yang sudah benar, tanpa CL
- `simdcl_single` — Transformer + debiased CL (single-view)
- `dualview_full` — model usulan, semua bug diperbaiki

**Tier 2 — ablation (setelah Tier 1):** `no_cl`, `no_adaptive_phi`, `cl_trm_only`, `cl_gnn_only`, `no_adv`, `no_struct_aug`, `no_noise`.

**Tier 3 — opsional:** BERT4Rec, GCSAN; `exclude_seen=false` untuk LFM1b.

**Sebelum matriks penuh:** jalankan 1 run `dualview_full` per dataset, catat waktu/epoch dan memori puncak, lalu putuskan apakah batch size/epoch perlu diubah (prinsip 2).

**Pelaporan:**
- Mean ± std HR@10 dan NDCG@10 (juga @5, @20) atas 3 seed.
- Uji signifikansi: uji berpasangan per-user (Wilcoxon signed-rank pada NDCG@10 per user) antara `dualview_full` dan tiap baseline, per seed; laporkan p-value.
- Tabel "skripsi vs v2" untuk tiap angka utama — termasuk bila v2 lebih rendah.

## 6. Pengukuran & reproducibility

Setiap run menyimpan di `results/<dataset>/<varian>/seed<k>/`:
- `config.json` (final, setelah override), `env.json` (versi torch/CUDA/GPU), commit hash git
- `metrics.csv` per epoch (loss, val HR/NDCG, lr, λ_CL, waktu epoch, `torch.cuda.max_memory_allocated()`)
- `test.json` (metrik akhir) dan `per_user_test.csv` (untuk uji signifikansi)
- Checkpoint terbaik (`.pt`, di `.gitignore`)

## 7. Dokumentasi

- **README:** masalah → arsitektur (diagram) → hasil Tier 1 → cara menjalankan → *Lessons learned* (ketiga bug, cara ditemukan, dampaknya terhadap angka).
- **CHANGELOG.md:** satu entri per perbaikan (B1–B3, S1–S7) dengan angka sebelum/sesudah bila ada.
- **docs/ENVIRONMENT.md:** isi §1 + hasil `scripts/check_env.py` + memori/waktu terukur.
- **docs/RESULTS.md:** tabel lengkap Tier 1–3.

## 8. Di luar cakupan v2

Serving (TorchScript/ONNX, FastAPI, Docker), retrieval two-tower + FAISS, MLflow tracking. Direncanakan sebagai fase berikutnya.

## 9. Definition of done

- [ ] `pytest` hijau, termasuk semua tes B1–B3 dan S1–S4
- [ ] Tier 1 selesai: 3 dataset × 4 model × 3 seed
- [ ] README dengan hasil + Lessons learned; CHANGELOG lengkap
- [ ] Tidak ada `pip install`, path Windows, atau setting sistem tanpa angka pendukung di repo
- [ ] Riwayat commit rapi (`/agentic-sdlc:crafting-commits`)
