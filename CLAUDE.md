# simdcl-v2 — Instruksi proyek

Refactor + perbaikan bug dari kode skripsi "Dual View Contrastive Learning dalam Sistem Rekomendasi Sekuensial (SASRec + GNN)".
Spesifikasi lengkap: `SPEC-V2.md`. Kode asli (jangan diubah): `legacy/fullcodeskripso.ipynb`.

## Lingkungan (sudah terverifikasi — jangan diubah)

- Ubuntu 24.04 via WSL 2, host Windows 11. GPU RTX 5060 Laptop 8 GB, RAM host 16 GB.
- Python env: `~/venvs/ai` → selalu `source ~/venvs/ai/bin/activate` sebelum menjalankan Python.
- torch 2.14.1+cu132, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1, pytest 9.2.0, pytest-cov 7.1.0.

## Aturan wajib

1. **Jangan instal ulang komponen yang sudah terverifikasi.** Dilarang `pip install`, `pip install -U`, `conda`, atau mengubah `~/venvs/ai`. Jika paket benar-benar dibutuhkan, berhenti dan minta persetujuan dengan alasan tertulis.
2. **Jangan mengubah konfigurasi tanpa pengukuran.** Perubahan hyperparameter, batch size, setting CUDA/cuDNN, `.wslconfig`, atau setting sistem harus didahului angka (waktu/epoch, memori GPU puncak, metrik) dan dicatat.
3. **Pisahkan Windows dan Linux.** Semua file di `~/AI-ENGINEERING/projects/simdcl-v2/`. Jangan baca/tulis `/mnt/c` dan jangan tulis path Windows di kode. Gunakan `pathlib` relatif terhadap root repo.
4. **Minimalkan dependency.** Hanya torch, numpy, pandas, scipy, pytest (+ matplotlib/tqdm opsional). Jangan menambah import paket baru.
5. **Dokumentasikan perubahan.** Setiap perubahan perilaku → entri di `CHANGELOG.md`. Setiap run menyimpan config, seed, commit hash, dan env info di `results/`.

## Cara kerja

- TDD untuk setiap bug di SPEC §3–4: tulis tes yang **gagal** pada perilaku lama, baru perbaiki.
- Urutan: B4 → B1 → B2 → B3 → S1–S7 → runner eksperimen → dokumentasi (B4 ditemukan saat perencanaan; lihat PLAN D13).
- Tes: `pytest -q` (cepat, CPU, data sintetis kecil). Coverage: `pytest --cov=src`.
- Training panjang dijalankan di latar belakang: `nohup python scripts/run_experiment.py ... > results/<nama>.log 2>&1 &`. Jangan menjalankan matriks eksperimen penuh tanpa diminta.
- GPU 8 GB: jika OOM, laporkan angka memori; jangan ubah batch size diam-diam.
- Jangan menjalankan dua job GPU bersamaan bila angka waktu/memori akan dipakai (profiling, smoke, eksperimen): rantai berurutan dengan `&&` dalam satu `nohup bash -c '...'`.
- `datasets/`, `results/`, dan `*.pt` tidak boleh di-commit.
- Commit kecil dan bermakna (conventional commits). Jangan push tanpa diminta.
