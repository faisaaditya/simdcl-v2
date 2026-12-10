# SPEC fase E: Kerapian repo, uji CL di arsitektur TRM, dan precompute session graph

Proyek: simdcl-v2 · Branch: `feat/SIMDCL-V2/phase-e` · Ticket: SIMDCL-V2-E
Prasyarat: tag `phase-d`, master bersih, tidak ada loop eksperimen berjalan.

## 0. Ruang lingkup

| ID | Tugas | Jenis |
|---|---|---|
| E1 | `scripts/check_env.py` (disebut di SPEC-V2, filenya belum ada) | Kode kecil + test |
| E2 | Wilcoxon `trm_only` vs `simdcl_single` sebagai famili analitis terpisah | Statistik, hanya CPU |
| E3 | Precompute / vektorisasi session graph untuk jalur `fixed` | Optimasi, dengan pengukuran |
| E4 | Dokumen: LICENSE, README, RESULTS, RESULTS-NOTES §6, CHANGELOG | Dokumen |

Di luar lingkup: fusi gated/weighted, GOAA fp32, dan probe cabang. Ketiganya dicatat sebagai "sengaja tidak dikerjakan" di RESULTS-NOTES §6, beserta alasannya:
- Graph sesi tidak menambah informasi, sehingga fusi berbobot paling banter ≈ `trm_only`.
- CL secara keseluruhan tidak berefek, sehingga presisi GOAA tidak relevan.

Jalur `legacy` (D7) tidak disentuh sama sekali.

## 1. Prinsip wajib

1. **Perilaku default tidak berubah.** Semua golden test (`tests/test_golden.py`, `tests/test_golden_variants.py`, dan golden summarize) tetap hijau tanpa direkam ulang. `git log --oneline -- tests/golden/` tetap menampilkan tepat satu commit.
2. **`wilcoxon.csv` dan `metrics_mean_std.csv` byte-identik** dengan sebelum perubahan. Hasil E2 masuk ke file baru.
3. **Jangan mengubah konfigurasi tanpa pengukuran.** Klaim percepatan di E3 harus berasal dari angka yang diukur sebelum dan sesudah di mesin yang sama, dengan beban yang sama, dan tanpa job GPU lain yang berjalan bersamaan.
4. TDD sesuai CLAUDE.md, satu commit per task, dan `nice -n 19 pytest -o addopts="" -q` lulus sebelum setiap commit.

## 2. Tugas

### E1: `scripts/check_env.py`
- Baca dulu bagaimana SPEC-V2 menyebut skrip ini, lalu ikuti maksudnya. Kalau SPEC-V2 tidak merinci, gunakan perilaku di bawah.
- Skrip mencetak: versi Python, torch, versi CUDA torch, `torch.cuda.is_available()`, nama GPU dan compute capability, serta versi numpy, pandas, scipy, pytest, dan matplotlib.
- Bandingkan dengan versi terverifikasi yang tercatat di `docs/ENVIRONMENT.md`. Pilih satu sumber kebenaran dan sebutkan di plan, misalnya tabel yang di-parse atau konstanta di skrip yang dirujuk dari docs.
- Exit 0 kalau semua cocok. Exit 1 dengan daftar perbedaan kalau ada yang tidak cocok.
- **Tidak pernah menginstal apa pun** dan tidak mengubah lingkungan.
- Tanpa GPU, skrip melaporkan "CUDA tidak tersedia" sebagai temuan, bukan crash.
- Test: keluaran untuk lingkungan yang cocok dan tidak cocok (versi di-monkeypatch), jalur tanpa CUDA, dan `--help`.

### E2: Uji CL di arsitektur Transformer
- Perbandingan: `trm_only` vs `simdcl_single`, per dataset, memakai logika seed bersama yang sudah ada.
- Hasil ditulis ke file baru, `results/summary/wilcoxon_analyses.csv`, dengan kolom yang sama seperti `wilcoxon.csv`. Famili Holm-nya `<dataset>/analysis`. **`wilcoxon.csv` tidak berubah.**
- Daftar perbandingan analitis dideklarasikan di `configs/experiments.json` dalam blok terpisah, misalnya `"analyses": [{"base": "trm_only", "run": "simdcl_single"}]`. Blok ini divalidasi terhadap `exp["variants"]` seperti `baselines` (EH2).
- Test:
  - golden summarize tetap byte-identik;
  - `wilcoxon_analyses.csv` berisi baris yang diharapkan pada fixture;
  - nama yang salah memicu error yang jelas;
  - dataset yang salah satu runnya tidak ada dilewati, tanpa crash.

### E3: Session graph cepat untuk jalur `fixed`
- **Ukur dulu (baseline):** jalankan `profile_epoch` dengan 200 batch di ml-1m pada `dualview_full`, ditambah smoke 2 epoch di ml-1m. Catat `epoch_time` dan rincian profiler, lalu simpan di laporan task.
- **Implementasi:** pembangunan graph per batch secara tervektorisasi di torch (di device batch, tanpa loop Python per baris), atau cache precompute untuk sekuens non-augmentasi. Pilih salah satu di plan, beserta alasannya. Ingat bahwa `seq_aug` dari CL berbeda setiap langkah, jadi cache saja tidak menutup jalur itu.
- **Syarat identik:** keluaran (`alias`, `nodes`, `A`) harus **bit-identik** dengan `graph.session_graph` untuk setiap sekuens. Buktikan dengan property test pada setidaknya 50.000 sekuens acak yang mencakup padding kiri, lubang PAD, item berulang, sekuens all-PAD, dan sekuens penuh. Sertakan juga mutation check.
- **Flag sementara:** `graph_backend: "python" | "torch"`. Default tetap `"python"` sampai golden test dan property test terbukti hijau dengan `"torch"`. Setelah itu, default dipindah dalam **commit terpisah**, dengan golden test sebagai bukti. Kalau bit-identik tidak tercapai, default tetap `"python"` dan alasannya dilaporkan.
- Kompatibilitas G8: key baru dengan nilai default tidak boleh membuat run lama ditolak. Pola ini sama dengan D11.
- **Ukur sesudahnya** dengan kondisi yang sama, lalu laporkan percepatan per langkah dan per epoch serta utilisasi GPU. Angka ini yang dipakai di README.
- Jalur `legacy` tetap memakai `legacy_build_session_graph` apa adanya. D6 dan D16 tetap berlaku.

### E4: Dokumen
- `LICENSE` (MIT) di root repo. File-nya sudah disediakan.
- README:
  - tambahkan bagian License;
  - perbarui bagian "Limitations and future work" (hapus "precompute" kalau E3 berhasil, lalu tambahkan hasil percepatannya);
  - tambahkan hasil E2 di Key findings hanya kalau temuannya bermakna.
- RESULTS.md: tambahkan bagian E2 (tabel Wilcoxon `trm_only` vs `simdcl_single`) dan bagian performa E3.
- RESULTS-NOTES §6: tandai E2 dan E3 sebagai selesai, sedangkan fusi gated/weighted, GOAA fp32, dan probe cabang sebagai sengaja tidak dikerjakan, beserta alasannya.
- CHANGELOG: entri "Phase E".

## 3. Definition of Done

- Semua test lulus, dan coverage tidak turun dari fase C2.
- Golden test tidak berubah: tepat satu commit di `tests/golden/`.
- `wilcoxon.csv` dan `metrics_mean_std.csv` hasil `summarize.py` pada `results/` nyata **byte-identik** sebelum dan sesudah fase E. Bandingkan dengan `cmp` terhadap salinan yang dibuat sebelum mulai.
- `wilcoxon_analyses.csv` terisi untuk ketiga dataset.
- Laporan E3 memuat angka sebelum/sesudah dari pengukuran nyata.
- `python scripts/check_env.py` exit 0 di workstation ini.
- Dokumen diperbarui. Merge `--no-ff` ke master, lalu beri tag `phase-e`.
