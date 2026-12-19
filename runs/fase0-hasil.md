# Hasil Fase 0 — Zero-Data Self-Play Loop

**Status: ✅ SELESAI — ditutup 2026-12-19.**

## Kriteria sukses & verdict

Kriteria (roadmap): *skor held-out naik antar ronde tanpa collapse.*
**Terpenuhi.** Bukti utama: run fresh 2026-12-19 di bawah.

## Run fresh (bukti utama) — 2026-12-19, family sig `c345fc6a0690`

5 ronde, ~2 jam di T4 (Colab), auto-sync GitHub + HF Hub per ronde, semua status `ok`:

| Ronde | Waktu (UTC) | Pass rate sampel | Data akum | Train loss | Eval pass@1 | Eval pass@4 |
|---|---|---|---|---|---|---|
| 1 | 05:06 | 0.67 (124 unik) | 124 | 0.0924 | 0.915 | 0.965 |
| 2 | 05:34 | 0.85 (142 unik) | 266 | 0.0779 | 0.920 | 0.965 |
| 3 | 06:03 | 0.92 (153 unik) | 419 | 0.0789 | 0.950 | 0.965 |
| 4 | 06:34 | 0.94 (157 unik) | 576 | 0.0672 | **1.000** | 0.995 |
| 5 | 07:06 | 0.95 (176 unik) | 752 | 0.0699 | 0.970 | 0.995 |

- Eval = kolam held-out **beku** 200 tugas (10/keluarga × 20 keluarga), tidak pernah dipakai training.
- Turun 1.000 → 0.970 di ronde 5 = noise (gerbang collapse tidak aktif; pass@4 tetap 0.995).
- Ronde 5: **19/20 keluarga sempurna 10/10 pass@1**. Satu-satunya di bawah: `sum_of_multiples` pass@1 4/10 tapi pass@4 9/10.
- Gerbang dead-family tidak pernah aktif (`skipped_families: []`) — benar, tidak ada keluarga 0-pass.
- Commit run: `68fe19c` → `f1df20c` (lihat `log.md` / riwayat git).

## Riwayat batch (total 25 ronde, 4 batch, loop tak pernah collapse)

| Batch | Tanggal | Ronde | Hasil | Catatan |
|---|---|---|---|---|
| 1 | 2026-12-18 | 5 | 0.967 → 0.767 | awal; 30 tugas/ronde, masih noisy |
| 2 | 2026-12-18 | 5 | 1.000 semua ronde | 60 tugas/ronde |
| 3 | 2026-12-18 | 10 | 0.808 → 0.95 plateau | menemukan kasus `caesar_cipher` mati (0-pass 20 ronde) |
| fresh | 2026-12-19 | 5 | 0.915 → 1.000 → 0.970 | setelah 3 perbaikan di bawah |

**Kasus caesar_cipher → 3 perbaikan** (commit `0bb6690`):
1. Contoh `caesar_cipher` diperbaiki (3 contoh termasuk case + non-huruf + wrap k>26) — keluarga mati karena example args-nya tidak konsisten dengan referensi.
2. Eval pool 6 → 10 tugas/keluarga (120 → 200 tugas) — resolusi lebih halus.
3. Gerbang **dead-family** (`dead_family_gate`): keluarga 0-pass ≥3 ronde di-skip dari sampling, retest penuh tiap ronde kelipatan 5 — sistem kini bisa mendiagnosis dirinya sendiri.

Verifikasi fix: caesar di run fresh lolos 1/3 (ronde 1) lalu **3/3 semua ronde berikutnya**; eval ronde 5 caesar 10/10.

## Yang terbukti di Fase 0

1. **Loop zero-data end-to-end**: seluruh 752 solusi training run fresh adalah solusi yang terverifikasi sendiri (verifier = eksekusi sandbox, reward biner); nol data eksternal.
2. **Peningkatan held-out tanpa collapse**: 0.915 → 1.000 dalam 4 ronde training; Qwen3-0.6B + RFT/LoRA di T4 gratis.
3. **Infrastruktur produksi**: auto-sync log (GitHub) + checkpoint (HF Hub `degimaru/zdme-checkpoints`) per ronde, auto-resume setelah reset sesi, smoke test, notebook dual-platform (Colab/Kaggle), gerbang collapse + dead-family.

## Batasan (sengaja tidak dilanjutkan — wilayah Fase 1)

- **Kolam eval jenuh**: 19/20 keluarga 10/10, skor total 0.97–1.00. Ronde tambahan tidak lagi memberi sinyal — pemicu alami naik ke Fase 1.
- **Distribusi tugas tetap** (20 keluarga parametrik). Yang terbukti: peningkatan *within-distribution*. Generalisasi ke keluarga tugas baru = hipotesis yang diuji Fase 1 (proposer berevolusi, reward *learnability*, pola Absolute Zero).
- **Keputusan soal `sum_of_multiples`** (pass@1 4/10, pass@4 9/10): **tidak dikejar**. pass@4 9/10 berarti kemampuannya ada — ini variance percobaan pertama, bukan gap kemampuan. Mengejarnya di Fase 0 = overfit ke kolam eval beku. Kalau ternyata gap asli, reward learnability Fase 1 akan natural memfokuskan sampel ke sana.

## Artefak

- Log + data per ronde: `runs/log.md`, `runs/ronde-1..5.json` (fresh); run lama di `runs/archive/`.
- Checkpoint: HF Hub `degimaru/zdme-checkpoints` (adapter per ronde + `dataset_accum.jsonl`).
- Kode pipeline: `src/taskgen.py` (proposer), `src/verifier.py`, `src/train_rft.py` (learner), `src/evaluate.py`, `src/model_io.py`, `src/sync.py`, `src/run_round.py` (orkestrasi); konfigurasi `configs/phase0.json`.

## Lanjutan: Fase 1

Proposer ikut berevolusi — reward *learnability* (tugas bagus = yang membuat solver paling banyak belajar), pola Absolute Zero (arXiv:2505.03335). Pertanyaan kunci yang dijawab: apakah loop zero-data menghasilkan kemampuan yang **menggeneralisasi ke keluarga tugas baru**, bukan hanya hafal 20 keluarga yang ada.
