# Zero-Data Meta-Evolver

Proyek: model yang berevolusi sendiri di **level meta** — tanpa data eksternal,
agnostik domain (verifier = eksekusi kode), compute gratis (Colab/Kaggle T4).
Base model: Qwen3-0.6B (muat di T4 16GB).

## Roadmap

- **Fase 0 (MVP)** — loop self-play tanpa data:
  proposer (tugas kode + unit test) → solver (Qwen3-0.6B, 4-8 sampel) →
  verifier (eksekusi sandbox, reward biner) → learner (RFT + LoRA) →
  evaluasi held-out. Sukses = skor held-out naik antar ronde tanpa collapse.
- **Fase 1** — proposer ikut berevolusi (reward learnability, pola Absolute Zero).
- **Fase 2** — layer meta: evolusikan strategi belajar/cari itu sendiri.
  Jangkar anti-sirkular: kolam tugas held-out beku, benchmark eksternal hanya
  untuk pengukuran, uji lintas-environment (pola DiscoRL).

Rujukan: Absolute Zero (arXiv:2505.03335), DiscoRL (Nature s41586-025-09761-x),
Darwin Gödel Machine (arXiv:2505.22954), AlphaEvolve (arXiv:2506.13131),
Recursa (arXiv:2611.04035), Waiting for Gödel (arXiv:2612.06167).

## Struktur repo

```
src/          kode pipeline Fase 0 (proposer, solver, verifier, learner, eval)
configs/      konfigurasi run (model, hyperparameter, definisi task pool)
notebooks/    notebook Colab/Kaggle
runs/         LOG per ronde (JSON/teks) — DI-COMMIT ke git
checkpoints/  bobot model — TIDAK masuk git (lihat .gitignore)
```

## Strategi git: log & revert

**Yang masuk git:** kode, konfigurasi, log run (`runs/`), catatan keputusan.
**Yang tidak:** bobot model (`.gguf/.safetensors/.pt` — besar; disimpan di
Colab/Kaggle atau Hugging Face Hub). Adapter LoRA kecil: path + hash-nya
dicatat di log run, bukan file-nya.

**Alur per ronde训练:**
1. Commit semua perubahan kode/konfigurasi
2. Jalankan training → log metrik tertulis ke `runs/ronde-N.json`
3. Commit log + tag: `git tag round-N-heldout-X.XX`

**Revert:** `git checkout <tag>` → konfigurasi ronde sebelumnya kembali utuh
→ jalankan ulang. Setiap state bisa direproduksi dari tag + config + seed.

**Masa depan (pengaman RSI):** saat agen mulai memodifikasi dirinya sendiri,
git = audit trail + mekanisme rollback — setiap self-modification adalah commit
yang bisa direview dan dibatalkan (prinsip archive Darwin Gödel Machine).
