# Zero-Data Meta-Evolver

Proyek: model yang berevolusi sendiri di **level meta** — tanpa data eksternal,
agnostik domain (verifier = eksekusi kode), compute gratis (Colab/Kaggle T4).
Base model: Qwen3-0.6B (muat di T4 16GB).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/degidevops/zero-data-meta-evolver/blob/main/notebooks/phase0_colab.ipynb)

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

## Cara menjalankan (Fase 0 di Colab)

1. Klik badge **Open In Colab** di atas (atau buka langsung:
   https://colab.research.google.com/github/degidevops/zero-data-meta-evolver/blob/main/notebooks/phase0_colab.ipynb)
   — notebook dimuat langsung dari GitHub, tidak perlu upload manual
2. **Runtime → Change runtime type → Accelerator: T4 GPU**
3. Jalankan sel dari atas: cek GPU → clone repo → install → **smoke test** (~5 menit,
   verifikasi seluruh pipeline dgn angka kecil) → run riil 5 ronde (~50–90 menit)
4. Selesai: download `fase0_artifacts.zip` (runs/ + checkpoints/) dan kirim balik —
   log di-commit ke repo ini, lalu dianalisis per keluarga tugas

CLI manual (Linux/GPU mana pun):

```bash
pip install "transformers>=4.51" peft accelerate
python -m src.run_round --config configs/phase0.json --smoke  # cek pipeline
python -m src.run_round --config configs/phase0.json          # 5 ronde
python -m src.run_round --rounds 5 --start-round 3            # resume
```

### Modul pipeline

| File | Peran |
|---|---|
| `src/taskgen.py` | kolam tugas parametrik: 15 keluarga (ref impl + generator hidden tests, deterministik) |
| `src/verifier.py` | ekstrak kode dari output model → sandbox subprocess (timeout, limit memori) → hidden tests → reward biner |
| `src/model_io.py` | muat Qwen3 (auto bf16/fp16 — T4 jatuh ke fp16), chat template, generate batch |
| `src/train_rft.py` | RFT: LoRA SFT dgn label masking — model hanya belajar dari solusi terverifikasi |
| `src/evaluate.py` | evaluasi held-out beku: pass@1 (greedy) & pass@k (sampling) + breakdown per keluarga |
| `src/run_round.py` | orkestrasi ronde: sample → generate → verifikasi → akumulasi dataset (balance cap) → train → eval → log + gerbang anti-collapse |

Safeguard anti-collapse Fase 0: hanya solusi terverifikasi eksekusi (bukan penilaian
diri model), cap + balance dataset per keluarga, kolam eval beku tak pernah dipakai
train, dan gerbang collapse menghentikan loop bila pass@1 turun >20%.

## Strategi git: log & revert

**Yang masuk git:** kode, konfigurasi, log run (`runs/`), catatan keputusan.
**Yang tidak:** bobot model (`.gguf/.safetensors/.pt` — besar; disimpan di
Colab/Kaggle atau Hugging Face Hub). Adapter LoRA kecil: path + hash-nya
dicatat di log run, bukan file-nya.

**Alur per ronde latihan:**
1. Commit semua perubahan kode/konfigurasi
2. Jalankan training → log metrik tertulis ke `runs/ronde-N.json`
3. Commit log + tag: `git tag round-N-heldout-X.XX`

**Revert:** `git checkout <tag>` → konfigurasi ronde sebelumnya kembali utuh
→ jalankan ulang. Setiap state bisa direproduksi dari tag + config + seed.

**Masa depan (pengaman RSI):** saat agen mulai memodifikasi dirinya sendiri,
git = audit trail + mekanisme rollback — setiap self-modification adalah commit
yang bisa direview dan dibatalkan (prinsip archive Darwin Gödel Machine).
