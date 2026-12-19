# Zero-Data Meta-Evolver

Proyek: model yang berevolusi sendiri di **level meta** — tanpa data eksternal,
agnostik domain (verifier = eksekusi kode), compute gratis (Colab/Kaggle T4).
Base model: Qwen3-0.6B (muat di T4 16GB).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/degidevops/zero-data-meta-evolver/blob/main/notebooks/phase0.ipynb)
[![Run on Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/degimaru/zero-data-meta-evolver-fase-0)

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
notebooks/    notebook Fase 0 — SATU file untuk Colab & Kaggle (phase0.ipynb)
              + kernel-metadata.json untuk push badge Kaggle (kaggle kernels push)
runs/         LOG per ronde (JSON/teks) — DI-COMMIT ke git
checkpoints/  bobot model — TIDAK masuk git (lihat .gitignore)
```

## Cara menjalankan (Fase 0 — Colab atau Kaggle)

Satu file notebook yang sama: `notebooks/phase0.ipynb` (metadata-nya menyetel T4 +
internet untuk Kaggle; Colab membaca badge-nya langsung dari GitHub).

**Colab:**
1. Klik badge **Open In Colab** di atas (atau buka langsung:
   https://colab.research.google.com/github/degidevops/zero-data-meta-evolver/blob/main/notebooks/phase0.ipynb)
2. **Runtime → Change runtime type → Accelerator: T4 GPU**
3. Set secret `GITHUB_TOKEN` + `HF_TOKEN` di panel 🔑 (Secrets) sidebar kiri

**Kaggle:**
- Kalau *setup sekali jalan* di bawah sudah pernah dilakukan → cukup klik badge
  **Kaggle** di atas (kernel sudah ada di Kaggle dengan T4 + internet ter-set),
  lalu `Add-ons` → `Secrets`: tambah `GITHUB_TOKEN` + `HF_TOKEN` (nama persis),
  **centang attach ke notebook**.
- Belum? `New Notebook` → `Upload` → pilih `notebooks/phase0.ipynb` dari repo
  (Kaggle tidak bisa membuka notebook langsung dari URL GitHub). Metadata sudah
  menyetel **Accelerator: GPU T4** + **Internet: ON** — pastikan keduanya aktif
  di `Session options` (panel kanan).

### Setup sekali jalan: badge Kaggle (opsional)

Kaggle tidak punya mekanisme "buka notebook dari GitHub" seperti Colab, tapi
notebook-nya bisa di-push **sekali** ke Kaggle sehingga punya link permanen —
badge **Kaggle** di atas README lalu bisa diklik satu langkah seperti badge
Colab. Dari mesin mana pun yang ada `git` + Python:

1. kaggle.com → **Account** → *Create New API Token* → obtain `kaggle.json`;
   taruh di `~/.kaggle/kaggle.json` (Linux/macOS) atau
   `%USERPROFILE%\.kaggle\kaggle.json` (Windows)
2. `pip install kaggle`
3. Kalau username Kaggle-mu bukan `degimaru`, edit field `id` di
   `notebooks/kernel-metadata.json` (slug harus sama dengan title yang
   di-lowercase + tanda hubung; `machine_shape` sudah `NvidiaTeslaT4`,
   GPU + internet aktif)
4. `kaggle kernels push -p notebooks` — push pertama sekaligus menjalankan
   kernel (tambahkan `--no-run` kalau hanya ingin menyimpan versi)

Kernel akan tinggal di
https://www.kaggle.com/code/degimaru/zero-data-meta-evolver-fase-0 —
notebook-nya me-clone `src/` segar dari GitHub setiap run, jadi update kode
selalu ikut; hanya perubahan *notebook*-nya sendiri yang perlu push ulang
(ulangi langkah 4).

**Kedua platform:** jalankan sel dari atas: cek GPU → clone repo → install →
**setup sinkronisasi** (token dibaca otomatis: env → Kaggle/Colab Secrets →
input manual) → **smoke test** (~5 menit, verifikasi seluruh pipeline dgn angka
kecil) → run riil 5 ronde (~60–120 menit). Selesai — **tidak perlu kirim
apa-apa**: log (`runs/`) ter-push otomatis ke GitHub tiap ronde, checkpoint
di-backup ke Hugging Face Hub tiap ronde.

### Sinkronisasi otomatis & ketahanan terhadap reset sesi

- **Log per ronde** (`runs/log.md` + `runs/ronde-N.json`) → auto commit + push ke
  GitHub tiap ronde (butuh `GITHUB_TOKEN`, scope *Contents: read/write* pada repo ini).
- **Checkpoint** (`dataset_accum.jsonl` + `checkpoints/round-N/`) → auto backup tiap
  ronde ke **Hugging Face Hub** (repo privat `degimaru/zdme-checkpoints` — sudah
  di-set di `configs/phase0.json`, backend `hf`, dibuat otomatis bila belum ada;
  butuh `HF_TOKEN` di Colab/Kaggle atau login `huggingface-cli` di mesin lokal).
  Google Drive tidak lagi dipakai (menghemat kuota Drive; backend `auto`/`drive`
  masih tersedia di `src/sync.py` bila diperlukan).
- **Colab/Kaggle reset atau sesi terputus?** Ulangi sel 1–5 (di Kaggle repo
  di-clone ulang karena `/kaggle/working` ter-wipe), jalankan ulang sel run yang
  sama — state dipulihkan dari HF Hub dan training **lanjut dari ronde terakhir**
  (auto-resume; `--start-round N` untuk manual, `--fresh` untuk mulai bersih).
- Catatan Kaggle: cache model HF dialihkan ke `/kaggle/temp` (scratch sesi) agar
  output *Save Version* tidak bengkak ~1.2 GB; kuota GPU gratis ±30 jam/minggu
  (satu run 5 ronde ±2–4 jam); GPU/kuota penuh butuh phone verification akun.
- Semua sync bersifat *best-effort*: gagal koneksi/token tidak pernah menghentikan
  training. Smoke test memakai `runs_smoke/` + `checkpoints_smoke/` dan tidak sync.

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
| `src/taskgen.py` | kolam tugas parametrik: 20 keluarga (ref impl + generator hidden tests, deterministik) |
| `src/verifier.py` | ekstrak kode dari output model → sandbox subprocess (timeout, limit memori) → hidden tests → reward biner |
| `src/model_io.py` | muat Qwen3 (auto bf16/fp16 — T4 jatuh ke fp16), chat template, generate batch |
| `src/train_rft.py` | RFT: LoRA SFT dgn label masking — model hanya belajar dari solusi terverifikasi |
| `src/evaluate.py` | evaluasi held-out beku: pass@1 (greedy) & pass@k (sampling) + breakdown per keluarga |
| `src/run_round.py` | orkestrasi ronde: sample → generate → verifikasi → akumulasi dataset (balance cap) → train → eval → log + gerbang anti-collapse + gerbang keluarga mati |
| `src/sync.py` | sinkronisasi per ronde: push log ke GitHub + backup/restore checkpoint (Drive/HF Hub, repo dibuat otomatis) + deteksi auto-resume |

Safeguard anti-collapse Fase 0: hanya solusi terverifikasi eksekusi (bukan penilaian
diri model), cap + balance dataset per keluarga, kolam eval beku tak pernah dipakai
train, dan gerbang collapse menghentikan loop bila pass@1 turun >20%.

Gerbang keluarga mati (`dead_family_gate` di config): keluarga tugas dengan pass rate
0 di semua riwayat ronde tidak di-sample lagi (menghemat generasi sia-sia), dengan
slot retest penuh tiap `retest_every` ronde supaya tetap ada kesempatan bangkit
(setelah prompt/deskripsi keluarga diperbaiki, riwayat lama otomatis tidak berlaku —
dideteksi lewat `families_sig`). Kolam eval tidak terpengaruh: keluarga mati tetap
dievaluasi.

## Strategi git: log & revert

**Yang masuk git:** kode, konfigurasi, log run (`runs/`), catatan keputusan.
**Yang tidak:** bobot model (`.gguf/.safetensors/.pt` — besar; disimpan di
Colab/Kaggle atau Hugging Face Hub). Adapter LoRA kecil: path + hash-nya
dicatat di log run, bukan file-nya.

**Alur per ronde latihan:**
1. Commit semua perubahan kode/konfigurasi
2. Jalankan training → log metrik tertulis ke `runs/ronde-N.json`
   (di Colab: otomatis di-commit & push per ronde oleh `src/sync.py` —
   commit dengan nama `colab-auto-sync`)
3. Commit log + tag: `git tag round-N-heldout-X.XX` (tag dibuat setelah analisis,
   bukan oleh auto-sync)

**Revert:** `git checkout <tag>` → konfigurasi ronde sebelumnya kembali utuh
→ jalankan ulang. Setiap state bisa direproduksi dari tag + config + seed.

**Masa depan (pengaman RSI):** saat agen mulai memodifikasi dirinya sendiri,
git = audit trail + mekanisme rollback — setiap self-modification adalah commit
yang bisa direview dan dibatalkan (prinsip archive Darwin Gödel Machine).
