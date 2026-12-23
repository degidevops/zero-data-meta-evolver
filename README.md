# Zero-Data Meta-Evolver

Proyek: model yang berevolusi sendiri di **level meta** — tanpa data eksternal,
agnostik domain (verifier = eksekusi kode), compute gratis (Colab/Kaggle T4).
Base model: Qwen3-0.6B (muat di T4 16GB).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/degidevops/zero-data-meta-evolver/blob/main/notebooks/phase0.ipynb)

## Roadmap

- **Fase 0 (MVP) — ✅ SELESAI** (ditutup 2026-12-19):
  loop self-play tanpa data:
  proposer (tugas kode + unit test) → solver (Qwen3-0.6B, 4-8 sampel) →
  verifier (eksekusi sandbox, reward biner) → learner (RFT + LoRA) →
  evaluasi held-out. Sukses = skor held-out naik antar ronde tanpa collapse —
  **tercapai**: run fresh 11 ronde (~6 jam di T4), eval pass@1 0.915 → 1.000
  tanpa collapse (1.000 bertahan 6 ronde berturut-turut); total 31 ronde terbukti
  di 4 batch. Detail + bukti: `runs/fase0-hasil.md`; analisis per keluarga:
  `runs/learnability-fase0.md`.
- **Fase 0.5 — "Naluri" (JEPA-flavored latent predictor)** — dibangun di atas
  data Fase 0: predictor laten kecil (~1M param) yang memprediksi *embedding*
  solusi dari *spec* tugas (loss cosine + VICReg; encoder = Qwen3-0.6B + adapter
  ronde terakhir, beku). Evaluasi di kolam eval beku: sample AUC (gerbang ≥ 0.70)
  + rerank hit@1/@2 vs baseline acak. Jalankan via `notebooks/phase0_5.ipynb`
  (dual-platform, pola sama dengan Fase 0).
- **Fase 1** — proposer ikut berevolusi (reward learnability, pola Absolute Zero).
  Predictor Fase 0.5 = komponen "naluri" untuk meta-planner. Data learnability
  awal (11 ronde fresh): `runs/learnability-fase0.md`.
- **Fase 2** — layer meta: evolusikan strategi belajar/cari itu sendiri.
  Jangkar anti-sirkular: kolam tugas held-out beku, benchmark eksternal hanya
  untuk pengukuran, uji lintas-environment (pola DiscoRL).

Rujukan: Absolute Zero (arXiv:2505.03335), DiscoRL (Nature s41586-025-09761-x),
Darwin Gödel Machine (arXiv:2505.22954), AlphaEvolve (arXiv:2506.13131),
Recursa (arXiv:2611.04035), Waiting for Gödel (arXiv:2612.06167).

## Struktur repo

```
src/          kode pipeline (Fase 0: proposer, solver, verifier, learner, eval;
              Fase 0.5: jepa_head, train_jepa, jepa_eval, run_jepa, jepa_metrics)
configs/      konfigurasi run (phase0.json, jepa.json — model, hyperparameter, task pool)
notebooks/    notebook dual-platform Colab & Kaggle (phase0.ipynb, phase0_5.ipynb)
runs/         LOG per ronde (JSON/teks) + hasil jepa-*.json — DI-COMMIT ke git
checkpoints/  bobot model + cache embedding + predictor.pt — TIDAK masuk git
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
1. `New Notebook` → `Upload` → pilih `notebooks/phase0.ipynb` dari repo
   (Kaggle tidak bisa membuka notebook langsung dari URL GitHub)
2. Metadata sudah menyetel **Accelerator: GPU T4** + **Internet: ON** — pastikan
   keduanya aktif di panel kanan (`Session options`)
3. `Add-ons` → `Secrets`: tambah `GITHUB_TOKEN` + `HF_TOKEN` (nama persis),
   **centang attach ke notebook**

**Kedua platform:** jalankan sel dari atas: cek GPU → clone repo → install →
**setup sinkronisasi** (token dibaca otomatis: env → Kaggle/Colab Secrets →
input manual) → **smoke test** (~5 menit, verifikasi seluruh pipeline dgn angka
kecil) → run riil 5 ronde (~60–120 menit). Selesai — **tidak perlu kirim
apa-apa**: log (`runs/`) ter-push otomatis ke GitHub tiap ronde, checkpoint
di-backup ke Hugging Face Hub tiap ronde.

### Sinkronisasi otomatis & ketahanan terhadap reset sesi

- **Log per ronde** (`runs/log.md` + `runs/ronde-N.json`) → auto commit + push ke
  GitHub tiap ronde (butuh `GITHUB_TOKEN`, scope *Contents: read/write* pada repo ini).
- **Checkpoint** (`dataset_accum.jsonl` + `candidates_accum.jsonl` + `checkpoints/round-N/`) → auto backup tiap
  ronde ke **Hugging Face Hub** (repo privat `degimaru/zdme-checkpoints` — sudah
  di-set di `configs/phase0.json`, backend `hf`, dibuat otomatis bila belum ada;
  butuh `HF_TOKEN` di Colab/Kaggle atau login `huggingface-cli` di mesin lokal).
  Google Drive tidak lagi dipakai (menghemat kuota Drive; backend `auto`/`drive`
  masih tersedia di `src/sync.py` bila diperlukan).
- **Log kandidat** (`candidates_accum.jsonl`, flag `log_candidates` di config) → tiap
  ronde menyimpan SEMUA solusi yang dihasilkan (lulus & gagal) + verdict verifier —
  bahan latih prediktor lulus/gagal (rencana JEPA-T2). Solusi gagal TIDAK masuk
  dataset RFT; file ini tumbuh ±0,4 MB/ronde dan ikut di-backup/restore.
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

## Cara menjalankan (Fase 0.5 — "Naluri" / JEPA)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/degidevops/zero-data-meta-evolver/blob/main/notebooks/phase0_5.ipynb)

Satu notebook yang sama (`notebooks/phase0_5.ipynb`, dual-platform Colab/Kaggle —
cara buka & setup secret persis seperti Fase 0 di atas). **Prasyarat: punya data
Fase 0** — `checkpoints/dataset_accum.jsonl` lokal, atau dipulihkan otomatis dari
HF Hub (butuh `HF_TOKEN`; adapter + predictor juga ikut dipulihkan).

Alur: embed spec+solusi terverifikasi (di-cache; cache otomatis invalid saat
adapter berubah — `model_tag` = model + sha adapter) → latih predictor laten
(30 epoch, menit di T4) → evaluasi kolam eval beku 20×10×8 sampel → verdict
(gerbang: sample AUC ≥ 0.70 dan rerank hit@1 > acak) → push `runs/jepa-*.json`
ke GitHub + backup `predictor.pt` (~1 MB) ke HF Hub.

```bash
python -m src.run_jepa --config configs/jepa.json --smoke    # cek pipeline (~5–10 menit)
python -m src.run_jepa --config configs/jepa.json            # run penuh (~30–60 menit T4)
python -m src.run_jepa --config configs/jepa.json --skip-train  # evaluasi ulang predictor lama
```

Resource: jauh lebih ringan dari ronde RFT penuh (predictor ~1M param; tahap termahal
generasi+verifikasi 1.600 sampel). Colab tidak mampu? Jalankan notebook yang sama di
Kaggle — data dipulihkan dari HF Hub, hanya cache embedding yang dibangun ulang.

### Modul pipeline

| File | Peran |
|---|---|
| `src/taskgen.py` | kolam tugas parametrik: 20 keluarga (ref impl + generator hidden tests, deterministik) |
| `src/verifier.py` | ekstrak kode dari output model → sandbox subprocess (timeout, limit memori) → hidden tests → reward biner |
| `src/model_io.py` | muat Qwen3 (auto bf16/fp16 — T4 jatuh ke fp16), chat template, generate batch |
| `src/train_rft.py` | RFT: LoRA SFT dgn label masking — model hanya belajar dari solusi terverifikasi |
| `src/evaluate.py` | evaluasi held-out beku: pass@1 (greedy) & pass@k (sampling) + breakdown per keluarga |
| `src/run_round.py` | orkestrasi ronde: sample → generate → verifikasi → akumulasi dataset (balance cap) → log kandidat opsional (`log_candidates`) → train → eval → log + gerbang anti-collapse + gerbang keluarga mati |
| `src/sync.py` | sinkronisasi per ronde: push log ke GitHub + backup/restore checkpoint (Drive/HF Hub, repo dibuat otomatis) + deteksi auto-resume + backup/restore `predictor.pt` Fase 0.5 |
| `src/jepa_head.py` | *Fase 0.5*: encoder beku (mean-pool L2-normal) + `Predictor` MLP ~1M param + loss cosine & VICReg |
| `src/train_jepa.py` | *Fase 0.5*: cache embedding (fingerprint = data + model/adapter sha), split holdout stratified, latih predictor |
| `src/jepa_eval.py` | *Fase 0.5*: generasi+verifikasi kolam eval beku → sample AUC, rerank hit@k vs acak, task AUC, probe keluarga LOFO |
| `src/jepa_metrics.py` | *Fase 0.5*: metrik murni-Python (AUC rank, hit@k, hipergeometrik, Spearman) — bisa diuji tanpa torch |
| `src/run_jepa.py` | *Fase 0.5*: CLI orkestrasi latih+eval + verdict gerbang + sync |
| `src/probe_fresh.py` | *JEPA-T1*: probe tugas segar (seed 4242, read-only) — pass@1/pass@k base±adapter + learning gain + proyeksi yield negatif vs gate data §3.3 (jalur run-fresh vs bootstrap harvest) |

Safeguard anti-collapse Fase 0: hanya solusi terverifikasi eksekusi (bukan penilaian
diri model), cap + balance dataset per keluarga, kolam eval beku tak pernah dipakai
train, dan gerbang collapse menghentikan loop bila pass@1 turun >20%.

Gerbang keluarga mati (`dead_family_gate` di config): keluarga tugas dengan pass rate
0 di semua riwayat ronde tidak di-sample lagi (menghemat generasi sia-sia), dengan
slot retest penuh tiap `retest_every` ronde supaya tetap ada kesempatan bangkit
(setelah prompt/deskripsi keluarga diperbaiki, riwayat lama otomatis tidak berlaku —
dideteksi lewat `families_sig`). Kolam eval tidak terpengaruh: keluarga mati tetap
dievaluasi.

### Probe tugas segar (diagnostik JEPA-T1 — sebelum komit run fresh)

Sebelum komit kuota Colab ~2 jam untuk run fresh 1→5, estimasi hasil model pada
tugas yang **belum pernah dilihat** (seed segar 4242 — beda dari seed latih dan
kolam beku 777):

```bash
python -m src.probe_fresh --config configs/phase0.json                    # base saja
python -m src.probe_fresh --config configs/phase0.json --adapter latest   # + learning gain
```

Read-only (tidak menyentuh `candidates_accum`/`dataset_accum`, tidak sync) →
laporan ke `runs/probe-fresh-<ts>.json`. Keluaran: pass@1/pass@k + yield negatif
per keluarga, learning gain (base vs adapter — metrik primer ablation T1), dan
proyeksi vs gate data T2 §3.3 lewat dua jalur: (a) run fresh N ronde, (b) harvest
bootstrap. Detail: `docs/spec-jepa-t1-t2.md` §3.3/§4.5.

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

## Lisensi

[MIT](LICENSE) © 2026 degidevops — bebas dipakai, dimodifikasi, dan didistribusikan
tanpa garansi apa pun.
