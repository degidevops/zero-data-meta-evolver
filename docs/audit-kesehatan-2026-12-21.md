# Laporan Audit Kesehatan & Rencana Perbaikan — zero-data-meta-evolver

- **Tanggal:** 2026-12-21
- **Objek:** commit `5e0b8c3` (cabang `main`) — 50 berkas ter-track, 14 modul Python (3.189 baris), 2 notebook, 17 log run
- **Sumber audit (dua, independen, objek sama):**
  1. **Audit internal** — 6 modul paralel (core pipeline; JEPA; sync+verifier+keamanan; notebook; spec vs kode; data runs+git hygiene). Verifikasi empiris probe pada verifier ( TemporaryDirectory, tanpa jaringan).
  2. **Laporan eksternal** — `Laporan_Pemeriksaan_zero-data-meta-evolver.pdf` (14 halaman, agent lain, 2026-12-20): tinjauan statis + uji fungsional (200 referensi lulus 100% hidden test; timeout bekerja; matematika jepa_metrics tepat; 8/8 klaim README terverifikasi).
- **Vonis gabungan:** **SEHAT — LOLOS DENGAN CATATAN.** 0 critical; 11 major internal + 2 major eksternal (1 konvergen, 1 baru); data runs 100% konsisten; tidak ada temuan yang menggugurkan hasil Fase 0 (ronde 1–11 + run JEPA valid). Setelah batch 1–3 selesai, tidak ada hambatan arsitektural menuju JEPA-T1/T2.

---

## 1. Temuan terkonsolidasi (dedup lintas dua audit)

### Major — Batch 1: Keamanan verifier (`src/verifier.py`)

> Konteks: kode yang dieksekusi adalah buatan model sendiri (bukan penyerang eksternal),
> tapi verifier = satu-satunya sumber kebenaran; satu kandidat jahil bisa menjadi winner
> palsu di `dataset_accum` dan meracuni latih RFT + verdict JEPA-T2.

| ID | Temuan | Bukti | Status |
|----|--------|-------|--------|
| C1 | PASS palsu via tulis-uang `cases.json`: runner `exec_module` kode solusi SEBELUM membaca cases.json; kedua file di direktori sama yang writable | Empiris: `solve(x): return x` (expected asli 999/1000) → passed=True 2/2 | ✅ fix(verifier) 2026-12-21 |
| C2 | Verdict dipalsukan stdout: parser mengambil baris JSON apa pun dari stdout TANPA cek returncode; solusi cetak JSON palsu + `os._exit(0)` saat import → lolos | Empiris: 2/2 "passed" pdhl kedua test asli gagal | ✅ fix(verifier) 2026-12-21 |
| C3 | Subprocess mewarisi SEMUA env: `GITHUB_TOKEN`/`HF_TOKEN` (di-set notebook) terbaca kode solusi dalam 1 baris; plus jaringan penuh, tulis file di mana pun | Empiris (secret palsu): nilai env & file absolut terbaca/dikembalikan solusi | ✅ fix(verifier) 2026-12-21 |
| M2* | Strict-tipe satu arah: `expected bool` wajib `got bool`, tapi `expected=1` lolos terhadap `got=True` (`True == 1`) | Kode `verifier.py` RUNNER_SRC; *mengoreksi klaim "Sehat" audit internal sebelumnya* | ✅ fix(verifier) 2026-12-21 |
| Cm1 | Cucu proses (fork solusi) selamat dari kill timeout — `subprocess.run` hanya membunuh anak langsung | Empiris: `sleep(8)` yang di-spawn hidup 2 dtk setelah parent dibunuh | ✅ fix(verifier) 2026-12-21 |
| Cm2 | Test-suite kosong → `0 == 0` → passed otomatis | Analisis kode | ✅ fix(verifier) 2026-12-21 |
| Cm3 | `except SyntaxError` saja pada `compile()`: null bytes → `ValueError` di Python <3.14 (Colab lama) tak tertangkap → crash ronde | SUSPECTED (tergantung versi Python) | ✅ fix(verifier) 2026-12-21 |
| Cm4 | Penulisan file temp verifier tanpa `encoding="utf-8"` (inkonsisten disiplin e7bcfa9) | Kode | ✅ fix(verifier) 2026-12-21 |
| Cm5 | Stdout runner tanpa batas (print-loop patologis) — RLIMIT_AS hanya mode `full` | Kode | ✅ fix(verifier) 2026-12-21 |

**Fix Batch 1 (semua di `src/verifier.py`):** hidden tests dikirim via **STDIN** dan dimuat runner SEBELUM `exec_module` (cases.json tidak pernah menyentuh disk → C1 mati struktural; solusi tak bisa membaca expected dari disk karena stdin sudah dikuras sebelum exec); gate `returncode == 0` + parse **hanya baris terakhir** + skema verdict ketat (C2); env minimal `PATH/HOME/LANG/TMPDIR/PYTHONIOENCODING` (C3); `RLIMIT_NPROC` + `start_new_session=True` + `os.killpg` saat timeout (Cm1); guard suite kosong (Cm2); `except (SyntaxError, ValueError)` (Cm3); encoding utf-8 (Cm4); cap stdout 1 MB (Cm5); strict-tipe dua arah (M2).
**Sisa risiko yang DITERIMA di level MVP+ (dokumentasi):** solusi yang sengaja merusak di dalam proses runner (monkey-patch perbandingan) tidak bisa dihentikan in-process; tuntasnya = pisah proses eksekusi/penilaian atau container/gVisor — **sudah direncanakan spec untuk Fase 1+** (docstring verifier + rekomendasi eksternal selaras).

### Major — Batch 2: Ketahanan pipeline + konsistensi input JEPA

| ID | Temuan | Lokasi | Status |
|----|--------|--------|--------|
| A1 | `save_accum` non-atomik (crash → file terpotong → `load_accum` json.loads telanjang gagal di SETIAP resume) + merge `load_accum + verified` TANPA dedup (crash pasca-merge → resume mengulang ronde → winner terduplikasi diam-diam) | `src/run_round.py:82-86`, `:314`, `:70-80` | ✅ Batch 2 |
| A2≡F1 | Training dilewati (verified kosong) → eval memuat **base model segar** dan dicatat sebagai hasil ronde r → gerbang collapse bandingkan base vs adapter prev → **COLLAPSE_WARNING palsu → loop berhenti permanen** | `src/run_round.py:320-337`, `:345`, `:448-455` | ✅ Batch 2 |
| A3 | `save_pretrained` multi-file non-atomik + `detect_start_round` hanya cek `adapter_model.safetensors` → direktori adapter parsial dianggap utuh; backup meng-upload folder parsial | `src/train_rft.py:167`; `src/sync.py:388-397` | ✅ Batch 2 |
| C4 | Restore gagal **diam-diam** (return False diabaikan; hanya exception yang dicatat) → mulai ronde 1 → `backup_checkpoints` overwrite TANPA syarat di HF/Drive → state remote sehat hilang dari pandangan (recoverable dari riwayat HF, tapi senyap) | `src/sync.py:379-381`; `src/run_round.py:433-437` | ✅ Batch 2 |
| F2≡P2 | `--fresh` menghapus checkpoints tapi TIDAK menyentuh `runs/` → `families_dead` bisa mewarisi riwayat lama (jalur nyata: crash setelah training sebelum tulis `ronde-{r}.json` + resume `--start-round r+1` → file lama `round r < r+1`, sig sama, terbaca);plus `--fresh` **diam-dima menimpa** `ronde-*.json` lama. Preseden: arsip manual `de792cf` sebelum run fresh 19 Des | `src/run_round.py:147-182`, `:423-428` | ✅ Batch 2 |
| M4 | `--fresh` ikut menghapus `candidates_accum.jsonl` (bahan latih JEPA-T2, ±0,4 MB/ronde) tanpa peringatan (backup HF ada, tapi senyap) | `src/run_round.py:425` | ✅ Batch 2 |
| P3 | **Mismatch `norm_code`:** jalur latih embed `norm_code(code)` (`run_round.py:294` → `train_jepa.py:74`), tapi `jepa_eval.py:75-85` embed `extract_code` **mentah** → distribusi input predictor beda train vs eval | `src/jepa_eval.py` | ✅ Batch 2 |

**Fix Batch 2:** `save_accum` atomik (`.tmp`+`os.replace`, pola `save_candidates`) + `load_accum` recovery per-baris dengan warning + dedup merge key `(instance_id, solution)` (A1); eval pakai adapter round terakhir yang ADA saat training dilewati + flag `no_new_data` + gerbang collapse hanya aktif bila ronde ini training (A2/F1); simpan adapter via `.partial`→rename + `detect_start_round` wajib `adapter_config.json` DAN `adapter_model.safetensors` (A3); `restore_checkpoints` return tri-state (`restored/local/empty/failed`) + `run_round` skip backup remote bila `failed` (warning keras) + warning overwrite di `--fresh` (C4); `--fresh` auto-arsip `runs/ronde-*.json` + `log.md` → `runs/archive/fresh-<ts>/` + warning candidates_accum (F2/M4); `verifier.norm_code` dipakai jepa_eval sebelum embed (P3 — `norm_code` dipindah ke `verifier.py` agar tanpa rantai import berat).

**Verifikasi Batch 3 (2026-12-21):** `py_compile` OK; uji `model_tag` via AST-extract 5/5 (None/directori-kosong→`base`, sha16 determinan, sensitif isi). E2: record kandidat kini membawa `model_tag`+`families_sig`; definisi tag tunggal di `model_io.model_tag` (run_jepa `_model_tag` jadi alias — tag lintas modul identik). **Backfill:** record ronde 1–11 belum bertag — dapat di-backfill via join `ronde-(r-1).json` + sha adapter di HF bila korpus single-gen perlu diperluas; atau treat sebagai pra-E2 (exclude dari korpus T2). E1/E3/E4: perubahan teks spec (§5.5 aturan keputusan konjungsi + temperature scaling split-latih-only; §3.4 penegakan single-generasi; baseline 1.000/11 ronde).

**Verifikasi Batch 2 (2026-12-21):** `py_compile` 5 file OK; uji logika A1 via AST-extract `load_accum`/`save_accum` (tanpa torch): 4/4 lulus — roundtrip + tanpa `.tmp` tersisa, baris korup di-skip dengan warning (valid tetap utuh), file tak ada → `[]`, save menimpa bersih. Pemanggil `restore_checkpoints` lain (`run_jepa.py:93`, `notebooks/phase0_5.ipynb` sel 7) mengabaikan return → tri-state aman. Smoke run di Colab masih dibutuhkan untuk jalur GPU/sync sungguhan.

**Verifikasi Batch 4 (2026-12-21):** `py_compile` semua src OK; `unittest discover tests/` hijau (15 uji `jepa_metrics` + 3 uji guard FAMILIES — murni Python tanpa torch, juga jalan di CI GitHub Actions `.github/workflows/ci.yml`); `requirements.txt` ditulis; notebook `phase0_5.ipynb` D1/D2/D3 difix + `ast.parse` semua code cell OK; `logs/` dihapus dari git; `runs/jepa-smoke.json` dihapus; entri `.gitignore` ganda dihapus; tag anotasi `round-11-heldout` → `61f4eb3`; dokumen (README / fase0-hasil / spec / learnability) diperbarui & diregenerasi ke 11 ronde & 1743 solusi. **Sisa P4:** TIDAK ADA — LICENSE MIT dipilih pemilik 2026-12-21.

### Major — Batch 3: Spec + metadata (sebelum korpus tumbuh)

| ID | Temuan | Lokasi | Status |
|----|--------|--------|--------|
| E1 | Gate §5.5 ambigu: konjungsi/disjungsi holdout LOFO vs by-task tak terdefinisi → verdict bisa berbalik (bertentangan dengan prinsip anti-HARKing spec sendiri) | `docs/spec-jepa-t1-t2.md:197-201` | ✅ Batch 3 |
| E2 | Record kandidat TANPA `model_tag`/`families_sig` → tak bisa ditegakkan "encoder = adapter pembuat" (spec:91); `_fingerprint` mencampur generasi di bawah satu tag; **perlu sebelum korpus tumbuh** (backfill via join `ronde-(r-1).json` masih mungkin) | `src/run_round.py:279-286` | ✅ Batch 3 |
| E3 | Koherensi encoder: §3.4 ("encoder = adapter pembuat") vs §3.3 (harvest base); model aktif jenuh (±0,8% negatif) → gate "≥30% negatif" mustahil dari akumulasi in-loop | `docs/spec-jepa-t1-t2.md:91` vs `:75-82` | ✅ Batch 3 |
| E4 | Baseline "pass@1 beku 0.950" SALAH di spec — itu angka batch pra-fresh terarsip; run fresh berakhir **1.000** (fase0-hasil.md:45); "10 ronde" basi (kini 11) | `docs/spec-jepa-t1-t2.md:50`, `:101` | ✅ Batch 3 |
| P5 | Gerbang collapse (0.8× prev) tidak menangkap kemerosotan bertahap (tiap langkah ≥0.8×) — relevan Fase 1 (proposer berevolusi). Opsi desain: best-so-far / moving-average — **butuh keputusan pemilik** | `src/run_round.py:339-347` | ⬜ Batch 3 (opsional) |

### Minor — Batch 4: Higiene + somatis

| ID | Temuan | Status |
|----|--------|--------|
| P4 | LICENSE, `requirements.txt`, unit test jepa_metrics yang di-commit (`tests/`), CI lint+test ringan | ✅ LICENSE MIT + sisanya (commit 4d3988f + LICENSE) |
| M3 | Smoke JEPA tulis `runs/jepa-smoke.json` (runs riil, ikut ter-commit) padahal predictor smoke sudah dipisah `checkpoints_smoke` — inkonsisten konvensi `runs_smoke` | ✅ |
| M5 | `git tag` = 0; strategi tag `round-N-heldout` terdokumentasi tapi tak pernah dipraktikkan | ✅ |
| M6 | Folder `logs/` vestigial (hanya `.gitkeep`); entri `checkpoints/` ganda di `.gitignore` (baris 2 vs 23-24, negasi mati) | ✅ |
| M7 | Timestamp commit campur UTC (Colab) / WIB (lokal) — kosmetik | ⬜ |
| M8 | `per_fam` floor→min-1: `tasks_per_round < 20` tetap ≥20 tugas/ronde — aman tapi mengejutkan; dokumentasikan | ✅ |
| F-A | Guard urutan `FAMILIES` append-only (snapshot nama yang di-commit + assert/CI). **PENTING: JANGAN re-seed per-keluarga** — mengubah kolam eval beku seed-777 dan memutus komparabilitas ronde 1–11 + run JEPA | ✅ |
| B1 | `train_jepa.py:30` `load_accum` tanpa `encoding="utf-8"` (fix e7bcfa9 tak menyentuh file ini) | ✅ |
| B2 | `save_predictor` crash bila path tanpa komponen direktori | ✅ |
| B3 | Split berisi 1 item → predictor "terlatih" palsu diam-diam (guard hanya menangkap split kosong) | ✅ |
| B4/B5 | Docstring `resolve_adapter` ("path adapter" padahal direktori) & `vicreg_loss` ("gamma per-dim" padahal skalar) | ✅ |
| D1 | `phase0_5.ipynb` cell 13 baca `family_probe` di level salah (data di `eval.family_probe`) → probe tidak pernah tercetak + sel troubleshooting menyalahkan gejala | ✅ |
| D2 | Cell clone notebook dijalankan ulang di sesi sama → nested clone di dalam repo | ✅ |
| D3 | `HF_HOME` diset setelah `import transformers` (minor, negligible) | ✅ |
| F1 | `runs/fase0-hasil.md:44` "caesar mati 0-pass 20 ronde" → seharusnya 10 ronde (verifikasi `git show` batch-3) | ✅ |
| F3 | `jepa_eval.py:212` note hardcode "20 keluarga" padahal smoke 8 | ✅ |
| F5 | Dokumen stale pasca ronde 11 (README "10 ronde"/"30 ronde", fase0-hasil, learnability, spec:60 "1.567 baris") | ✅ |
| C-misc | `ZDME_HF_REPO` env diabaikan diam-diam (config selalu menang); `latest` backend drive ditulis tak pernah dibaca; guard restore hanya `dataset_accum` (candidates hilang → restore skip); returncode `git commit` tak dicek | ✅ |

---

## 2. Konvergensi dua audit (independen, hasil sama)

- **A2 ≡ F1** — base model dievaluasi saat skip training → collapse palsu. (Dua audit menemukan mandiri; fix selaras: eval adapter terakhir + status NO_NEW_DATA.)
- **Batas sandbox MVP** — audit internal (Cm1, C3 jaringan) ≡ eksternal M1 (docstring penulis sudah mengakui; container = Fase 1+).
- **`.gitignore` `checkpoints/` ganda** — internal F4 ≡ eksternal M6.
- **Integritas data** — keduanya memverifikasi: rantai accum persis r2–r11 (124→…→1743), `log.md` ↔ JSON cocok, 0 NaN, 0 secret di seluruh 48 commit history, repo 558 KiB tanpa bloat, lokal == origin.
- **Klaim README/baseline** — eksternal membuktikan 8/8 klaim terhadap bukti internal; audit internal memverifikasi fakta ronde-11 + run JEPA + aritmetika spec (300 tugas; 81,67% ≈ 81,7%; ΣC(k,2)=1.236; predictor 1.053.184 param).
- **Referensi literatur spec** — keduanya nyata & cocok: arXiv 2605.15394 (JEPA audit, Bonferroni α/k) & 2509.14252 (LLM-JEPA, LeCun/Balestriero).

## 3. Yang hanya ditemukan audit internal (dilewatkan eksternal)

Uji fungsional eksternal menguji **jalur jujur** (kode salah → ditolak; infinite loop → timeout) — tidak menguji **tamper adversarial**. Jadi: C1/C2/C3 (exploit verifier, terbukti empiris), A1 (save_accum), A3 (adapter parsial), C4 (restore senyap), E1–E4 (gap spec + baseline salah), minor B/D/F tetap berdiri dan masuk rencana fix.

## 4. Verifikasi eksternal yang mengoreksi audit internal

- **M2**: klaim "Sehat — strict-bool cegah True==1" audit internal **berlebih**; cek strict hanya satu arah. Dampak praktis nyaris nol untuk keluarga saat ini (tidak ada family dengan expected int yang rawan bool). Diterima → masuk Batch 1.
- **F2 dengan nuansa**: jalur "warisan murni" sebagian besar terlindung secara *kebetulan* (filter `round >= current_round` + urutan overwrite saat fresh run berjalan); yang tetap nyata = jalur crash-resume sempit + **silent overwrite** riwayat `ronde-*.json`. Fix auto-arsip tetap diambil (murah, benar, preseden `de792cf`).

## 5. Rencana eksekusi & tracking

| Batch | Isi | Verifikasi | Status |
|-------|-----|------------|--------|
| 1 | Keamanan verifier (C1-C3, M2, Cm1-Cm5) — `src/verifier.py` saja | uji lokal murni-Python (tanpa torch): pass/wrong/tamper-stdout/env-bocor/suite-kosong/timeout-killpg/strict-tipe | ✅ 18/18 uji lokal lulus |
| 2 | Ketahanan + konsistensi (A1, A2/F1, A3, C4, F2/M4, P3) | `py_compile` semua + uji纯 logika yang bisa dijalankan lokal; smoke run di Colab | ✅ |
| 3 | Spec + metadata (E1–E4; P5 menunggu keputusan pemilik) + `model_tag`/`families_sig` di record kandidat | review teks spec; smoke untuk field baru | ✅ b552228 |
| 4 | Higiene + minor (P4, M3, M5, M6, M8, F-A guard, B1–B5, D1–D3, F1/F3/F5, C-misc) | py_compile + jalankan test | ✅ |

Setiap batch = satu commit (prefiks `fix(...)`/`docs:`/`chore:`) + push; dokumen ini diperbarui statusnya per batch.

**Urutan dependency:** Batch 1 → 2 → 3 sebelum implementasi JEPA-T1/T2 (gerbang audit). Batch 4 boleh paralel setelah Batch 2.

## 6. Batasan audit

- Lingkungan Termux tanpa torch/GPU: jalur `model_io/train_rft/train_jepa/jepa_head/evaluate` diaudit statis (kedua audit sepakat); eksekusi nyata = smoke run Colab.
  **TERRESOLVED 2026-12-23:** smoke JEPA-T1 Colab LOLUS 5 ronde (T4, fp16) — eksekusi nyata GPU jalur `run_round → train_rft → JepaTrainer → predictor.pt → field jepa JSON` (fix device predictor `93fa1e7`). Environment lokal pindah Termux → Windows (tetap tanpa torch; 94/94 test murni-Python hijau + CI `.github/workflows/ci.yml`).
- File data `checkpoints/` (dataset_accum, candidates_accum, adapter) tidak ada di repo — diaudit lewat jalur kode + rekonsiliasi aritmetika `runs/*.json`.
- Laporan eksternal tersedia sebagai PDF di `~/storage/downloads/Laporan_Pemeriksaan_zero-data-meta-evolver.pdf` (teksnya telah diekstrak untuk cross-check; file scratch dihapus).
