# Handoff — JEPA-T1 (titik resume)

> Dokumen "resume di sini" untuk sesi berikutnya. Terakhir diperbarui **2026-12-23** (catatan fix device predictor sebelum smoke; fix sebelumnya `15a4e24`).
> Baca pelengkap: `docs/spec-jepa-t1-t2.md` (spesifikasi APPROVED, §4 = T1, §11 = keputusan user) dan `docs/audit-kesehatan-2026-12-21.md` (laporan audit + tracking P1–P4).

---

## 1. Snapshot kondisi

- **HEAD:** `15a4e24` (main, sudah di-push, working tree bersih).
- **Environment lokal:** Termux Android — `python3` + `git` ada; **TANPA torch, TANPA GPU**. Jadi kode torch **tidak bisa diuji lokal** → selalu smoke via Colab. Logika murni-Python bisa di-unit-test lokal (suite saat ini **66 test hijau**: 18 `test_jepa_metrics` + 48 `test_jepa_t1`).
- **Model:** `Qwen/Qwen3-0.6B`. **T4 = fp16** (terverifikasi ronde 11; ronde 1–10 historis jalan bf16-emulasi, valid numerik).
- **Fitur pipeline:** loop RFT "zero-data" — Qwen3-0.6B + LoRA belajar menulis fungsi Python hanya dari solusi sendiri yang lolos verifier (sandbox `src/verifier.py`, reward biner). Kolam eval beku (`taskgen.make_pool(seed=777)`) tak pernah masuk data latih.

### Yang SUDAH selesai & teruji
| Item | Status |
|---|---|
| Audit kesehatan repo (3 auditor + reducer) | ✅ `docs/audit-kesehatan-2026-12-21.md` — 0 critical, 26 major, 24 minor; vonis "layak dijalankan" |
| Batch 1–4 perbaikan audit (verifier, pipeline, spec/metadata, hygiene, docs, LICENSE) | ✅ commit `7851fae`→`3f27648` |
| Spec JEPA-T1/T2 **APPROVED** + keputusan user Q1–Q6 | ✅ `docs/spec-jepa-t1-t2.md` §11, commit `f95896f` |
| **JEPA-T1 core (murni Python)** `src/jepa_t1.py` + `tests/test_jepa_t1.py` | ✅ commit `f119b3b` — 48 test T1 |
| **JEPA-T1 integrasi torch** — `JepaTrainer` + `embed_views` + `span_pool`/`rep_scale` + config (default OFF) | ✅ commit `948da4f` — py_compile OK, **66/66 test hijau**, JSON valid. **Runtime torch BELUM diuji** (butuh GPU/Colab) |
| **Config smoke JEPA-T1** `configs/phase0_jepa_smoke.json` (jepa ON) | ✅ commit `15a4e24` — siap dijalankan di Colab |

**Ringkas:** seluruh kode JEPA-T1 (core Python + jembatan torch + config) **SELESAI ditulis & lolos statis/unit-test**. Satu-satunya yang belum: **bukti runtime di GPU** (smoke Colab). Itu langkah resume berikutnya.

---

## 2. Titik resume — smoke JEPA-T1 di Colab (LANGKAH BERIKUTNYA)

Jembatan torch sudah terpasang tapi **belum pernah dieksekusi di GPU** (lokal tanpa torch). Verifikasi integrasi end-to-end via `--smoke` (terisolasi: `runs_smoke`/`checkpoints_smoke`, tanpa sync, angka kecil). **Rekomendasi: pakai config smoke + `--smoke` penuh, bukan skrip terisolasi** — menguji jalur nyata `run_round → train_rft → JepaTrainer → simpan predictor → field jepa di JSON → eval`.

**Jalankan di Colab (setelah `git pull`):**
```bash
python -m src.run_round --config configs/phase0_jepa_smoke.json --smoke
```

**Checklist lulus smoke:**
1. **Tidak crash** sampai akhir ronde.
2. `checkpoints_smoke/round-1/jepa/predictor.pt` **ada** (payload `{state_dict, arch, meta}`).
3. `runs_smoke/ronde-1.json` punya field `jepa` dengan:
   - `jepa.enabled == true`
   - `jepa.lambda_final > 0` (λ1 sudah ramp setelah warmup — `--smoke` kunci `train.max_steps=4`, jadi `L_jepa` aktif ~3 step; cukup untuk bukti mekanisme jalan)
   - `jepa.rolled_back == false` (tidak ada deteksi kolaps)
   - `jepa.predictor_params` ≈ **1.05 juta** (Predictor 1024→512→… 2 layer)
   - `jepa.collapse.n_recorded` ≥ 0 — **catatan:** `CollapseMonitor` interval `std_log_every=5` step, jadi dengan `max_steps=4` monitor **tidak sempat fire** (expected). Jalur kolaps sudah 48 test lokal; jangan dianggap bug.

**Kalau crash:** tempel log-nya. Kemungkinan sumber error (urut probable): shape mask `span_pool` (prompt vs solusi), `predictor` belum ter-attach ke `model` sebelum optimizer Trainer dibangun, `rep_scale` pada batch `B<2`, atau `total_steps` salah saat `--smoke` override `max_steps`.

> **Fix statis pra-smoke (2026-12-23):** audit statis menemukan `Predictor` dibuat di `JepaTrainer.__init__` SETELAH `train_rft` memanggil `model.to(cuda)` — bobot predictor tertinggal di CPU padahal `z_A` di CUDA → `RuntimeError` device mismatch di `compute_loss` (tidak tertangkap 66 test lokal karena test hanya menguji logika murni-Python). Sudah diperbaiki: `self.predictor.to(next(self.model.parameters()).device)` di `src/train_rft.py` (dtype fp32 aman — autocast Trainer meng-cast op CUDA). py_compile OK + 66/66 test hijau.

**Setelah smoke lolos:** lanjut §3 (probe_fresh → docs → run fresh). **Jangan** langsung run fresh penuh sebelum smoke hijau.

---

## 3. Roadmap setelah smoke T1

1. **`src/probe_fresh.py` (BARU) → diagnostik Q3a:** sampel tugas **segar** (bukan kolam beku) via `taskgen`, ukur pass rate model round-11 → estimasi hasil/kandidat-gagal **sebelum** komit run fresh penuh (hemat kuota Colab). *Belum ditulis.*
2. **Update docs** setelah smoke T1 hijau: `docs/audit-kesehatan-2026-12-21.md` (status P3) + `docs/spec-jepa-t1-t2.md` §11 (catat implementasi T1 selesai + hasil smoke).
3. **Run fresh ronde 1→5 di Colab** (Q3a): panen kandidat gagal → `candidates_accum.jsonl` (bahan T2) + kontrol Arm A untuk ablation T1. Pakai `notebooks/phase0.ipynb` (dual-platform). `jepa_t1.enabled` tetap **false** di `phase0.json` untuk run ini (Arm A = baseline tanpa JEPA); ablation Arm B = set `true`.
4. **JEPA-T2** (eval tugas segar / kaya-negatif): **gate data §3.3 ≥ 1500 negatif tersebar ≥ 5 keluarga** dulu; baru eval AUC/rerank jadi bermakna. *Belum ditulis* (`train_t2.py`/`t2_eval.py`/`run_t2.py`).
5. **Fase 1**: adopsi komponen yang lulus gate (reward learnability, proposer berevolusi — pola Absolute Zero).

### Kenapa T2 penting (konteks saturasi)
Kolam eval beku **sudah jenuh**: adapter ronde ~10–11 lulus ~98–100% → **nol kandidat gagal → sample-AUC degenerate (None/rendah)**. Smoke JEPA round-11: `sample_auc None`, `VERDICT: DATA TERBATAS`. Ini **bukan bug** (jalur satu-kelas→None justru teruji), tapi bukti kolam beku tak bisa lagi membedakan encoder. Karena itu T2 (kandidat gagal dari tugas segar) wajib sebelum gate JEPA bisa dinilai jujur.

---

## 4. Keputusan user yang sudah TERKUNCI (spec §11) — jangan ditanya ulang

| # | Keputusan |
|---|---|
| Q1 | **View primer dulu**: A = spec tugas (prompt), B = solusi terverifikasi. View sekunder (pasangan solusi-se-tugas) = ablation T4. |
| Q2 | **5 ronde dulu**; perpanjang 10 hanya bila Arm B promise di ≥2 seed. |
| Q3 | **(a) run fresh** ronde 1→5 (model dasar zona belajar, ~41% negatif, gratis via logging `candidates_accum.jsonl`). Harvest bootstrap = CADANGAN. |
| Q4 | **Stop-grad dulu** (`z_B = detach()` backbone sama, aman T4). EMA = ablation bila kolaps. |
| Q5 | **Gate JEPA apa adanya**: AUC ≥ 0.85, ECE ≤ 0.05, hemat ≥ 30% compute @ recall(pass) ≥ 0.99, guard pass@1 kolam beku. |
| Q6 | **T1/T2 berdiri dulu**; Fase 1 mengadopsi komponen yang LULUS gate. |

---

## 5. Helper & pola yang tersedia (JANGAN ditulis ulang)

- **`src/jepa_head.py`** (teruji Fase 0.5 + T1): `mean_pool(hidden_states, attention_mask)`→`(B,H)`; `span_pool(hidden_states, mask)` (`jepa_head.py:43` — mask (B,T) bool/0-1 → mean pooling token mask True → `F.normalize` L2; generalisasi mean_pool utk span prompt vs solusi); `rep_scale(z)` (`jepa_head.py:57` — `float(z.var(dim=0).mean().sqrt())` RMS std per-dim; `z.shape[0]<2`→0.0; ~0 bila kolaps — utk gamma VICReg + sinyal kolaps); `embed_texts` @`no_grad` (encoder BEKU); `Predictor(in_dim=1024, hidden_dim=512, n_layers=2, dropout=0.1)` ~1.05M param + `.arch`; `vicreg_loss(z, gamma, zeta=1.0)` (variance+covariance pada OUTPUT predictor, `B<2`→zeros); `cosine_loss(pred,target)`=mean(1−cos).
- **`src/model_io.py`:** `resolve_dtype("auto")` (cc≥8→bf16, else fp16, CPU→fp32); `model_tag(model_id, adapter)`→`"id|sha=sha16"`; `chat_prompt(tok, text, thinking=False)`; `embed_views(model, tok, prompts, solutions, max_len=1024, batch_size=8)` (`model_io.py:139` — one-forward `[chat_prompt(prompt)|solusi+eos]`, labels prompt=-100; kembalikan `(z_A BERGRAD, z_B DETACH)` float32; `prompt_mask=(labels==-100)&(attn==1)`, `sol_mask=(labels!=-100)&(attn==1)`); `from_pretrained_causal` / `load_base` / `load_with_adapter` (PeftModel) / `generate_many` @`no_grad` / `free_memory`.
- **`src/train_rft.py`:** `train_rft(model_id, examples, cfg, out_dir, log)` (`:245`; baca `cfg["jepa_t1"]`, branch `JepaTrainer` bila enabled, `:313`); `SFTDataset` (gabung prompt+solusi, `labels=[-100]*len(p)+sol_ids`); `make_collator(pad_id)` (padding KANAN, labels pad −100); save atomik; `TARGET_MODULES` = q/k/v/o_proj + gate/up/down_proj; `_ta_known_params()` adaptif lintas versi transformers.
- **`src/train_rft.py` → `JepaTrainer(Trainer)` (`:96`):** `__init__(*args, jepa_cfg=None, total_steps=None, log=print, **kwargs)` (`:123`); `_resolve_hidden_size()` (`:149`); `compute_loss(model, inputs, return_outputs=False, num_items_in_batch=None)` (`:158`) — SATU forward `output_hidden_states=True`, `L_token` CE shift `ignore_index=-100`, `z_A=span_pool(hidden, prompt_mask)` / `z_B=span_pool(hidden, sol_mask).detach()`, `lambda1=jepa_t1.lambda_schedule(step, total_steps, warmup_frac, lambda_max)`, `z_hat=predictor(z_A)`, `gamma=rep_scale(z_B)` (adaptif per-batch), `L_jepa=cosine_loss(z_hat,z_B)+lambda_vicreg*vicreg_loss(z_hat,gamma,zeta)`, `loss=L_token+lambda1*L_jepa`; CollapseMonitor `.record(...)` tiap `std_log_every` step→rollback `rolled_back=True`; `save_jepa_predictor(path, meta)` (`:214`, atomik .partial→`os.replace`, payload `{state_dict, arch, meta}`); `jepa_summary()` (`:228`) → dict `{enabled, lambda_max, lambda_final, rolled_back, gamma_last, collapse{std_a,std_b,std_pred,alert,rollback,consecutive_alert,n_recorded}, n_std_logged, predictor_params}`. **Sebelum `save_pretrained`:** `model._modules.pop("predictor")` agar adapter bersih; `result["jepa"]=trainer.jepa_summary()`; simpan `out_dir/jepa/predictor.pt`.
- **`src/jepa_t1.py`** (commit `f119b3b`): `lambda_schedule`, `compose_jepa_loss`, `CollapseMonitor`, `GradientConflictMonitor`, `DEFAULT_JEPA_T1`, `parse_jepa_t1_config`.
- **`src/run_round.py:426`:** field `"jepa": (train_stats or {}).get("jepa"),` di dict ronde JSON (null bila disabled).
- **`src/sync.py`:** `backup_checkpoints` REKURSIF (HF `upload_folder` / Drive `copytree`) → `checkpoints/round-N/jepa/predictor.pt` ikut ter-backup tanpa perubahan; restore HF `snapshot_download` pattern `round-*/**`.
- **`configs/phase0.json` → blok `"jepa_t1"`** (default OFF): `{enabled:false, lambda_max:0.1, warmup_frac:0.2, vicreg:{lambda:0.1, zeta:1.0}, ema:false, mode:"views", std_alert_frac:0.5, collapse_consecutive:2, grad_conflict_consecutive:3, std_log_every:5, hidden_dim:512, predictor_layers:2, dropout:0.1}`.
- **`configs/phase0_jepa_smoke.json`:** salinan phase0.json, hanya `jepa_t1.enabled=true`.
- **Pola test:** `tests/test_*.py` pakai `sys.path.insert(0, root)` lalu `from src.X import ...`. Jalankan: `python -m unittest discover -s tests -p "test_*.py"`. Saat ini **66 test** (18 metrics + 48 jepa_t1), semua hijau.

---

## 6. Fakta operasional (Colab/Kaggle/git)

- **Repo git:** `degimaru/zero-data-meta-evolver` (main). Auto-sync Colab commit sebagai `colab-auto-sync`; user juga push manual.
- **HF Hub:** `degimaru/zdme-checkpoints` (PRIVAT) — backup adapter per ronde + (nanti) `predictor.pt`. Backend `hf` default; `drive` opsional.
- **Notebook:** `notebooks/phase0.ipynb` dual-platform (Colab/Kaggle). Urutan deteksi platform: env `ZDME_PLATFORM` → `import google.colab` (pertama, tak bisa dipalsukan direktori) → `/kaggle/working` atau `/kaggle` → local. **`/kaggle` ADA di Colab user** — urutan ini penting. Kaggle: `HF_HOME=/kaggle/temp`, kuota ±30 jam GPU/minggu.
- **Struktur `runs/`:** `ronde-1..11.json` (run fresh), `jepa-*.json`, `archive/` (20 ronde lama + log). `families_dead` di `run_round.py` pakai `os.listdir(runs_dir)` non-rekursif → `archive/` aman diabaikan.
- **Checkpoint round-11:** adapter sha16 `93dadc690457aa4a`; `dataset_accum.jsonl` 1743 solusi / 20 keluarga.

---

## 7. Referensi cepat file:line kunci (JEPA-T1)

| Komponen | Lokasi |
|---|---|
| `JepaTrainer` | `src/train_rft.py:96` |
| `compute_loss` (loss JEPA + monitor kolaps) | `src/train_rft.py:158` |
| `save_jepa_predictor` (atomik) | `src/train_rft.py:214` |
| `jepa_summary` (field JSON `jepa`) | `src/train_rft.py:228` |
| branch `JepaTrainer` di `train_rft` | `src/train_rft.py:313` |
| `embed_views` (z_A bergrad / z_B detach) | `src/model_io.py:139` |
| `span_pool` / `rep_scale` | `src/jepa_head.py:43` / `:57` |
| field `jepa` di ronde JSON | `src/run_round.py:426` |
| config `jepa_t1` (default OFF) | `configs/phase0.json` |
| config smoke (ON) | `configs/phase0_jepa_smoke.json` |
| core Python (jadwal λ, monitor) | `src/jepa_t1.py` |

---

## 8. Status ringkas untuk sesi baru

- **Kode JEPA-T1: SELESAI** (core + torch + config). 66/66 test hijau. Push ke `main` @ `15a4e24`.
- **BELUM:** bukti runtime GPU (smoke Colab) → `probe_fresh.py` → update docs → run fresh 1→5 → T2.
- **Aksi pertama sesi baru:** `git pull` di Colab → jalankan smoke (§2) → laporkan hasil.