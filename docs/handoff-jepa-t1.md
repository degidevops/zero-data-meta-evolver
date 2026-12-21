# Handoff — JEPA-T1 (titik resume)

> Dokumen "resume di sini" untuk sesi berikutnya. Terakhir diperbarui **2026-12-22** pada commit `f119b3b`.
> Baca pelengkap: `docs/spec-jepa-t1-t2.md` (spesifikasi APPROVED, §4 = T1, §11 = keputusan user) dan `docs/audit-kesehatan-2026-12-21.md` (laporan audit + tracking P1–P4).

---

## 1. Snapshot kondisi

- **HEAD:** `f119b3b` (main, sudah di-push, working tree bersih).
- **Environment lokal:** Termux Android — `python3` + `git` ada; **TANPA torch, TANPA GPU**. Jadi kode torch **tidak bisa diuji lokal** → selalu smoke via Colab. Logika murni-Python bisa di-unit-test lokal.
- **Model:** `Qwen/Qwen3-0.6B`. **T4 = fp16** (terverifikasi ronde 11; ronde 1–10 historis jalan bf16-emulasi, valid numerik).
- **Fitur pipeline:** loop RFT "zero-data" — Qwen3-0.6B + LoRA belajar menulis fungsi Python hanya dari solusi sendiri yang lolos verifier (sandbox `src/verifier.py`, reward biner). Kolam eval beku (`taskgen.make_pool(seed=777)`) tak pernah masuk data latih.

### Yang SUDAH selesai & teruji
| Item | Status |
|---|---|
| Audit kesehatan repo (3 auditor + reducer) | ✅ `docs/audit-kesehatan-2026-12-21.md` — 0 critical, 26 major, 24 minor; vonis "layak dijalankan" |
| Batch 1–4 perbaikan audit (verifier, pipeline, spec/metadata, hygiene, docs, LICENSE) | ✅ commit `7851fae`→`3f27648` |
| Spec JEPA-T1/T2 **APPROVED** + keputusan user Q1–Q6 | ✅ `docs/spec-jepa-t1-t2.md` §11, commit `f95896f` |
| **JEPA-T1 core (murni Python)** `src/jepa_t1.py` + `tests/test_jepa_t1.py` | ✅ commit `f119b3b` — **48 test T1, 66/66 suite hijau** |

---

## 2. Titik resume — integrasi torch JEPA-T1 (BELUM dimulai)

Core `src/jepa_t1.py` sudah hijau (jadwal λ, monitor kolaps, monitor konflik gradien, komposisi loss skalar, parser config — semua murni-Python & teruji). **Yang belum: jembatan torch.** Urutan kerja:

1. **`src/model_io.py` → tambah `embed_views(model, tok, prompts, solutions, max_len=1024, batch_size=8)`** → kembalikan `(z_A, z_B)`:
   - **One-forward span-pooling** pada sekuens `[prompt | solusi]` (seperti `SFTDataset` di `train_rft.py`): prompt di-mask `labels==-100`, solusi = token id.
   - `z_A` = pool(hidden span prompt) — **BERGRAD** (backbone dilatih). `z_B` = pool(hidden span solusi) — **`.detach()`** (stop-grad, Q4; tanpa salinan model kedua, aman T4 16GB).
   - Mask span: `prompt_mask = (labels==-100) & (attention_mask==1)`; `sol_mask = (labels!=-100) & (attention_mask==1)`. Pakai ulang `jepa_head.mean_pool`. L2-normalisasi hasil (konsisten `embed_texts`).
   - Catatan causal (by-design): hidden span solusi "melihat" prompt → `z_B` = representasi *solusi-given-prompt*; predictor belajar prompt→solusi. Ini intentional (Q1 view primer + Q4 stop-grad).
   - **Smoke:** shape `(B,H)`, `z_A.requires_grad==True`, `z_B.requires_grad==False`, nilai L2-normal.

2. **`src/train_rft.py` → tambah `JepaTrainer(Trainer)` dengan `compute_loss`:**
   - `forward(..., output_hidden_states=True)`; `L_token` = CE standar (`ignore_index=-100`, shift logits/labels).
   - `z_A, z_B = embed_views(...)`; `ẑ_B = predictor(z_A)`; `L_jepa = jepa_head.cosine_loss(ẑ_B, z_B) + lambda_vicreg * jepa_head.vicreg_loss(ẑ_B, gamma)` (`compose_jepa_loss` skalar sudah teruji; gamma adaptif = RMS std per-dim target latih — pola Fase 0.5).
   - `L = L_token + lambda1(step) * L_jepa`, `lambda1 = jepa_t1.lambda_schedule(step, total_steps, warmup_frac, lambda_max)`.
   - **Monitor:** tiap `std_log_every` step → `CollapseMonitor.record(std_a, std_b, std_pred)` (rollback λ1→0 bila `rollback`); cosine grad `L_token` vs `L_jepa` tiap N step → `GradientConflictMonitor.record(...)`.
   - **Simpan `predictor.pt` ATOMIK** (.partial→rename, pola `save_atomically` batch 3b) ke `checkpoints/round-N/jepa/predictor.pt`.
   - Tulis metrik `jepa_t1.*` (std_a/b/pred, alert, rollback, cosine, λ) ke `runs/ronde-N.json`.
   - **`jepa_t1.enabled == false` (default) → perilaku PERSIS lama** (backward-compat wajib).

3. **`configs/phase0.json` → tambah blok `"jepa_t1"`** (bentuk spec §4.5; `parse_jepa_t1_config` sudah siap baca nested `vicreg:{lambda,zeta}`):
   ```json
   "jepa_t1": {
     "enabled": false,
     "lambda_max": 0.1, "warmup_frac": 0.2,
     "vicreg": { "lambda": 0.1, "zeta": 1.0 },
     "ema": false, "mode": "views",
     "std_alert_frac": 0.5, "collapse_consecutive": 2,
     "grad_conflict_consecutive": 3, "std_log_every": 5
   }
   ```

4. **`src/sync.py` → ikut mem-backup `predictor.pt`** ke HF Hub `degimaru/zdme-checkpoints` (saat upload checkpoint ronde). **`src/run_round.py` → wiring**: bila `jepa_t1.enabled`, pakai `JepaTrainer` (bukan `Trainer` biasa) + load/simpan predictor + tulis metrik.

5. **`src/probe_fresh.py` (BARU) → diagnostik Q3a:** sampel tugas **segar** (bukan kolam beku) via `taskgen`, ukur pass rate model round-11 → estimasi hasil/kandidat-gagal **sebelum** komit run fresh penuh (hemat kuota Colab).

6. **Setelah smoke Colab T1 lolos:** update `docs/audit-kesehatan-2026-12-21.md` (status P3) + `docs/spec-jepa-t1-t2.md` §11 (catat implementasi selesai).

---

## 3. Helper & pola yang tersedia (JANGAN ditulis ulang)

- **`src/jepa_head.py`** (teruji Fase 0.5): `mean_pool(hidden_states, attention_mask)`→`(B,H)`; `embed_texts(model,tok,texts,...)` @`no_grad` (encoder BEKU); `Predictor(in_dim=1024, hidden_dim=512, n_layers=2, dropout=0.1)` ~1.05M param; `vicreg_loss(z, gamma, zeta=1.0)` (variance+covariance pada OUTPUT predictor, `B<2`→zeros); `cosine_loss(pred,target)`=mean(1−cos).
- **`src/model_io.py`:** `resolve_dtype("auto")` (cc≥8→bf16, else fp16, CPU→fp32); `model_tag(model_id, adapter)`→`"id|sha=sha16"`; `chat_prompt(tok, text, thinking=False)`; `from_pretrained_causal` / `load_base` / `load_with_adapter` (PeftModel) / `generate_many` @`no_grad` / `free_memory`.
- **`src/train_rft.py`:** `train_rft(model_id, examples, cfg, out_dir, log)`; `SFTDataset` (gabung prompt+solusi, `labels=[-100]*len(p)+sol_ids`); `make_collator(pad_id)` (padding KANAN, labels pad −100); save atomik; `TARGET_MODULES` = q/k/v/o_proj + gate/up/down_proj; `_ta_known_params()` adaptif lintas versi transformers.
- **`src/jepa_t1.py`** (commit `f119b3b`): `lambda_schedule`, `compose_jepa_loss`, `CollapseMonitor`, `GradientConflictMonitor`, `DEFAULT_JEPA_T1`, `parse_jepa_t1_config`.
- **Pola test:** `tests/test_*.py` pakai `sys.path.insert(0, root)` lalu `from src.X import ...`. Jalankan: `python -m unittest discover -s tests -p "test_*.py"`. Saat ini **66 test** (18 metrics + 48 jepa_t1), semua hijau.

---

## 4. Keputusan user yang sudah TERKUNCI (spec §11) — jangan ditanya ulang

| # | Keputusan |
|---|---|
| Q1 | **View primer dulu**: A = spec tugas (prompt), B = solusi terverifikasi. View sekunder (pasangan solusi-se-tugas) = ablation. |
| Q2 | **5 ronde dulu**; perpanjang 10 hanya bila Arm B promise di ≥2 seed. |
| Q3 | **(a) run fresh** ronde 1→5 (model dasar zona belajar, ~41% negatif, gratis via logging `candidates_accum.jsonl`). Harvest bootstrap = CADANGAN. |
| Q4 | **Stop-grad dulu** (`z_B = detach()` backbone sama, aman T4). EMA = ablation bila kolaps. |
| Q5 | **Gate JEPA apa adanya**: AUC ≥ 0.85, ECE ≤ 0.05, hemat ≥ 30% compute @ recall(pass) ≥ 0.99, guard pass@1 kolam beku. |
| Q6 | **T1/T2 berdiri dulu**; Fase 1 mengadopsi komponen yang LULUS gate. |

---

## 5. Roadmap setelah T1

1. **Smoke Colab T1** (embed_views + JepaTrainer standalone) → perbaiki bila ada.
2. **Run fresh ronde 1→5 di Colab** (Q3a): panen kandidat gagal → `candidates_accum.jsonl` (bahan T2) + kontrol Arm A. Pakai `notebooks/phase0.ipynb` (dual-platform).
3. **JEPA-T2** (eval tugas segar / kaya-negatif): **gate data §3.3 ≥ 1500 negatif tersebar ≥ 5 keluarga** dulu; baru eval AUC/rerank jadi bermakna.
4. **Fase 1**: adopsi komponen yang lulus gate (reward learnability, proposer berevolusi — pola Absolute Zero).

### Kenapa T2 penting (konteks saturasi)
Kolam eval beku **sudah jenuh**: adapter ronde ~10–11 lulus ~98–100% → **nol kandidat gagal → sample-AUC degenerate (None/rendah)**. Smoke JEPA round-11 kemarin: `verifikasi 32/32 lulus` → `sample_auc None`, `VERDICT: DATA TERBATAS`. Ini **bukan bug** (jalur satu-kelas→None justru teruji), tapi bukti kolam beku tak bisa lagi membedakan encoder. Karena itu T2 (kandidat gagal dari tugas segar) wajib sebelum gate JEPA bisa dinilai jujur.

---

## 6. Fakta operasional (Colab/Kaggle/git)

- **Repo git:** `degimaru/zero-data-meta-evolver` (main). Auto-sync Colab commit sebagai `colab-auto-sync`; user juga push manual.
- **HF Hub:** `degimaru/zdme-checkpoints` (PRIVAT) — backup adapter per ronde + (nanti) `predictor.pt`. Backend `hf` default; `drive` opsional.
- **Notebook:** `notebooks/phase0.ipynb` dual-platform (Colab/Kaggle). Urusi deteksi platform: env `ZDME_PLATFORM` → `import google.colab` (pertama, tak bisa dipalsukan direktori) → `/kaggle/working` atau `/kaggle` → local. **`/kaggle` ADA di Colab user** — urutan ini penting. Kaggle: `HF_HOME=/kaggle/temp`, kuota ±30 jam GPU/minggu.
- **Struktur `runs/`:** `ronde-1..11.json` (run fresh), `jepa-*.json`, `archive/` (20 ronde lama + log). `families_dead` di `run_round.py` pakai `os.listdir(runs_dir)` non-rekursif → `archive/` aman diabaikan.
- **Checkpoint round-11:** adapter sha16 `93dadc690457aa4a`; `dataset_accum.jsonl` 1743 solusi / 20 keluarga.