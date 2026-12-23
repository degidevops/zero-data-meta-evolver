# Handoff — JEPA-T1 (titik resume)

> Dokumen "resume di sini" untuk sesi berikutnya. Terakhir diperbarui **2026-12-23** (smoke JEPA-T1 Colab **LOLUS** 5 ronde; `src/probe_fresh.py` + 28 test; fix fallback `train_loss` v5).
> Baca pelengkap: `docs/spec-jepa-t1-t2.md` (spesifikasi APPROVED, §4 = T1, §11 = keputusan user) dan `docs/audit-kesehatan-2026-12-21.md` (laporan audit + tracking P1–P4).

---

## 1. Snapshot kondisi

- **HEAD:** `fb1045e` (probe + fix loss) + commit docs — main, sudah di-push, working tree bersih.
- **Environment lokal:** Windows (`D:/AI-PROJECT/zero-data-meta-evolver`) — `python` 3.13 + `git` ada; **TANPA torch, TANPA GPU**. Jadi kode torch **tidak bisa diuji lokal** → selalu smoke via Colab. Logika murni-Python bisa di-unit-test lokal (suite saat ini **94 test hijau**: 18 `test_jepa_metrics` + 48 `test_jepa_t1` + 28 `test_probe_fresh`).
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
| **Smoke JEPA-T1 di Colab** (5 ronde `--smoke`, T4) | ✅ **LOLUS 2026-12-23** — semua kriteria hijau (§2); fix device predictor `93fa1e7` |
| **`src/probe_fresh.py`** + `tests/test_probe_fresh.py` (diagnostik Q3a, read-only) | ✅ commit `fb1045e` — 28 test; **94/94 hijau lokal**; *belum dijalankan di Colab* |

**Ringkas:** JEPA-T1 **selesai & terbukti runtime di GPU** (smoke Colab lolos). `probe_fresh.py` tertulis + teruji tapi belum dijalankan. Langkah resume: probe di Colab (§2) → keputusan Q3a → run fresh 1→5.

---

## 2. Titik resume — probe tugas segar di Colab (LANGKAH BERIKUTNYA)

**Smoke JEPA-T1 LOLUS (2026-12-23, Colab T4, `--smoke` 5 ronde).** Semua kriteria checklist hijau:

| Kriteria | Hasil |
|---|---|
| Tidak crash sampai akhir ronde | ✅ train_loss 1.03→0.89→0.79→0.88→0.77 (menurun) |
| `predictor.pt` per ronde | ✅ 5× 4.216.723 B; payload `{state_dict, arch, meta}`; arch `in_dim=1024, hidden=512, layers=2, dropout=0.1` |
| Field `jepa` di JSON ronde | ✅ `enabled=true`, `lambda_final=0.06875` (ramp berjalan di step 3/4 — warmup 20% + linear ke 0.1), `rolled_back=false`, `predictor_params=1.053.184` |
| Monitor kolaps | ✅ `n_recorded=0` — expected (`std_log_every=5` > `max_steps=4`); alert=false, rollback=false |
| Akumulasi dataset | ✅ 49→86→122→159→194 contoh; verifikasi 55/44/47/44/47 dari 80 |

Eval held-out (n=40, noisy — smoke bukan sinyal kualitas): pass@1 0.675/0.600/0.575/0.650/0.700; pass@2 0.700/0.675/0.625/0.675/0.750.

> **Fix statis pra-smoke (2026-12-23, `93fa1e7`):** `Predictor` dibuat di `JepaTrainer.__init__` SETELAH `train_rft` memanggil `model.to(cuda)` → bobot predictor di CPU vs `z_A` di CUDA → `RuntimeError` device mismatch di `compute_loss` (tidak tertangkap test lokal karena murni-Python). Fix: `self.predictor.to(next(self.model.parameters()).device)` di `src/train_rft.py`.

> **Fix pasca-smoke (2026-12-23, `fb1045e`):** baris log `adapter round-N tersimpan (loss=None)` — di transformers v5 `state.log_history` tidak memuat entri `'loss'` per-step (hanya ringkasan akhir `'train_loss'`). Fallback ke hasil `trainer.train()` ditambahkan di `src/train_rft.py`. Kosmetik; tidak memengaruhi hasil smoke.

**Langkah berikut: `src/probe_fresh.py`** (commit `fb1045e`, 28 unit test, 94/94 hijau lokal) — diagnostik tugas segar (seed 4242, read-only) **sebelum** komit kuota Colab ~2 jam untuk run fresh.

**Jalankan di Colab (setelah `git pull`):**
```bash
# base model pada tugas segar (tidak butuh adapter — jalan di sesi Colab baru)
python -m src.probe_fresh --config configs/phase0.json

# + adapter round-11 (bila sudah di-restore) → learning gain = metrik primer ablation (spec §4.5/§4.7)
python -m src.probe_fresh --config configs/phase0.json --adapter latest
```

**Interpretasi hasil probe:**
1. `pass@1` base di tugas segar — ekspektasi ~0.4–0.7 (smoke base dulu 41% negatif dari 400 kandidat). Kalau ≪ 0.3 atau ≫ 0.9 → periksa seed/distribusi tugas sebelum lanjut.
2. `negative_rate` ≥ 0.30 → harvest bootstrap (§3.3) layak; ≤ 0.05 → saturasi kolam beku terkonfirmasi, run fresh satu-satunya sumber negatif.
3. `families_both_classes` ≥ 5 → kriteria keluarga gate §3.3 terpenuhi di base.
4. **Proyeksi gate (verdict)** — bahan keputusan Q3a: jalur (a) run fresh vs (b) bootstrap. Kalau (a) gagal & (b) lolos → run fresh tetap layak (kontrol Arm A + ablation T1) tapi data T2 butuh harvest bootstrap/ronde tambahan. **Jangan longgarkan gate setelah lihat hasil** (pra-registrasi).
5. Learning gain (bila `--adapter latest`): pass@1/pass@k positif = adapter belajar di tugas segar, bukan sekadar hafal kolam beku.

**Kalau crash:** tempel log-nya. Kemungkinan sumber error: adapter tak ada di `checkpoints/` (restore dulu / sel setup notebook — probe tetap jalan base-only dengan warning), atau OOM (kurangi `--per-family 1` / `--samples 2`).

**Setelah probe:** putuskan Q3a dari verdict (§3 item 3).

---

## 3. Roadmap setelah smoke T1

1. ~~`src/probe_fresh.py` (BARU) → diagnostik Q3a~~ → ✅ **SELESAI** (commit `fb1045e`): sampel tugas segar (seed 4242), pass@k base±adapter + learning gain, proyeksi yield negatif vs gate §3.3 (jalur run-fresh & bootstrap). *Belum dijalankan di Colab — §2.*
2. ~~Update docs setelah smoke T1 hijau~~ → ✅ **SELESAI** (commit docs ini): handoff + audit §6 + spec header/§11 + README.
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
| `src/probe_fresh.py` (diagnostik Q3a, read-only) | logika murni di atas modul (`unbiased_pass_at_k`, `summarize`, `project_gate`, `find_latest_adapter`); torch lazy di `measure_model` |

---

## 8. Status ringkas untuk sesi baru

- **JEPA-T1: SELESAI + terbukti runtime.** Smoke Colab 2026-12-23 LOLUS (5 ronde hijau; §2). 94/94 test hijau lokal. Push `main` @ `fb1045e` + commit docs.
- **BELUM:** probe Colab (§2) → keputusan Q3a (run fresh vs bootstrap) → run fresh 1→5 (Arm A) → ablation T1 (3 seed × 2 arm × 5 ronde) → T2.
- **Aksi pertama sesi baru:** `git pull` di Colab → jalankan probe (§2) → laporkan angka → putuskan langkah berikutnya.