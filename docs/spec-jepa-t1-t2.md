# Spesifikasi Implementasi JEPA-T1 + JEPA-T2

**Status:** APPROVED v1 — 2026-12-21 — keputusan user lengkap Q1–Q6 (lihat §11)
**Progres implementasi / titik resume:** lihat `docs/handoff-jepa-t1.md` — core `src/jepa_t1.py` + 48 test SELESAI (commit `f119b3b`); integrasi torch SELESAI (commit `948da4f`) + config smoke (`15a4e24`); **smoke JEPA-T1 Colab LOLUS 2026-12-23** (5 ronde `--smoke` hijau; fix device `93fa1e7`); `src/probe_fresh.py` + 28 test SELESAI (commit `fb1045e`; 94/94 hijau). **Langkah resume: jalankan probe di Colab** (`python -m src.probe_fresh --config configs/phase0.json [--adapter latest]`) → keputusan Q3a → run fresh 1→5 → T2.
**Dasar:** dokumen "Spesifikasi Desain: Model Ruang Laten Bersama (LLM + JEPA)" (§12.7: keluaran pertama = spesifikasi T1+T2) + kondisi repo `zero-data-meta-evolver` @ `e7bcfa9` (Fase 0 DITUTUP; logging kandidat `candidates_accum.jsonl` aktif) + hasil smoke test 5 ronde (2026-12-20: 400 kandidat, 235 lulus / 165 gagal, semua kriteria pipeline hijau, Python 3.13).

**Aturan main dari dokumen (§12), dipatuhi spek ini:**
1. JEPA **bukan** anti-halusinasi; tidak diklaim unggul dari LLM secara umum.
2. Verifier eksekusi + kolam held-out beku (seed 777) = **jangkar kebenaran**; world model hanya menyaring/memprioritaskan, tidak menggantikan verifier, tidak menyentuh kolam beku.
3. Mulai T0→T1; **tidak** melompat ke versi 3 head.
4. Angka rujukan diverifikasi ke paper asli sebelum dipakai (§1 di bawah).
5. Hasil dilaporkan minimal 3 seed beserta variansnya.

---

## 1. Verifikasi rujukan arXiv (dilakukan 2026-12-20 via API arXiv)

Semua 11 ID di §11 dokumen **valid** dan cocok dengan judul paper. Status angka yang akan dikutip di spek ini:

| ID | Paper (judul pendek) | Status verifikasi |
|----|----------------------|-------------------|
| 2509.14252 | LLM-JEPA | ✅ Abstrak: JEPA untuk LLM, finetuning & pretraining; mengungguli objective standar di NL-RX, GSM8K, Spider, RottenTomatoes (Llama3, OpenELM, Gemma2, Olmo); robust overfitting. "Dua pandangan atas pengetahuan yang sama" didukung deskripsi ER-JEPA. ⚠️ "sekitar 3× komputasi latih" **tidak ada di abstrak** — jangan dikutip tanpa teks penuh. Kode: github.com/rbalestr-lab/llm-jepa |
| 2602.22617 | Semantic Tube Prediction (STP) | ✅ Abstrak: regularizer gaya JEPA yang mengurung trajektori hidden-state pada neighborhood geodesik; **tidak butuh augmentasi multi-view eksplisit**; akurasi baseline dengan **16× lebih sedikit data** (NL-RX-SYNTH); mencegah tabrakan trajektori saat inferensi |
| 2609.36952 | ER-JEPA | ✅ Abstrak: jalur replay episodik di atas LLM-JEPA (simpan pasangan latih di memori, retrieve per langkah); konsisten mengungguli LLM-JEPA di NL-RX, GSM8K, Spider, NQ-Open. Relevan untuk strategi replay data negatif T2 |
| 2512.10942 | VL-JEPA | ✅ Ada (vision-language); tidak dipakai langsung di T1/T2 — rujukan konteks |
| 2512.19171 | JEPA-Reasoner | ✅ Abstrak: pemisahan penalaran laten (JEPA) + Talker; "0.9B model, +149.5% improvement 8-shot GSM8K vs baseline coupled dengan data identik" — konsisten dengan angka dokumen (51,9% vs 20,8% ≈ +149,5% relatif). ⚠️ Rincian "Reasoner 694M + Talker 198M" **tidak di abstrak** (plausibel: 694+198≈0,9B) — verifikasi teks penuh sebelum dikutip. Catatan dokumen juga benar: ketahanan noise bersifat relatif |
| 2611.40377 | StepJEPA | ✅ Abstrak: satu langkah logis = satu unit laten; **<1% parameter tambahan**; bisa didekode ke teks; model 19M belajar deduksi komposisional; +25 poin generalisasi kedalaman vs CoT eksplisit. ⚠️ "3,2× lebih sedikit forward pass" **tidak di abstrak** |
| 2610.27851 | LaLa-World | ✅ Abstrak: world model laten berkondisi bahasa; **prediktor dibangun di atas language model**; aksi numerik & perubahan visual ditulis sebagai bahasa → satu prediktor lintas dataset; vs baseline video-generation (RAEv2): performa perencanaan sebanding dengan **6× biaya latih lebih rendah & 13,9× perencanaan lebih cepat**. ⚠️ Angka dokumen (72,1% rata-rata 5 tugas simulasi; +7,5 poin; 8×H100 20 epoch; Push-T 81,2%→4,2%) **tidak ada di abstrak v2** — jangan dikutip tanpa teks penuh |
| 2606.20627 | LAGO | ✅ Abstrak: **satu prediktor** meramalkan dinamika berkondisi-aksi DAN membumikan instruksi bahasa sebagai urutan subgoal laten; satu objective regresi di ruang laten bersama; >2× success rate BC goal-conditioned di navigasi long-horizon. Preseden desain "satu prediktor bersama" untuk versi minimal |
| 2603.25981 | PiJEPA | ✅ Abstrak: policy (Octo-based, encoder beku DINOv2/V-JEPA-2) memberi distribusi awal yang meng-warm-start MPPI di atas world model JEPA — konsisten dengan dokumen "policy memberi titik awal bagi perencanaan" |
| 2610.10515 | RoboJEPA | ✅ Ada (robotics world model scaling); rujukan konteks, tidak dipakai langsung |
| 2605.15394 | JEPA Audit ("Representation Without Reward") | ✅ Abstrak: **structured null** — 22 auxiliary loss diuji (Llama-3.2-1B-Instruct + LoRA, NL→regex); beberapa lolos paired α=0.10 koreksi tunggal (terkuat: T3-Local +2,53 pp, p=0,003) tetapi **tidak ada yang selamat Bonferroni/Holm–Bonferroni**; JEPA decoder-visible memberi gradient-cosine positif pertama vs cross-entropy namun "exact match tetap di dalam noise seed"; replikasi full-FT n=5 seed = null (TURK +0,04 pp). ⚠️ Atribusi "JPMorgan" tidak ada di metadata abstrak |

**Implikasi audit untuk desain & evaluasi (krusial):** auxiliary loss JEPA pada LLM kecil sangat mungkin berakhir null. Karena itu spek ini **pra-mendaftarkan** aturan keputusan (T1 §4.7, T2 §5.5), mewajibkan ≥3 seed + varians, dan memakai metrik yang sensitif (tugas segar, bukan kolam jenuh).

**Klausa anti-keliru:** semua angka di tabel adalah level abstrak; dokumen sumber sendiri sudah memberi disclaimer "angka berasal dari abstrak atau paper masing-masing dan belum direproduksi". Jangan menyalin angka ⚠️ ke publikasi tanpa verifikasi teks penuh.

---

## 2. Pemetaan komponen dokumen → repo (§12.1 dokumen)

| Komponen dokumen | Status di repo |
|---|---|
| Backbone: Qwen3-0.6B + LoRA | ✅ Ada — `src/train_rft.py`, adapter per ronde di `checkpoints/adapter-round-N` (HF backup) |
| Talker (LM head) | ✅ Ada — head LM Qwen3 yang sudah ada, tidak diubah |
| Target encoder (EMA/stop-grad) | ❌ Belum ada — dibangun di T1 (§4) |
| Predictor laten (~1M) | 🟡 Prototipe ada — `src/jepa_head.py` (Fase 0.5: encoder beku + cosine+VICReg, rerank hit@1 1.0). Dipakai ulang sebagai cikal bakal predictor T1/T2 |
| Data transisi (§7: state/action/next_state/verifier_result/thought_steps) | ❌ Belum ada format transisi lengkap. Yang ada: (spec, solution) winner di `dataset_accum.jsonl`; SEMUA kandidat + verdict di `candidates_accum.jsonl` (sejak `e7bcfa9`). Tidak ada transisi edit/aksi (pipeline menghasilkan solusi sekaligus, bukan edit bertahap) → **T2 v0 dibatasi ke (spec, code) → pass/fail**; transisi penuh = kerja lanjutan (prasyarat T3) |
| thought_steps (lapisan 2/T3) | ❌ Tidak ada — solusi dihasilkan langsung tanpa CoT tercatat. T3 di luar cakupan spek ini |
| Kolam held-out beku (seed 777) + verifier eksekusi | ✅ Ada & jadi jangkar — `src/evaluate.py`, `src/verifier.py` |
| Loop evolusi (proposer→solver→verifier→learner) | ✅ `src/run_round.py` 11 ronde fresh tuntas, pass@1 beku 1.000 (0.950 = angka batch pra-fresh terarsip), Fase 0 ditutup |

---

## 3. Data

### 3.1 Sumber yang tersedia

| File | Isi | Peran |
|---|---|---|
| `checkpoints/dataset_accum.jsonl` | Winner saja: `{family, instance_id, prompt, solution, round}`. Lokal (stale 18 Des): 1.024 baris / 300 tugas unik. HF (run fresh r11): 1.743 baris | Pasangan view T1 + kelas positif T2 |
| `checkpoints/candidates_accum.jsonl` | SEMUA kandidat + verdict (sejak `e7bcfa9`): `{round, family, instance_id, prompt, code, passed, n_passed, total, error}`. Smoke: 400 baris (235 lulus/165 gagal). Run riil ronde 11 (commit 61f4eb3, 2026-12-19): 240 baris / 60 tugas — **terukur 238 lulus / 2 gagal (0,8% negatif, keduanya keluarga `is_prime`)** | Bahan latih & evaluasi T2 (satu-satunya sumber kelas negatif) |
| `runs/ronde-N.json` | Metadata per ronde (pass rate sampling, loss, eval) | Konteks; `sampling.candidates_logged` |

### 3.2 Pasangan view T1 (dua pandangan atas pengetahuan yang sama)

Terukur dari `dataset_accum.jsonl` lokal (akan tumbuh di HF): **245 dari 300 tugas (81,7%) punya ≥2 solusi unik** → **1.236 pasangan** (kombinasi 2-dari-k). Distribusi solusi unik per tugas: `{1:55, 2:62, 3:79, 4:65, 5:19, 6:14, 7:3, 8:3}`.

Definisi view (keputusan desain, lihat pertanyaan terbuka Q1):
- **View primer (wajib ada): A = spec tugas (prompt), B = solusi terverifikasi.** "Pengetahuan yang sama" = pemetaan tugas→jawaban benar. Ini perpanjangan langsung Fase 0.5 (yang sudah terbukti berguna: rerank hit@1 1.0) dan tidak butuh data tambahan.
- **View sekunder (opsional, kuat secara teori): dua solusi unik berbeda dari tugas yang sama.** Paling setia ke definisi LLM-JEPA/ER-JEPA ("different views of the same underlying knowledge") — dua implementasi benar dari tugas yang sama adalah view alami. Tersedia 1.236 pasangan dari data stale; jauh lebih banyak setelah run fresh.
- Rekomendasi: implementasi view primer lebih dulu (mekanik identik dengan pipeline Fase 0.5), view sekunder sebagai mode kedua predictor bersama (dokumen §4: satu prediktor bersama, mode dipilih oleh tipe input) — ablation di T4.

### 3.3 Data T2 & strategi keseimbangan kelas

**Pelajaran smoke + bukti run riil:** yield negatif bergantung zona belajar model. Model dasar (smoke): 165 negatif / 400 kandidat (41%). Model jenuh — **terukur di ronde 11 run riil: 2/240 negatif (0,8%), terkonsentrasi di 1 keluarga**. Konsekuensi: akumulasi run lanjutan dari model jenuh tidak akan pernah mencapai gate 30% negatif di §3.3 —
- **Run fresh** (ronde 1→5) akan memanen negatif paling kaya (zona belajar). Ini gratis — logging sudah aktif.
- **Bootstrap harvest (opsional, murah):** run sampling+verifikasi tanpa RFT (skip training) dengan model aktif saat ini di tugas segar/sulit → ±1.000 kandidat dalam 1–2 jam GPU T4, tanpa risiko. Dipakai jika data run fresh belum cukup saat T2 dilatih.
- **Hard-task mining (Fase 1):** keluarga/tugas dengan pass rate rendah (data learnability sudah ada di `runs/learnability-fase0.md`) → sampling diprioritaskan ke sana saat Fase 1.
- **Replay (preseden ER-JEPA, terverifikasi):** negatif lama disimpan & dipakai ulang lintas ronde — `candidates_accum.jsonl` sudah melakukan ini secara alami (akumulasi + idempoten per ronde).

**Gate data minimum sebelum T2 dilatih (pra-registrasi):**
- ≥ **1.000 baris kandidat** dengan ≥ **30% negatif** (atau ≥ 1.000 negatif absolut), DAN
- ≥ **5 keluarga** yang punya kedua kelas (lulus & gagal) di data latih.
Jika belum terpenuhi → tunda training T2, lanjut akumulasi (otomatis) atau harvest bootstrap.

### 3.4 Split & anti-sirkularitas (§8 dokumen)

- **Kolam beku (seed 777) TIDAK PERNAH masuk data latih T1/T2** — hanya untuk regression guard.
- T2: holdout **by family** (leave-one-family-out / LOFO) = uji generalisasi ke keluarga belum terlihat; holdout **by task** (acak, family sama) = uji generalisasi dalam keluarga. Keduanya dilaporkan terpisah.
- T2 dievaluasi pada set **kaya-negatif** (tugas segar / harvest), bukan kolam jenuh — pelajaran Fase 0.5: AUC 0,22 diukur dari 30 negatif rapuh yang menumpuk di 2 keluarga (`sum_of_multiples`, `is_prime`), jadi metrik yang salah, bukan (hanya) predictor yang buruk.
- Encoder T2 = adapter **generasi yang sama** dengan pembuat kandidat (distribusi cocok); router dalam-loop selalu memakai adapter aktif ronde berjalan.
- **Penegakan (E2/E3):** setiap record kandidat membawa `model_tag` (= model_id + sha16 adapter pembuat, `base` bila tanpa adapter) dan `families_sig`. T2 v0 dilatih/dievaluasi pada **korpus single-generasi** (satu model_tag dominan); record tag lain dikecualikan atau dipakai di ablation terpisah. Harvest bootstrap (§3.3) wajib mencatat model_tag adapter aktif saat harvest — harvest dengan model aktif saat ini koheren selama korpus tetap single-generasi; jangan "meminjam" negatif dari generasi lain untuk mengejar gate ≥30% negatif.
- T1 ablation dievaluasi di **tugas segar** (seed/instance baru dari generator 20 keluarga, bukan yang pernah latih/eval) + regression guard kolam beku.

---

## 4. JEPA-T1 — loss prediksi laten pada langkah RFT (Lapisan 1, dokumen §3/§9-T1)

### 4.1 Cakupan

- Hanya **Lapisan 1** (objektif latih). Versi **minimal** dokumen §4: 1 backbone + talker + **satu predictor laten bersama**. Untuk T1, mode yang aktif = **mode pikiran** (tidak ada aksi bahasa di pipeline saat ini; mode dunia = T2/T3). Pemisahan 2-head vs 3-head = ablation T4 (di luar spek ini).
- T0 (dokumen §9): baseline pass@1 kolam beku **sudah diukur** (11 ronde fresh, akhir 1.000; batch pra-fresh 0.950 — terarsip; seed tercatat); **kalibrasi (ECE) belum** — akan dikerjakan di T2 (§5.5), yang merupakan rumah kalibrasi yang benar.

### 4.2 Arsitektur

```
prompt (view A) ──► [Backbone Qwen3-0.6B + LoRA] ──► z_A ──► [Predictor MLP ~1M] ──► ẑ_B
solusi (view B) ──► [Backbone yang SAMA, forward] ──► z_B (stop-grad / detach)   [Target encoder]
L_token tetap dari jalur generasi (mask −100 seperti sekarang)
```

- **Predictor:** MLP 2 lapis ~1M parameter — pakai ulang `jepa_head.Predictor` (arsitektur & pooling sudah teruji Fase 0.5: 1.053.184 parameter). Input: z_A (pooled, L2-normalized); output: prediksi z_B.
- **Target encoder:** **stop-gradient** pada forward backbone yang sama (z_B di-`detach()`) — pilihan default karena aman memori T4 (tanpa salinan model kedua). **EMA** (salinan EMA fp16, update tiap step) = opsi ablation bila stop-grad menunjukkan kolaps/oscilasi. Dokumen §4 mengizinkan keduanya ("EMA atau stop-gradient").
- **Prediktor target = backbone yang sedang dilatih** — inilah beda fundamental dengan Fase 0.5 (encoder beku): T1 memaksa *representasi backbone* sendiri berguna untuk prediksi laten, bukan hanya head di atasnya.

### 4.3 Loss (adaptasi §6 dokumen)

`L = L_token + λ1(step) · L_jepa`  (T1 hanya punya λ1 dan L_reg yang menyatu di L_jepa)

- `L_jepa = (1 − cos(ẑ_B, z_B.detach())) + λ_vicreg · Reg(z_B)` — `Reg` = varian+covariance gaya VICReg, pakai ulang parameter `jepa_head` (λ_vicreg=0.1, ζ=1.0, γ adaptif RMS-std/√dim — sudah teruji: holdout cosine 0.0239, γ≈0.0146).
- **λ1(step):** 0 selama `warmup_frac` (default 20% step) → ramp linear ke `lambda_max` (default **0.1**; sweep {0.03, 0.1, 0.3} di ablation). Sesuai dokumen §6: "bobot λ kecil di awal, naik bertahap".
- **Guard kolaps (§10 dokumen):** monitor std z_A/z_B & ẑ_B per log interval di `runs/ronde-N.json` (`jepa_t1.std_a/std_b/std_pred`); alert jika < 0,5× nilai awal; rollback otomatis λ1→0 untuk ronde berjalan jika kolaps terdeteksi 2 interval berturut.
- **Monitor konflik gradien (§10):** log cosine gradien L_token vs L_jepa per N step (audit menemukan JEPA decoder-visible memberi cosine positif vs CE — itu arah yang sehat; cosine negatif persisten = konflik).

### 4.4 Alternatif tanpa dua view: STP (fallback terverifikasi)

STP (2602.22617, ✅ abstrak) adalah regularizer gaya JEPA yang **tidak butuh multi-view eksplisit** — mengurung trajektori hidden-state pada neighborhood geodesik. Jika alignment dua-view gagal/berbunyi (audit-style null) atau konflik gradien persisten, fallback = loss STP pada trajektori token solusi (tanpa pasangan view). Implementasi fallback = varian `jepa_t1.mode="stp"`; dipicu hanya jika aturan keputusan §4.7 menyatakan view-primary gagal. (Catatan: dokumen menyebut LLM-JEPA "butuh dua pandangan" — STP adalah jalan keluar yang sudah terverifikasi dari dokumen yang sama.)

### 4.5 Perubahan kode (per file)

| File | Perubahan |
|---|---|
| `src/jepa_t1.py` **(baru)** | Ekstraksi embedding dua view (pooling L2-normalized, pakai ulang helper `jepa_head`), forward predictor, loss (cosine+VICReg+λ schedule), monitor std, monitor cosine gradien. Murni torch — diuji via unit test CPU (mock tensor kecil) sebelum smoke Colab |
| `src/train_rft.py` | Subclass `Trainer` dengan `compute_loss` kustom: L_token apa adanya (mask −100, tidak berubah) + L_jepa bila `jepa_t1.enabled`. Simpan `predictor.pt` di `adapter-round-N/`. Log komponen loss + std ke ronde JSON |
| `configs/phase0.json` | Blok `"jepa_t1": {"enabled": false, "lambda_max": 0.1, "warmup_frac": 0.2, "vicreg": {"lambda": 0.1, "zeta": 1.0}, "ema": false, "mode": "views", "std_alert_frac": 0.5}` — **default false** = perilaku lama (backward-compat, pola sama dengan `log_candidates`) |
| `src/model_io.py` | Helper `embed_views(model, tok, prompts, solutions)` → (z_A, z_B) pooled dalam satu sesi forward/backward |
| `src/probe_fresh.py` **(baru)** | Probe tugas segar: sample K tugas/keluarga dengan seed baru (di luar data latih & kolam beku), pass@k sebelum vs sesudah adapter → metrik "learning gain" per ronde (sensitif, tidak jenuh). Mekanisme sampling task family reusable dari `run_round.py` |
| `src/sync.py` | Backup `jepa_t1/predictor.pt` per adapter (pola `backup_jepa` yang ada) |
| `src/evaluate.py` | **Tidak berubah** (kolam beku tetap jangkar; probe segar terpisah) |
| `src/run_round.py` | Teruskan config `jepa_t1` ke train_rft; tulis metrik jepa ke ronde JSON |
| README | Dokumentasi blok config + cara pakai probe |

### 4.6 Budget kompute T4

- Ekstra per step RFT: +1 forward view A (prompt, lebih pendek dari solusi) + backward predictor (1M param) + loss. Estimasi **+20–40% waktu step** (bukan 3× — peringatan 3× di dokumen/LLM-JEPA untuk versi penuh dengan view ganda & target encoder terpisah; versi minimal stop-grad jauh lebih murah). Memori: +1 seq view A per batch → kendalikan via `gradient_accumulation_steps` yang ada (max_seq_len 1024 tidak berubah).
- **Wajib smoke dulu:** `--smoke` dengan `jepa_t1.enabled=true` → verifikasi: kedua komponen loss ter-log, std tidak kolaps, `predictor.pt` tersimpan, tidak OOM, `candidates_accum.jsonl` & `dataset_accum.jsonl` tidak berubah isinya.
- Estimasi biaya ablation penuh (§4.7): 6 run × 5 ronde × ±25 menit ≈ **7,5–10 jam GPU T4**.

### 4.7 Protokol evaluasi (pra-registrasi, ≥3 seed sesuai §12.6 dokumen)

- **Arm A:** RFT murni (λ1=0; jalankan ulang dengan seed sama demi keadilan — history 10 ronde bukan kontrol yang setara). **Arm B:** RFT+T1 (lambda_max 0.1, mode views, stop-grad).
- **Seed:** {42, 43, 44} — memengaruhi init LoRA, urutan sampling, dan komposisi task pool.
- **Panjang:** 5 ronde per run (protokol fresh ronde 1–5 = zona belajar, sinyal paling kaya; perpanjang ke 10 hanya jika B menunjukkan promise).
- **Metrik primer:** *fresh-task pass@1 gain* per ronde (probe `src/probe_fresh.py`) — rata-rata 3 seed. Kolam beku jenuh tidak sensitif (Fase 0.5 + learnability doc sudah membuktikan).
- **Metrik sekunder:** pass@1 kolam beku (guard: tidak turun >5% relatif vs arm seed-matched); std embedding (tidak kolaps); cosine gradien (tidak konflik persisten); train_loss stabil.
- **Aturan keputusan (pra-registrasi — kunci melawan risiko null audit):** T1 DIADOPSI jika: B > A pada metrik primer di **≥2 dari 3 seed**, DAN tidak ada kolaps, DAN guard kolam beku lulus. Jika gagal → coba mode STP (§4.4) sekali; jika tetap gagal → **berhenti dengan jujur** (laporkan variance; jangan cari-cari subgrup yang signifikan — Bonferroni/Holm lesson dari audit).
- **Pelaporan:** mean ± std antar seed untuk semua metrik; semua run di-commit ke `runs/`.

---

## 5. JEPA-T2 — prediktor lulus/gagal, world model v0 (dokumen §9-T2)

### 5.1 Cakupan & batasan

- **Definisi v0:** `f(prompt, code) → P(pass)` — head **diskriminatif** di atas embedding encoder beku. Metrik dokumen §9-T2: akurasi + **kalibrasi** prediksi lulus/gagal, dan **penghematan eksekusi sandbox sebagai pre-filter tanpa menurunkan pass@1**.
- **Bukan** world model transisi penuh §7 (butuh state/action/next-state transisi yang belum ada di pipeline — lihat §2). Transisi edit penuh = prasyarat T3, di luar spek ini.
- **Bukan** pengganti verifier (§8): hanya menyaring/memprioritaskan; verifier eksekusi tetap satu-satunya sumber kebenaran; tidak ada klaim anti-halusinasi (§12.2).
- **Kalibrasi ulang terhadap verifier tiap ronde** (§8): T2 heads dilatih ulang per N ronde / saat distribusi bergeser (adapter baru) — murah (menit, §5.3).

### 5.2 Arsitektur & training

- **Encoder:** Qwen3-0.6B + adapter generasi aktif, **beku** — pakai ulang `jepa_head.py` + mekanisme embedding cache & fingerprint (`train_jepa.py`: cache invalid otomatis jika data/adapter sha berubah).
- **Head:** MLP ~1M → sigmoid. Fitur = pooled embedding (prompt ⊕ code). **Tidak ada fitur saat-inference yang bocor** (verdict, n_passed, error tidak boleh jadi input — hanya prompt+code; sama seperti yang tersedia bagi router di dalam loop).
- **Loss:** BCE dengan `pos_weight` untuk ketidakseimbangan kelas. **Kalibrasi:** temperature scaling pada validasi split (param tunggal, setelah training) — wajib dilaporkan ECE-nya.
- **Data:** `candidates_accum.jsonl`; dedup `(instance_id, norm_code)`; batch seimbang-per-keluarga (hindari AUC didominasi 2 keluarga — pelajaran Fase 0.5); gate data minimum §3.3.
- **Biaya:** encoder beku + cache → training menit-an di T4 (preseden Fase 0.5: 30 epoch dalam menit).

### 5.3 File baru & perubahan

| File | Isi |
|---|---|
| `src/train_t2.py` **(baru)** | Cache embedding (reused), latih head + pos_weight + temperature scaling; simpan `checkpoints/t2/head.pt` (+ metadata: sha data, sha adapter, ambang kalibrasi) |
| `src/t2_eval.py` **(baru)** | AUC, ECE (10 bin), kurva kalibrasi, breakdown per keluarga; split LOFO-family & by-task; **sweep ambang router** (recall(pass) vs fraction-skip) |
| `src/run_t2.py` **(baru)** | CLI: `train` / `eval` / `verdict` (gate check) + sync; pola `run_jepa.py` |
| `configs/t2.json` **(baru)** | Path data, split, params head, ambang gate, mode eval |
| `src/jepa_metrics.py` | + fungsi ECE & kurva kalibrasi (murni Python/numpy — bisa diuji lokal tanpa torch) |
| `src/sync.py` | Backup/restore `t2/head.pt` (~4 MB, drive + HF) |
| `src/run_round.py` | **Opsional & default OFF:** flag `use_router_t2` — lewati eksekusi sandbox kandidat ber-P(pass) < τ (hemat); kandidat yang dilewati dicatat `skipped_by_router` (tidak jadi "gagal" — jangan cemari statistik verifier). Hanya diaktifkan setelah gate §5.5 lulus |

### 5.4 Evaluasi

- **Set uji wajib kaya-negatif:** tugas segar / hasil harvest (§3.4). Kolam beku JANGAN dipakai sebagai set uji utama T2 (hanya guard).
- **Metrik:** AUC (ranking), **ECE ≤ target** (kalibrasi), per-keluarga; dua holdout: LOFO-family (generalisasi lintas keluarga) & by-task.
- **Protokol router (penghematan sandbox, metrik dokumen §9-T2):** pada set uji holdout, sweep τ; laporkan *fraction eksekusi yang bisa dilewati* pada **recall(pass) ≥ 0.99** (≤1% kandidat lulus yang salah-skip). Uji end-to-end: 1 ronde loop penuh dengan router aktif → pass@1 kolam beku tidak boleh turun (guard) + jumlah eksekusi sandbox turun (laporkan absolut & relatif).

### 5.5 Gate (pra-registrasi; angka dapat disetel user sebelum eksekusi)

T2 dinyatakan LULUS jika (pada holdout LOFO + by-task, set kaya-negatif):
1. **AUC ≥ 0.85**, dan
2. **ECE ≤ 0.05** (setelah temperature scaling), dan
3. **Penghematan ≥ 30%** eksekusi sandbox pada recall(pass) ≥ 0.99, dan
4. **Guard:** pass@1 kolam beku tidak turun pada ronde dengan router aktif.

**Aturan keputusan (E1 — ambiguitas dishankan; pra-registrasi, tetap dapat disetel user sebelum eksekusi):**
- AUC dan ECE dihitung **terpisah per split holdout** (LOFO-family dan by-task); kriteria 1–3 adalah **konjungsi**: kedua split harus lolos. AUC pooled lintas-split dilaporkan informatif saja, tidak menentukan verdict.
- AUC per-keluarga dilaporkan terpisah; keluarga dengan <5 negatif di split itu dikecualikan dari laporan per-keluarga (rapuh) tapi tetap masuk AUC split. Keluarga dengan AUC <0.70 (n≥5) ditandai item diagnostik, tidak memblokir gate.
- Temperature scaling di-fit **hanya pada split latih** (tidak pernah pada holdout); penghematan (kriteria 3) dihitung pada union set holdout.

Gagal gate → diagnostik dulu (distribusi kelas? keluarga mana yang memburuk? kalibrasi per-keluarga?), jangan longgarkan gate setelah tahu hasil (HARKing).

### 5.6 Hubungan dengan Fase 0.5 (jepa_head)

- Fase 0.5 = prediktor **generatif** (regresi ke embedding solusi, dilatih HANYA dari winner) → sinyal rerank (hit@1 1.0, lift +0.375) — aset dipertahankan untuk eksperimen rerank.
- T2 = **diskriminatif**, dua kelas, terkalibrasi → memperbaiki cacat desain gate AUC Fase 0.5 (tanpa kelas negatif + kolam jenuh).
- T2 berpotensi menelan use-case rerank: skor P(pass) untuk mengurutkan kandidat = rerank by-calibrated-probability. Eksperimen pembanding di `t2_eval` (rerank hit@1 via P(pass) vs via cosine Fase 0.5).

---

## 6. Integrasi Fase 1 (skeleton — keputusan terpisah)

Spek ini sengaja TIDAK menggabungkan dengan rencana Fase 1 (proposer berevolusi + reward learnability). Titik sambung yang sudah jelas:
- **T2 = router Fase 1:** penghematan eksekusi sandbox di tugas segar (metrik dokumen §9-T2 persis kebutuhan Fase 1 yang compute-constrained).
- **Reward learnability = kurikulum proposer:** T2 P(pass) per tugas/keluarga di zona belajar = sinyal "tugas mana yang masih mendidik" (menggantikan/melengkapi probe pass@1 task-tunggal yang mahal).
- **T1 = learner yang lebih baik di dalam loop** — jika diadopsi, ronde Fase 1 memakainya.
Urutan disarankan: T1 & T2 dulu (spek ini) → Fase 1 mengadopsi komponen yang LULUS gate.

---

## 7. Risiko & kriteria berhenti (dokumen §10 + audit)

| Risiko | Mitigasi di spek ini |
|---|---|
| Hasil null vs noise seed (audit: structured null, 22 auxiliary) | Pra-registrasi §4.7/§5.5; ≥3 seed + varians; metrik sensitif (tugas segar); berhenti jujur, tanpa subgrup-shopping |
| Kolaps shared-z | Stop-grad + VICReg + monitor std + rollback λ otomatis (§4.3) |
| Konflik gradien L_token vs L_jepa | Monitor cosine gradien per N step; rollback; fallback STP |
| Data negatif tipis (model jenuh) | Gate §3.3; harvest bootstrap; hard-task mining Fase 1; replay alami `candidates_accum.jsonl` |
| Sirkularitas (model menilai dirinya) | Kolam beku tak pernah dilatih; verifier = jangkar; T2 dievaluasi tugas segar; router tidak menggantikan verifier |
| Kompute T4 | Versi minimal (+20–40%/step, bukan 3×); smoke dulu; estimasi ablation 7,5–10 jam |
| Kebocoran fitur T2 | Hanya prompt+code sebagai input (§5.2); verdict/n_passed/error terlarang |

---

## 8. Urutan implementasi & effort

1. **Akumulasi data (jalan otomatis, Rp 0):** `candidates_accum.jsonl` tumbuh tiap ronde run riil berikutnya._opsional:_ harvest bootstrap 1–2 jam GPU jika butuh cepat.
2. **T1 (±1 hari kerja agent + ±8–10 jam GPU):** `jepa_t1.py` → `train_rft.py` → unit test CPU → smoke Colab → ablation 3 seed × 2 arm × 5 ronde. Keputusan adopsi per §4.7.
3. **T2 (±1 hari kerja agent + menit GPU, setelah gate data §3.3 terpenuhi):** `train_t2.py`/`t2_eval.py`/`run_t2.py` → LOFO eval → sweep router → gate §5.5.
4. **Integration decision → rencana Fase 1** (§6), terpisah.

---

## 9. Pertanyaan terbuka untuk user

> **STATUS: SEMUA DIPUTUS (2026-12-21)** — keputusan final + implikasinya di §11. Pertanyaan di bawah dipertahankan sebagai rekam jejak.

- **Q1 (view T1):** mulai dengan view primer (spec→solusi) saja, atau sekalian mode kedua (pasangan solusi-se-tugas, 1.236 pasangan tersedia)? Rekomendasi: primer dulu, sekunder sebagai ablation T4.
- **Q2 (panjang ablation):** 5 ronde (hemat, sinyal zona belajar) atau 10 ronde (setara history)? Rekomendasi: 5 dulu.
- **Q3 (harvest bootstrap):** jalankan sekarang (butuh run sampling-only di Colab, ±1–2 jam) atau tunggu akumulasi run fresh berikutnya? *(Data ronde 11 memperjelas: yield model jenuh hanya 0,8% — akumulasi run lanjutan bukan sumber negatif yang realistis; pilihan riil = ronde awal run fresh (±41% negatif di model dasar) atau harvest di tugas segar/sulit.)*
- **Q4 (target encoder):** stop-grad (default, aman T4) sebagai primer; EMA tetap opsi ablation — OK?
- **Q5 (gate T2):** angka §5.5 (AUC 0.85 / ECE 0.05 / hemat 30%) disetujui atau adjust?
- **Q6:** integrate dengan Fase 1 setelah T1/T2, atau biarkan T1/T2 berdiri dulu?

## 10. Jawaban atas §13 dokumen (pertanyaan terbuka desain)

- **Predictor pikiran vs dunia share bobot atau pisah?** Spek ini memilih **share** (versi minimal dokumen; preseden LAGO: satu prediktor, dua mode regresi). Pemisahan = ablation T4 — sesuai rekomendasi dokumen.
- **Seberapa besar loss JEPA membantu model 0.6B di tugas kode?** Belum terbukti — justru itu yang diukur ablation §4.7. Audit (2605.15394) memberi prior kuat: kemungkinan null signifikan; karena itu aturan keputusan pra-registrasi & fallback STP.
- **Apakah prediksi lulus/gagal cukup terkalibrasi untuk pre-filter?** Ditjawab empiris oleh gate §5.5 (ECE ≤ 0.05 + recall(pass) ≥ 0.99 pada penghematan ≥30%) di set kaya-negatif — bukan kolam jenuh.

---

## 11. Keputusan user (2026-12-21) — spec DIKUNCI

Semua pertanyaan §9 diputus user satu per satu; **semua sesuai rekomendasi**. Rekap + implikasi operensial:

| Q | Keputusan | Implikasi untuk implementasi |
|---|---|---|
| **Q1** (view T1) | **View primer dulu** (spec→solusi) | View sekunder (1.236 pasangan solusi-se-tugas) = **ablation T4**. T1 wajib: hanya view primer (§3.2). Mekanik = perpanjangan Fase 0.5. |
| **Q2** (panjang ablation) | **5 ronde dulu** | §4.7: 6 run × 5 ronde × ~25 mnt ≈ 7,5–10 jam GPU. Perpanjang ke 10 **hanya jika** Arm B promise di ≥2 seed. |
| **Q3** (sumber negatif T2) | **(a) Run fresh ronde 1→5** | Negatif kaya (~41%, zona belajar) dipanen **gratis** via logging `candidates_accum.jsonl`. **Harvest bootstrap (§3.3) = CADANGAN**, bukan primer. Koherensi §3.4 single-generasi: pilih adapter dominan ATAU rekali-brasi T2 per generasi (router always matches active adapter). |
| **Q4** (target encoder) | **stop-grad dulu** | §4.2: z_B = `detach()` dari forward backbone yang sama (tanpa salinan model kedua, aman T4). **EMA = ablation** bila monitor std (§4.3) menunjukkan kolaps/oscilasi. |
| **Q5** (gate T2) | **Setujui §5.5 apa adanya** | AUC ≥ 0.85 · ECE ≤ 0.05 (setelah temperature scaling) · hemat ≥ 30% sandbox @ recall(pass) ≥ 0.99 · guard pass@1 kolam beku tak turun. **Pra-registrasi = kunci anti-HARKing**; angka TIDAK boleh dilonggarkan setelah lihat hasil. |
| **Q6** (integrasi Fase 1) | **T1/T2 berdiri dulu** | §6: Fase 1 **mengadopsi komponen yang LULUS gate** saja. Tidak ada suntikan Fase 1 sekarang; scope T1/T2 tetap bersih dengan gate & aturan keputusan sendiri. |

**Konsekuensi urutan kerja (§8 diperbarui):**
1. **Run fresh ronde 1→5** (Colab, ~2 jam) — sekaligus (i) Harvest negatif T2 yang kaya (Q3-a) dan (ii) kontrol Arm A untuk ablation T1. Logging kandidat sudah aktif → negatif terpanen otomatis.
2. **Implementasi T1** (tanpa GPU): `src/jepa_t1.py` + subclass `train_rft.py` + `src/probe_fresh.py` + unit test CPU → smoke Colab → ablation 3 seed × 2 arm × 5 ronde (Q2).
3. **T2** setelah gate data §3.3 terpenuhi dari run fresh: `train_t2.py`/`t2_eval.py`/`run_t2.py` → LOFO eval → sweep router → gate §5.5 (Q5).
4. **Fase 1** mengadopsi komponen lulus gate (Q6) — keputusan terpisah nanti.

**Status spec: APPROVED.** Tidak ada pertanyaan terbuka yang blockers implementasi.

**Update implementasi (2026-12-23):** T1 SELESAI (core `f119b3b` + torch `948da4f` + fix device `93fa1e7`) dan **smoke Colab LOLUS** (5 ronde: `enabled=true`, `lambda_final=0.06875`, `rolled_back=false`, predictor 1.05M param, tidak crash). Deviasi urutan: implementasi T1 + smoke dikerjakan **sebelum** run fresh 1→5 (rencana awal: run fresh dulu). Dampak: **tidak ada** pada keputusan Q1–Q6 — kontrol Arm A (fresh run, `jepa_t1.enabled=false`) dan ablation Arm B tetap sesuai config; harvest negatif tetap terpanen otomatis selama run fresh (`log_candidates` aktif). `src/probe_fresh.py` (`fb1045e`) siap mengestimasi yield tugas segar sebelum komit run fresh (hemat kuota).

---

*Lahir dari: diskusi A/B (logging kandidat → smoke → spek), commit `e7bcfa9`, smoke test 2026-12-20, verifikasi arXiv 2026-12-20. Keputusan user 2026-12-21 (§11).*
