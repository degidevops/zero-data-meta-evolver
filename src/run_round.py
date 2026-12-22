"""Orkestrasi satu ronde Fase 0: sample -> verifikasi -> akumulasi -> RFT -> eval -> log.

Alur per ronde r:
  1. Sample tugas kolam latihan (seed = tasks_base + r, seimbang antar keluarga;
     keluarga mati bisa di-skip — lihat gerbang dead_family_gate)
  2. Generate n_samples solusi/tugas dengan model saat ini (base + adapter r-1)
  3. Verifikasi semua solusi (sandbox + hidden tests) -> reward biner
  3b. (flag log_candidates) Logging SEMUA kandidat — lulus & gagal — plus verdict
      verifier ke candidates_accum.jsonl; bahan latih prediktor lulus/gagal
      (JEPA-T2). Solusi gagal TIDAK pernah masuk dataset RFT (dataset_accum.jsonl).
  4. Akumulasi solusi unik yang lulus ke dataset (di-cap & seimbang per keluarga)
  5. Latih adapter LoRA BARU dari base pada dataset akumulasi -> round-r/
  6. Evaluasi model (base + adapter r) pada kolam eval beku: pass@1 & pass@k
  7. Tulis runs/ronde-r.json + append runs/log.md; gerbang collapse stop loop

Pemakaian (dari root repo):
    python -m src.run_round --config configs/phase0.json [--smoke]
    python -m src.run_round --rounds 5 --start-round 3   # lanjut manual dari ronde 3
    python -m src.run_round --fresh                     # mulai bersih dari ronde 1

Default: AUTO-RESUME — bila checkpoints/ memuat adapter, loop lanjut dari
ronde berikutnya (setelah Colab reset + restore dari Drive/Hub, jalankan ulang
sel yang sama; training tidak mengulang). Setiap ronde juga otomatis:
backup checkpoint (Drive/HF Hub) + push runs/ ke GitHub (lihat src/sync.py).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

try:
    from src import taskgen, verifier, model_io, train_rft, evaluate
except ImportError:  # dijalankan sebagai skrip langsung
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src import taskgen, verifier, model_io, train_rft, evaluate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(ROOT, "configs", "phase0.json")


# ---------------------------------------------------------------------------
# Util
# ---------------------------------------------------------------------------

def load_config(path):
    with open(path) as f:
        return json.load(f)


def git_hash():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, cwd=ROOT, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


norm_code = verifier.norm_code  # definisi tunggal (dipakai bersama jepa_eval — P3)


def load_accum(path):
    """A1: recovery per-baris — baris korup dilewati dengan warning, tidak
    mematikan seluruh resume; tulis atomik membuat korupsi jarang terjadi."""
    if not os.path.exists(path):
        return []
    out, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    if bad:
        print(f"⚠️ load_accum: {bad} baris korup dilewati di {path} — "
              "pertimbangkan restore salinan sehat dari HF Hub/Drive")
    return out


def save_accum(path, examples):
    """A1: atomik (.tmp + fsync + os.replace) — crash di tengah tulis tidak
    lagi meninggalkan dataset_accum.jsonl terpotong (resume berikutnya
    dulu gagal total karena json.loads telanjang)."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_candidates(path, records, r):
    """Tulis file log kandidat: pertahankan baris ronde lain, ganti baris ronde r.

    Idempoten — bila ronde yang sama dijalankan ulang (resume/crash), entri
    lamanya diganti, bukan diduplikasi. Tulis via .tmp + os.replace supaya
    file lama tetap utuh bila proses mati di tengah jalan. Return jumlah
    baris total setelah write.
    """
    existing = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    existing.append(line)  # baris korup: pertahankan apa adanya
                    continue
                if d.get("round") != r:
                    existing.append(line)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for line in existing:
            f.write(line + "\n")
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return len(existing) + len(records)


def balance_cap(examples, cap, seed=0):
    """Potong dataset ke `cap` contoh dengan kuota merata antar keluarga."""
    if len(examples) <= cap:
        return examples
    rng = random.Random(seed)
    by_fam = {}
    for ex in examples:
        by_fam.setdefault(ex["family"], []).append(ex)
    fams = sorted(by_fam)
    for f in fams:
        rng.shuffle(by_fam[f])
    idx = {f: 0 for f in fams}
    out = []
    while len(out) < cap:
        added = False
        for f in fams:
            if idx[f] < len(by_fam[f]):
                out.append(by_fam[f][idx[f]])
                idx[f] += 1
                added = True
                if len(out) >= cap:
                    break
        if not added:
            break
    return out


def families_dead(runs_dir, current_round, cfg):
    """Gerbang keluarga mati: kembalikan himpunan keluarga tugas yang terbukti
    0 pass di SEMUA riwayat ronde (batch dengan family signature sama).

    Aktif hanya bila cfg["dead_family_gate"] ada dan riwayat >= min_rounds
    file ronde yang cocok signature-nya. File tanpa field 'families_sig'
    (riwayat lama) diabaikan. Keluarga yang pernah >= 1 pass tidak pernah
    dianggap mati (pernah terverifikasi -> bahan dataset yang hidup).
    """
    gate = cfg.get("dead_family_gate") or {}
    if not gate or cfg.get("_smoke"):
        return set()
    min_rounds = gate.get("min_rounds", 3)
    sig = taskgen.families_signature()
    by_fam, n_hist = {}, 0
    if os.path.isdir(runs_dir):
        for fname in sorted(os.listdir(runs_dir)):
            if not (fname.startswith("ronde-") and fname.endswith(".json")):
                continue
            try:
                with open(os.path.join(runs_dir, fname)) as f:
                    d = json.load(f)
            except Exception:
                continue
            if d.get("smoke") or d.get("families_sig") != sig:
                continue
            if d.get("round", 0) >= current_round:
                continue
            n_hist += 1
            for pt in (d.get("sampling") or {}).get("per_task", []):
                st = by_fam.setdefault(pt["family"], [0, 0])
                st[0] += pt.get("n_passed", 0)
                st[1] += pt.get("n_samples", 0)
    if n_hist < min_rounds:
        return set()
    return {f for f, (p, n) in by_fam.items() if n > 0 and p == 0}


def append_log_md(runs_dir, d):
    path = os.path.join(runs_dir, "log.md")
    header = ("# Log Ronde Training — Zero-Data Meta-Evolver (Fase 0)\n\n"
              "| Ronde | Waktu (UTC) | Git | Tugas | Pass Rate Sampel | "
              "Data Akum | Train Loss | Eval pass@1 | Status |\n"
              "|---|---|---|---|---|---|---|---|---|\n")
    tr = d.get("train") or {}
    sk = d.get("sampling", {}).get("skipped_families") or []
    n_tasks_col = str(d["sampling"]["n_tasks"])
    if sk:
        n_tasks_col += f" (skip: {', '.join(sk)})"
    row = (f"| {d['round']} | {d['timestamp'][:16].replace('T', ' ')} | {d['git']} "
           f"| {n_tasks_col} "
           f"| {d['sampling']['pass_rate']:.2f} ({d['sampling']['unique_verified']} unik) "
           f"| {d['accum_size']} | {tr.get('train_loss', '-')} "
           f"| {d['eval']['pass@1']:.3f} | {d['status']} |\n")
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(header)
    with open(path, "a") as f:
        f.write(row)


# ---------------------------------------------------------------------------
# Satu ronde
# ---------------------------------------------------------------------------

def run_round(r, cfg, log=print, restore_failed=False):
    t0 = time.time()
    ckpt = os.path.join(ROOT, cfg.get("output_dir", "checkpoints"))
    runs = os.path.join(ROOT, cfg.get("runs_dir", "runs"))
    os.makedirs(ckpt, exist_ok=True)
    os.makedirs(runs, exist_ok=True)
    accum_path = os.path.join(ckpt, "dataset_accum.jsonl")
    cand_path = os.path.join(ckpt, "candidates_accum.jsonl")
    log_candidates = bool(cfg.get("log_candidates", False))
    adapter_dir = os.path.join(ckpt, f"round-{r}")
    logf = lambda *a: log(f"[ronde {r}]", *a, flush=True)

    # --- 1. Kolam tugas ronde ini -----------------------------------------
    # M8: floor 1 — bila tasks_per_round < jumlah keluarga (20), per_fam
    # dibulatkan ke atas 1 sehingga total tugas per ronde bisa MELEBIHI nilai
    # config (mis. config 10 -> 20 keluarga x 1 = 20 tugas). Disengaja: semua
    # keluarga selalu terwakili.
    per_fam = max(1, cfg["tasks_per_round"] // len(taskgen.FAMILIES))
    tasks = taskgen.make_pool(per_fam, cfg["seeds"]["tasks_base"] + r,
                              f"train-r{r}")
    # Gerbang keluarga mati (opsional): skip keluarga yang terbukti 0 pass di
    # semua riwayat ronde — hemat generasi sia-sia; tiap retest_every ronde
    # semua keluarga disample lagi (kesempatan bangkit setelah prompt diperbaiki).
    skipped = []
    if cfg.get("dead_family_gate") and not cfg.get("_smoke"):
        dead = families_dead(runs, r, cfg)
        retest_every = cfg["dead_family_gate"].get("retest_every", 5)
        if dead and r % retest_every:
            skipped = sorted(dead)
            tasks = [t for t in tasks if t.family not in dead]
            logf(f"gerbang keluarga mati: skip {skipped} "
                 f"(retest penuh tiap ronde kelipatan {retest_every})")
        elif dead:
            logf(f"ronde retest: keluarga mati {sorted(dead)} disample lagi")
    n_fams = len({t.family for t in tasks})
    logf(f"{len(tasks)} tugas disample ({n_fams} keluarga x {per_fam})")

    # --- 2. Sampling model = base + adapter ronde sebelumnya ---------------
    model, tok = model_io.load_base(cfg["model"], cfg.get("dtype", "auto"))
    prev_adapter = os.path.join(ckpt, f"round-{r - 1}")
    if r > 1 and os.path.isdir(prev_adapter):
        model, tok = model_io.load_with_adapter(model, tok, prev_adapter)
        logf(f"adapter round-{r - 1} dimuat (model membaik antar ronde)")
    # E2: tag encoder pembuat kandidat ronde ini (spec §3.4 — "encoder =
    # adapter pembuat"). Cermin kondisi pemuatan di atas: adapter round-(r-1)
    # bila dimuat, jika tidak base. families_sig dihitung sekali per ronde.
    gen_adapter = prev_adapter if (r > 1 and os.path.isdir(prev_adapter)) else None
    gen_tag = model_io.model_tag(cfg["model"], gen_adapter)
    fams_sig = taskgen.families_signature()

    outs = model_io.generate_many(
        model, tok, [t.prompt for t in tasks],
        n_samples=cfg["samples_per_task"],
        max_new_tokens=cfg["max_new_tokens"],
        temperature=cfg["gen_temperature"], top_p=cfg["gen_top_p"],
        batch_size=cfg["gen_batch_size"])

    del model
    model_io.free_memory()

    # --- 3. Verifikasi semua solusi ----------------------------------------
    vt = cfg.get("verifier", {})
    timeout = vt.get("timeout_sec", 10)
    mem = vt.get("mem_limit_mb", 1024)
    verified, seen = [], set()
    cand_records = []
    n_sols = n_passed = 0
    per_task = []
    for task, samples in zip(tasks, outs):
        n_task_pass = 0
        for s in samples:
            n_sols += 1
            v = verifier.verify_solution(s, task, timeout, mem)
            code = verifier.extract_code(s)
            if log_candidates:
                # Log SEMUA kandidat (lulus & gagal) + verdict verifier — bahan
                # latih prediktor lulus/gagal JEPA-T2. Gagal tidak masuk RFT.
                cand_records.append({
                    "round": r, "family": task.family,
                    "instance_id": task.instance_id, "prompt": task.prompt,
                    "code": norm_code(code), "passed": bool(v["passed"]),
                    "n_passed": v.get("n_passed"), "total": v.get("total"),
                    "error": v.get("error"),
                    # E2: provenance encoder + signature keluarga — menegakkan
                    # "encoder = adapter pembuat" saat T2 dilatih (single-gen corpus).
                    "model_tag": gen_tag, "families_sig": fams_sig,
                })
            if v["passed"]:
                n_passed += 1
                n_task_pass += 1
                key = (task.instance_id, norm_code(code))
                if key not in seen:
                    seen.add(key)
                    verified.append({
                        "family": task.family, "instance_id": task.instance_id,
                        "prompt": task.prompt, "solution": norm_code(code),
                        "round": r,
                    })
        per_task.append({"instance_id": task.instance_id, "family": task.family,
                         "n_passed": n_task_pass, "n_samples": len(samples)})

    pass_rate = n_passed / max(1, n_sols)
    tasks_solved = sum(1 for t in per_task if t["n_passed"] > 0)
    logf(f"verifikasi: {n_passed}/{n_sols} solusi lulus ({pass_rate:.1%}); "
         f"{tasks_solved}/{len(tasks)} tugas terpecahkan")

    # --- 3b. Log kandidat (lulus + gagal) — bahan latih prediktor JEPA-T2 ----
    if log_candidates:
        n_cand_pass = sum(1 for c in cand_records if c["passed"])
        total_lines = save_candidates(cand_path, cand_records, r)
        logf(f"log kandidat: {len(cand_records)} baris ronde ini "
             f"({n_cand_pass} lulus / {len(cand_records) - n_cand_pass} gagal); "
             f"total {total_lines} baris -> {os.path.basename(cand_path)}")

    # --- 4. Akumulasi dataset (cap + seimbang) ------------------------------
    # A1: dedup lintas-ronde — bila ronde yang sama dijalankan ulang pasca
    # crash, winner dengan (instance_id, solution) sama tidak ditambahkan dua kali.
    prev_accum = load_accum(accum_path)
    seen_keys = {(e.get("instance_id"), e.get("solution")) for e in prev_accum}
    fresh = []
    n_dup = 0
    for e in verified:
        k = (e.get("instance_id"), e.get("solution"))
        if k in seen_keys:
            n_dup += 1
            continue
        seen_keys.add(k)
        fresh.append(e)
    if n_dup:
        logf(f"dedup: {n_dup} winner duplikat lintas-ronde dilewati (ronde diulang)")
    accum = prev_accum + fresh
    accum = balance_cap(accum, cfg["data"]["max_examples_total"])
    save_accum(accum_path, accum)
    logf(f"dataset akumulasi: {len(accum)} contoh (+{len(fresh)} baru)")

    # --- 5. Latih adapter LoRA baru (RFT) -----------------------------------
    train_stats = None
    if len(accum) > 0 and (verified or r == 1):
        train_stats = train_rft.train_rft(cfg["model"], accum, cfg, adapter_dir,
                                          log=logf)
        logf(f"adapter round-{r} tersimpan (loss={train_stats['train_loss']})")
    else:
        logf("tidak ada solusi terverifikasi baru — training dilewati")

    # --- 6. Evaluasi held-out beku ------------------------------------------
    # A2/F1: bila training ronde ini dilewati, evaluasi adapter terakhir yang
    # ADA (bukan base model polos) dan tandai NO_NEW_DATA — jika tidak, gerbang
    # collapse membandingkan model berbeda dan bisa membunyikan alarm palsu.
    eval_adapter = adapter_dir if train_stats is not None else None
    if train_stats is None:
        for rr in range(r - 1, 0, -1):
            cand = os.path.join(ckpt, f"round-{rr}")
            if os.path.isdir(cand):
                eval_adapter = cand
                break
    eval_pool = taskgen.make_pool(cfg["eval_pool_per_family"],
                                  cfg["seeds"]["eval"], "eval-frozen")
    model, tok = model_io.load_base(cfg["model"], cfg.get("dtype", "auto"))
    if eval_adapter and os.path.isdir(eval_adapter):
        model, tok = model_io.load_with_adapter(model, tok, eval_adapter)
    metrics = evaluate.evaluate_model(model, tok, eval_pool, cfg, log=logf)
    if train_stats is None:
        metrics["no_new_data"] = True
        logf("eval memakai adapter "
             f"{os.path.basename(eval_adapter) if eval_adapter else '(base, tidak ada adapter)'}"
             " — training ronde ini dilewati (NO_NEW_DATA)")
    del model
    model_io.free_memory()

    # --- 7. Log + gerbang collapse ------------------------------------------
    status = "ok"
    gate = cfg.get("collapse_gate")
    prev_path = os.path.join(runs, f"ronde-{r - 1}.json")
    # A2/F1: gerbang hanya aktif bila ronde ini melatih adapter baru — model
    # ronde yang skip training (adapter lama) tidak boleh memicu alarm palsu.
    if gate and r > 1 and train_stats is not None and os.path.exists(prev_path):
        with open(prev_path) as f:
            prev_p1 = json.load(f).get("eval", {}).get("pass@1")
        if prev_p1 and metrics["pass@1"] < gate * prev_p1:
            status = "COLLAPSE_WARNING"
            logf(f"⚠️ COLLAPSE: pass@1 turun di bawah {gate}x ronde sebelumnya")

    d = {
        "round": r,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git": git_hash(),
        "smoke": bool(cfg.get("_smoke")),
        "config": cfg,
        "families_sig": fams_sig,
        "sampling": {
            "n_tasks": len(tasks), "n_solutions": n_sols,
            "pass_rate": round(pass_rate, 4), "tasks_solved": tasks_solved,
            "unique_verified": len(verified), "per_task": per_task,
            "skipped_families": skipped,
            "candidates_logged": (len(cand_records) if log_candidates else None),
        },
        "accum_size": len(accum),
        "train": train_stats,
        # JEPA-T1: ringkasan loss laten (null bila jepa_t1.enabled=false).
        "jepa": (train_stats or {}).get("jepa"),
        "eval": metrics,
        "status": status,
        "seconds": round(time.time() - t0, 1),
    }
    ronde_path = os.path.join(runs, f"ronde-{r}.json")
    tmp = ronde_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, ronde_path)
    append_log_md(runs, d)

    # --- 8. Sinkronisasi otomatis (best-effort; smoke tidak pernah sync) ----
    if not cfg.get("_smoke"):
        try:
            from src import sync
            if restore_failed:
                # C4: restore sesi ini gagal/tak terverifikasi -> state remote
                # tidak diketahui -> JANGAN timpa backup HF/Drive (masih bisa
                # berisi riwayat sehat). Sync log git tetap aman (append-only).
                logf("⚠️ backup checkpoint REMOTE DILEWATI ronde ini — restore sesi "
                     "ini gagal; state remote TIDAK ditimpa. Pulihkan manual via "
                     "sync.restore_checkpoints lalu jalankan ulang ronde ini.")
            else:
                sync.backup_checkpoints(ckpt, r, cfg, log=logf)
            sync.git_sync_logs(d, cfg, log=logf)
        except Exception as e:
            logf(f"⚠️ sync gagal (training tidak terpengaruh): {e}")
    return d


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Fase 0 zero-data self-play loop")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--smoke", action="store_true",
                    help="mode uji cepat: angka kecil, verifikasi pipeline end-to-end")
    ap.add_argument("--rounds", type=int, default=None,
                    help="override jumlah ronde (default dari config)")
    ap.add_argument("--start-round", type=int, default=None,
                    help="lanjut manual dari ronde ini (default: auto-resume "
                         "dari checkpoint terakhir)")
    ap.add_argument("--fresh", action="store_true",
                    help="mulai bersih dari ronde 1: hapus checkpoints lokal "
                         "dan abaikan state remote")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.smoke:
        cfg["_smoke"] = True
        # smoke test TIDAK boleh menyentuh runs/ & checkpoints/ riil (dan tidak sync)
        cfg["runs_dir"] = "runs_smoke"
        cfg["output_dir"] = "checkpoints_smoke"
        cfg["tasks_per_round"] = 40          # 2 per keluarga (20 keluarga)
        cfg["samples_per_task"] = 2
        cfg["max_new_tokens"] = 256
        cfg["eval_pool_per_family"] = 2      # 30 tugas eval
        cfg["eval_pass_k"] = 2
        cfg["gen_batch_size"] = 4
        cfg["train"]["max_steps"] = 4
        cfg["train"]["per_device_train_batch_size"] = 2
        cfg["train"]["logging_steps"] = 1
        print("=== MODE SMOKE: pipeline diverifikasi dengan angka kecil ===")

    ckpt = os.path.join(ROOT, cfg.get("output_dir", "checkpoints"))
    restore_failed = False  # C4: True bila restore sesi gagal (skip backup remote)
    if args.smoke:
        start = 1
    elif args.fresh:
        # M4: beri peringatan sebelum menghapus candidates_accum.jsonl (bahan JEPA-T2).
        cand_local = os.path.join(ckpt, "candidates_accum.jsonl")
        if os.path.exists(cand_local):
            try:
                with open(cand_local, encoding="utf-8") as f:
                    n_cand = sum(1 for ln in f if ln.strip())
            except OSError:
                n_cand = "?"
            print(f"⚠️ MODE FRESH: candidates_accum.jsonl ({n_cand} baris — bahan "
                  "JEPA-T2) akan dihapus dari lokal. Backup terakhir ada di HF "
                  "Hub/Drive (bisa dipulihkan via restore_checkpoints).")
        if os.path.isdir(ckpt):
            shutil.rmtree(ckpt)
        os.makedirs(ckpt, exist_ok=True)
        # P2/F2: arsipkan riwayat ronde agar gerbang dead-family + log benar-benar
        # mulai bersih (dulunya manual — preseden de792cf).
        runs_dir = os.path.join(ROOT, cfg.get("runs_dir", "runs"))
        n_arch = 0
        if os.path.isdir(runs_dir):
            old_logs = [f for f in sorted(os.listdir(runs_dir))
                        if f.startswith("ronde-") and f.endswith(".json")]
            if old_logs:
                ts = time.strftime("%Y%m%d-%H%M%S")
                adir = os.path.join(runs_dir, "archive", f"fresh-{ts}")
                os.makedirs(adir, exist_ok=True)
                for f in old_logs:
                    shutil.move(os.path.join(runs_dir, f), os.path.join(adir, f))
                    n_arch += 1
                lg = os.path.join(runs_dir, "log.md")
                if os.path.exists(lg):
                    shutil.move(lg, os.path.join(adir, "log.md"))
        start = 1
        print(f"=== MODE FRESH: mulai dari ronde 1 — {n_arch} log ronde diarsipkan "
              "ke runs/archive/fresh-<ts>/; state remote (HF/Drive) akan ditimpa "
              "oleh fresh run ini ===")
    else:
        # Pulihkan state dari storage persisten bila lokal kosong (Colab reset)
        try:
            from src import sync
            # C4: hasil tri-state — "failed" = state remote tidak diketahui ->
            # backup remote sesi ini dilewati (jangan timpa riwayat yang mungkin sehat).
            rstat = sync.restore_checkpoints(ckpt, cfg, print)
            restore_failed = (rstat == "failed")
            start = args.start_round or sync.detect_start_round(ckpt, print)
        except Exception as e:
            print(f"⚠️ sync/restore gagal — lanjut tanpa resume: {e}")
            restore_failed = True
            start = args.start_round or 1
        if args.start_round is not None:
            start = args.start_round  # override eksplisit selalu menang
        if start > 1:
            print(f"=== RESUME: state ronde 1..{start - 1} terdeteksi — "
                  f"lanjut dari ronde {start} (pakai --fresh untuk mulai bersih) ===")
        else:
            print("ℹ️ Mulai dari ronde 1 — tidak ada state lama yang dipulihkan. "
                  "Bila ini sesi Colab baru: pastikan HF_TOKEN ter-set (cek output "
                  "sel setup) supaya checkpoint di-restore otomatis dari HF Hub.")

    rounds = args.rounds or cfg["rounds"]
    for r in range(start, start + rounds):
        d = run_round(r, cfg, restore_failed=restore_failed)
        if d["status"] == "COLLAPSE_WARNING":
            print("\n⚠️ Collapse terdeteksi — loop dihentikan sebelum merusak model.")
            print("Lihat runs/ untuk detail. Ini WORKING AS DESIGNED (gerbang anti-collapse).")
            break

    print(f"\nSelesai. Log: {os.path.join(ROOT, cfg.get('runs_dir', 'runs'))}/log.md")


if __name__ == "__main__":
    main()
