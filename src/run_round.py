"""Orkestrasi satu ronde Fase 0: sample -> verifikasi -> akumulasi -> RFT -> eval -> log.

Alur per ronde r:
  1. Sample tugas kolam latihan (seed = tasks_base + r, seimbang antar keluarga)
  2. Generate n_samples solusi/tugas dengan model saat ini (base + adapter r-1)
  3. Verifikasi semua solusi (sandbox + hidden tests) -> reward biner
  4. Akumulasi solusi unik yang lulus ke dataset (di-cap & seimbang per keluarga)
  5. Latih adapter LoRA BARU dari base pada dataset akumulasi -> round-r/
  6. Evaluasi model (base + adapter r) pada kolam eval beku: pass@1 & pass@k
  7. Tulis runs/ronde-r.json + append runs/log.md; gerbang collapse stop loop

Pemakaian (dari root repo):
    python -m src.run_round --config configs/phase0.json [--smoke]
    python -m src.run_round --rounds 5 --start-round 3   # lanjut setelah terputus
"""
from __future__ import annotations

import argparse
import json
import os
import random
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


def norm_code(code):
    return "\n".join(line.rstrip() for line in (code or "").strip().splitlines())


def load_accum(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def save_accum(path, examples):
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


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


def append_log_md(runs_dir, d):
    path = os.path.join(runs_dir, "log.md")
    header = ("# Log Ronde Training — Zero-Data Meta-Evolver (Fase 0)\n\n"
              "| Ronde | Waktu (UTC) | Git | Tugas | Pass Rate Sampel | "
              "Data Akum | Train Loss | Eval pass@1 | Status |\n"
              "|---|---|---|---|---|---|---|---|---|\n")
    tr = d.get("train") or {}
    row = (f"| {d['round']} | {d['timestamp'][:16].replace('T', ' ')} | {d['git']} "
           f"| {d['sampling']['n_tasks']} "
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

def run_round(r, cfg, log=print):
    t0 = time.time()
    ckpt = os.path.join(ROOT, cfg.get("output_dir", "checkpoints"))
    runs = os.path.join(ROOT, cfg.get("runs_dir", "runs"))
    os.makedirs(ckpt, exist_ok=True)
    os.makedirs(runs, exist_ok=True)
    accum_path = os.path.join(ckpt, "dataset_accum.jsonl")
    adapter_dir = os.path.join(ckpt, f"round-{r}")
    logf = lambda *a: log(f"[ronde {r}]", *a, flush=True)

    # --- 1. Kolam tugas ronde ini -----------------------------------------
    per_fam = max(1, cfg["tasks_per_round"] // len(taskgen.FAMILIES))
    tasks = taskgen.make_pool(per_fam, cfg["seeds"]["tasks_base"] + r,
                              f"train-r{r}")
    logf(f"{len(tasks)} tugas disample ({len(taskgen.FAMILIES)} keluarga x {per_fam})")

    # --- 2. Sampling model = base + adapter ronde sebelumnya ---------------
    model, tok = model_io.load_base(cfg["model"], cfg.get("dtype", "auto"))
    prev_adapter = os.path.join(ckpt, f"round-{r - 1}")
    if r > 1 and os.path.isdir(prev_adapter):
        model, tok = model_io.load_with_adapter(model, tok, prev_adapter)
        logf(f"adapter round-{r - 1} dimuat (model membaik antar ronde)")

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
    n_sols = n_passed = 0
    per_task = []
    for task, samples in zip(tasks, outs):
        n_task_pass = 0
        for s in samples:
            n_sols += 1
            v = verifier.verify_solution(s, task, timeout, mem)
            if v["passed"]:
                n_passed += 1
                n_task_pass += 1
                code = verifier.extract_code(s)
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

    # --- 4. Akumulasi dataset (cap + seimbang) ------------------------------
    accum = load_accum(accum_path) + verified
    accum = balance_cap(accum, cfg["data"]["max_examples_total"])
    save_accum(accum_path, accum)
    logf(f"dataset akumulasi: {len(accum)} contoh (+{len(verified)} baru)")

    # --- 5. Latih adapter LoRA baru (RFT) -----------------------------------
    train_stats = None
    if len(accum) > 0 and (verified or r == 1):
        train_stats = train_rft.train_rft(cfg["model"], accum, cfg, adapter_dir,
                                          log=logf)
        logf(f"adapter round-{r} tersimpan (loss={train_stats['train_loss']})")
    else:
        logf("tidak ada solusi terverifikasi baru — training dilewati")

    # --- 6. Evaluasi held-out beku ------------------------------------------
    eval_pool = taskgen.make_pool(cfg["eval_pool_per_family"],
                                  cfg["seeds"]["eval"], "eval-frozen")
    model, tok = model_io.load_base(cfg["model"], cfg.get("dtype", "auto"))
    if os.path.isdir(adapter_dir):
        model, tok = model_io.load_with_adapter(model, tok, adapter_dir)
    metrics = evaluate.evaluate_model(model, tok, eval_pool, cfg, log=logf)
    del model
    model_io.free_memory()

    # --- 7. Log + gerbang collapse ------------------------------------------
    status = "ok"
    gate = cfg.get("collapse_gate")
    prev_path = os.path.join(runs, f"ronde-{r - 1}.json")
    if gate and r > 1 and os.path.exists(prev_path):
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
        "sampling": {
            "n_tasks": len(tasks), "n_solutions": n_sols,
            "pass_rate": round(pass_rate, 4), "tasks_solved": tasks_solved,
            "unique_verified": len(verified), "per_task": per_task,
        },
        "accum_size": len(accum),
        "train": train_stats,
        "eval": metrics,
        "status": status,
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(runs, f"ronde-{r}.json"), "w") as f:
        json.dump(d, f, indent=2, ensure_ascii=False)
    append_log_md(runs, d)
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
    ap.add_argument("--start-round", type=int, default=1,
                    help="lanjut dari ronde ini (resume setelah terputus)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.smoke:
        cfg["_smoke"] = True
        cfg["tasks_per_round"] = 30          # 2 per keluarga
        cfg["samples_per_task"] = 2
        cfg["max_new_tokens"] = 256
        cfg["eval_pool_per_family"] = 2      # 30 tugas eval
        cfg["eval_pass_k"] = 2
        cfg["gen_batch_size"] = 4
        cfg["train"]["max_steps"] = 4
        cfg["train"]["per_device_train_batch_size"] = 2
        cfg["train"]["logging_steps"] = 1
        print("=== MODE SMOKE: pipeline diverifikasi dengan angka kecil ===")

    rounds = args.rounds or cfg["rounds"]
    for r in range(args.start_round, args.start_round + rounds):
        d = run_round(r, cfg)
        if d["status"] == "COLLAPSE_WARNING":
            print("\n⚠️ Collapse terdeteksi — loop dihentikan sebelum merusak model.")
            print("Lihat runs/ untuk detail. Ini WORKING AS DESIGNED (gerbang anti-collapse).")
            break

    print(f"\nSelesai. Log: {os.path.join(ROOT, cfg.get('runs_dir', 'runs'))}/log.md")


if __name__ == "__main__":
    main()
