"""Probe tugas segar — diagnostik Q3a + metrik ablation T1 (spec §3.3/§4.5/§4.7).

Tujuan (dijalankan SEBELUM komit run fresh penuh — hemat kuota Colab):
  1. Sample tugas dari distribusi 20 keluarga yang sama dengan seed SEGAR
     (default 4242 — beda dari kolam beku 777 dan seed latih tasks_base+r)
     → input test yang belum pernah dilihat model.
  2. Ukur model BASE pada pool itu: pass@1 & pass@k estimator unbiased +
     yield negatif per kandidat (bahan proyeksi harvest).
  3. (--adapter) ukur adapter pada tugas yang SAMA → "learning gain"
     (metrik primer ablation T1, spec §4.5/§4.7: pass@k sebelum vs sesudah).
  4. Proyeksikan hasil vs gate data T2 §3.3 (≥1000 baris @ negatif ≥30%
     ATAU ≥1000 negatif absolut, DAN ≥5 keluarga dua-kelas) untuk dua jalur:
     (a) run fresh N ronde dari base — dengan decay pass rate historis
         runs/ronde-*.json bila ada; (b) harvest bootstrap (§3.3) tanpa RFT.

DIAGNOSTIK READ-ONLY: TIDAK menulis candidates_accum.jsonl / dataset_accum.jsonl,
TIDAK melatih adapter, TIDAK sync. Satu-satunya keluaran: runs/probe-fresh-<ts>.json
(prefiks "probe-fresh-" tidak match glob "ronde-*" → tak terlihat gerbang
dead-family, auto-resume, maupun append_log_md).

Pemakaian (dari root repo):
    python -m src.probe_fresh --config configs/phase0.json
    python -m src.probe_fresh --config configs/phase0.json --adapter latest
    python -m src.probe_fresh --per-family 2 --samples 2 --seed 4243

Bagian torch (muat model + generasi) TIDAK bisa diuji lokal (tanpa GPU) —
jalankan di Colab. Logika murni (estimator pass@k, agregasi, proyeksi gate)
di-unit-test lokal: tests/test_probe_fresh.py.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from math import comb

try:
    from src import taskgen, verifier
except ImportError:  # dijalankan sebagai skrip langsung
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src import taskgen, verifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(ROOT, "configs", "phase0.json")

# Seed probe segar: beda dari kolam beku (seeds.eval) dan seed latih
# (tasks_base + r). Bisa dioverride --seed; untuk ablation T1 pakai satu seed
# probe per run seed dan catat di output (spec §4.7: rata-rata 3 seed).
DEFAULT_PROBE_SEED = 4242

# Gate data T2 §3.3 (PRA-REGISTRASI — jangan dilonggarkan setelah lihat hasil).
GATE_33 = {
    "min_lines": 1000,        # ≥ 1000 baris kandidat ...
    "min_neg_frac": 0.30,     # ... dengan ≥ 30% negatif, ATAU
    "min_abs_neg": 1000,      # ≥ 1000 negatif absolut, DAN
    "min_families_both": 5,   # ≥ 5 keluarga punya kedua kelas.
}


# ---------------------------------------------------------------------------
# Logika murni (tanpa torch) — bisa di-unit-test lokal
# ---------------------------------------------------------------------------

def seed_clashes(seed, cfg, slack_rounds=11):
    """True bila seed probe bentrok dengan seed kolam beku atau seed latih
    (tasks_base + r untuk r = 1..rounds+slack — slack menutup riwayat ronde
    yang sudah ada di luar `rounds` config, mis. run lama ronde 1..11)."""
    seeds = cfg.get("seeds") or {}
    used = {seeds.get("eval"), seeds.get("tasks_base")}
    base = seeds.get("tasks_base")
    if base is not None:
        used.update(base + r for r in range(1, int(cfg.get("rounds", 5)) + slack_rounds + 1))
    return seed in used


def sample_fresh_tasks(per_family, seed, n_tests=8):
    """Pool tugas segar probe: instance_id 'probe-<fam>-<i>' — tak pernah
    bentrok dengan 'train-r<r>-...' (latih) / 'eval-frozen-...' (kolam beku)."""
    return taskgen.make_pool(per_family, seed, "probe", n_tests)


def unbiased_pass_at_k(n, c, k):
    """Estimator pass@k unbiased (Chen et al. 2021): 1 - C(n-c,k)/C(n,k);
    1.0 bila n-c < k (mustahil menarik k sampel semua salah). k=1 → c/n.
    Dipakai untuk metrik primer ablation (spec §4.7) dari n sampel ber suhu —
    tanpa generasi greedy tambahan."""
    if n <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def summarize(per_task):
    """Agregasi hasil verifikasi per tugas → metrik probe.

    per_task: [{instance_id, family, n_passed, n_samples}, ...]
    pass@1 = mean(c_i/n_i) (unbiased); pass@k dengan k = n_samples
    (tugas lulus bila ≥1 sampel lulus); negative_rate = yield per kandidat
    (yang dipakai proyeksi harvest — kandidat gagal = bahan T2).
    """
    n_tasks = len(per_task)
    n_cand = sum(t["n_samples"] for t in per_task)
    n_pass = sum(t["n_passed"] for t in per_task)
    p1 = (sum(unbiased_pass_at_k(t["n_samples"], t["n_passed"], 1)
              for t in per_task) / n_tasks) if n_tasks else 0.0
    pk = (sum(1.0 if t["n_passed"] > 0 else 0.0 for t in per_task) / n_tasks) if n_tasks else 0.0
    by_fam = {}
    for t in per_task:
        f = by_fam.setdefault(t["family"], {"n_tasks": 0, "n_cand": 0,
                                            "n_neg": 0, "tasks_solved": 0})
        f["n_tasks"] += 1
        f["n_cand"] += t["n_samples"]
        f["n_neg"] += t["n_samples"] - t["n_passed"]
        if t["n_passed"] > 0:
            f["tasks_solved"] += 1
    fams_both = sum(1 for f in by_fam.values()
                    if f["n_neg"] > 0 and (f["n_cand"] - f["n_neg"]) > 0)
    return {
        "pass@1": round(p1, 4),
        "pass@k": round(pk, 4),
        "k": (per_task[0]["n_samples"] if per_task else 0),
        "n_tasks": n_tasks,
        "n_candidates": n_cand,
        "n_passed": n_pass,
        "n_negative": n_cand - n_pass,
        "sample_pass_rate": round(n_pass / n_cand, 4) if n_cand else 0.0,
        "negative_rate": round((n_cand - n_pass) / n_cand, 4) if n_cand else 0.0,
        "tasks_solved": sum(1 for t in per_task if t["n_passed"] > 0),
        "families_both_classes": fams_both,
        "per_family": by_fam,
    }


def verify_all(tasks, outs, timeout=10.0, mem=1024):
    """Verifikasi semua pasangan (tugas, solusi) → per_task.
    Murni Python (verifier subprocess) — jalur verifikasi sama persis dengan
    run_round.py, jadi angka probe sebanding dengan angka ronde riil."""
    per_task = []
    for task, samples in zip(tasks, outs):
        n_pass = 0
        for s in samples:
            if verifier.verify_solution(s, task, timeout, mem)["passed"]:
                n_pass += 1
        per_task.append({"instance_id": task.instance_id, "family": task.family,
                         "n_passed": n_pass, "n_samples": len(samples)})
    return per_task


def load_hist_pass_rates(runs_dir, upto):
    """Pass rate riwayat runs/ronde-1..upto.json (run fresh sebelumnya) —
    referensi decay ronde 2+ untuk proyeksi gate. Indeks = nomor ronde
    (ronde hilang/smoke/korup → None, dipertahankan agar indeks tetap lurus)."""
    rates = []
    for r in range(1, upto + 1):
        rate = None
        try:
            with open(os.path.join(runs_dir, f"ronde-{r}.json"), encoding="utf-8") as f:
                d = json.load(f)
            if not d.get("smoke"):
                rate = (d.get("sampling") or {}).get("pass_rate")
        except (OSError, ValueError):
            pass
        rates.append(rate)
    return rates


def project_gate(base, cfg, hist_rates=None, rounds=None,
                 bootstrap_candidates=1000, gate=None):
    """Proyeksi hasil negatif vs gate data T2 §3.3 — dua jalur.

    (a) run fresh `rounds` ronde dari base: ronde 1 pakai laju negatif base
        TERUKUR probe; ronde 2+ pakai pass rate historis (runs/ronde-*.json)
        bila ada, kalau tidak laju ronde sebelumnya dipertahankan.
        `neg_ub` = upper bound optimistis (semua ronde di laju base);
        `neg_hist` = estimasi berbasis bukti (decay historis).
    (b) harvest bootstrap (§3.3): `bootstrap_candidates` kandidat di laju base
        terukur, tanpa RFT (sampling+verifikasi saja).

    Gate (pra-registrasi): (baris ≥ min_lines DAN fraksi negatif ≥ min_neg_frac)
    ATAU negatif absolut ≥ min_abs_neg; DAN keluarga dua-kelas ≥ min_families_both.
    Angka gate TIDAK diubah di sini — hanya dievaluasi terhadap pengukuran.
    """
    gate = dict(gate or GATE_33)
    rounds = int(rounds or cfg.get("rounds", 5))
    cand_round = int(cfg.get("tasks_per_round", 60)) * int(cfg.get("samples_per_task", 4))
    neg_rate = float(base.get("negative_rate", 0.0))
    fams_both = int(base.get("families_both_classes", 0))

    # --- Jalur (a): run fresh ---------------------------------------------
    lines_a = cand_round * rounds
    neg_ub = cand_round * neg_rate * rounds
    rates = [1.0 - neg_rate]  # ronde 1 = laju base terukur probe
    for _ in range(2, rounds + 1):
        h = hist_rates[_ - 1] if hist_rates and _ - 1 < len(hist_rates) else None
        rates.append(float(h) if h is not None else rates[-1])
    rates = rates[:rounds]
    neg_hist = sum(cand_round * (1.0 - p) for p in rates)
    frac_hist = (neg_hist / lines_a) if lines_a else 0.0
    crit_a = ((lines_a >= gate["min_lines"] and frac_hist >= gate["min_neg_frac"])
              or neg_hist >= gate["min_abs_neg"])
    met_a = bool(crit_a and fams_both >= gate["min_families_both"])

    # --- Jalur (b): harvest bootstrap --------------------------------------
    neg_b = bootstrap_candidates * neg_rate
    crit_b = ((bootstrap_candidates >= gate["min_lines"]
               and neg_rate >= gate["min_neg_frac"])
              or neg_b >= gate["min_abs_neg"])
    met_b = bool(crit_b and fams_both >= gate["min_families_both"])
    if neg_rate <= 0:
        need_b = None            # nol negatif — harvest model ini sia-sia
    elif neg_rate >= gate["min_neg_frac"]:
        need_b = gate["min_lines"]   # kriteria baris@fraksi cukup 1000 kandidat
    else:
        need_b = int(gate["min_abs_neg"] / neg_rate) + 1   # kriteria absolut

    verdict = (
        f"(a) run fresh {rounds} ronde: {lines_a} baris; proyeksi negatif "
        f"~{neg_hist:.0f} ({frac_hist:.1%} dari baris; upper bound laju base "
        f"~{neg_ub:.0f}) → {'MEMENUHI' if met_a else 'TIDAK MEMENUHI'} gate §3.3. "
        f"(b) harvest bootstrap {bootstrap_candidates} kandidat @ laju base "
        f"{neg_rate:.1%} → ~{neg_b:.0f} negatif → "
        f"{'MEMENUHI' if met_b else 'TIDAK MEMENUHI'} gate §3.3"
        + (f" (butuh ~{need_b} kandidat untuk kriteria absolut)"
           if need_b and need_b > bootstrap_candidates else ""))
    if not met_a and met_b:
        verdict += (". Rekomendasi: run fresh tetap layak (kontrol Arm A + ablation "
                    "T1), tapi data T2 perlu harvest bootstrap (§3.3) atau ronde "
                    "tambahan — jangan longgarkan gate setelah lihat hasil.")
    if fams_both < gate["min_families_both"]:
        verdict += (f" ⚠️ keluarga dua-kelas hanya {fams_both} (< "
                    f"{gate['min_families_both']}) — gate gugur di semua jalur.")

    return {
        "gate": gate,
        "cand_per_round": cand_round,
        "path_a_fresh_run": {
            "rounds": rounds, "lines": lines_a,
            "neg_ub": round(neg_ub, 1), "neg_hist": round(neg_hist, 1),
            "neg_frac_hist": round(frac_hist, 4),
            "per_round_rates": [round(p, 4) for p in rates],
            "hist_available": bool(hist_rates and any(h is not None for h in hist_rates)),
            "families_both": fams_both, "met": met_a,
        },
        "path_b_bootstrap": {
            "candidates": bootstrap_candidates, "neg_est": round(neg_b, 1),
            "neg_frac": neg_rate, "need_candidates": need_b,
            "families_both": fams_both, "met": met_b,
        },
        "verdict": verdict,
    }


def git_hash():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, cwd=ROOT, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def find_latest_adapter(ckpt_dir):
    """Adapter round-N terbaru yang LENGKAP (adapter_config.json DAN
    adapter_model.safetensors — syarat sama dengan sync.detect_start_round,
    audit A3). None bila tidak ada / folder tidak ada."""
    if not os.path.isdir(ckpt_dir):
        return None
    best = None
    for name in os.listdir(ckpt_dir):
        if not (name.startswith("round-") and os.path.isdir(os.path.join(ckpt_dir, name))):
            continue
        try:
            n = int(name.split("-", 1)[1])
        except (IndexError, ValueError):
            continue
        d = os.path.join(ckpt_dir, name)
        if (os.path.exists(os.path.join(d, "adapter_config.json"))
                and os.path.exists(os.path.join(d, "adapter_model.safetensors"))):
            if best is None or n > best[0]:
                best = (n, d)
    return best[1] if best else None


# ---------------------------------------------------------------------------
# Bagian torch (lazy import — model_io butuh torch; logika di atas tidak)
# ---------------------------------------------------------------------------

def measure_model(model_id, tasks, cfg, adapter=None, log=print):
    """Satu pass pengukuran: muat (base ± adapter) → generasi → verifikasi →
    summarize. torch di-import di dalam fungsi agar modul ini tetap bisa
    diuji lokal tanpa torch."""
    from src import model_io  # lazy: torch
    t0 = time.time()
    model, tok = model_io.load_base(model_id, cfg.get("dtype", "auto"))
    if adapter:
        model, tok = model_io.load_with_adapter(model, tok, adapter)
    tag = model_io.model_tag(model_id, adapter)
    outs = model_io.generate_many(
        model, tok, [t.prompt for t in tasks],
        n_samples=cfg["samples_per_task"], max_new_tokens=cfg["max_new_tokens"],
        temperature=cfg["gen_temperature"], top_p=cfg["gen_top_p"],
        batch_size=cfg["gen_batch_size"])
    vt = cfg.get("verifier") or {}
    per_task = verify_all(tasks, outs,
                          vt.get("timeout_sec", 10), vt.get("mem_limit_mb", 1024))
    secs = round(time.time() - t0, 1)
    del model
    model_io.free_memory()
    return summarize(per_task), tag, secs


def main():
    ap = argparse.ArgumentParser(
        description="Probe tugas segar: pass@k + proyeksi yield negatif vs gate §3.3 "
                    "(read-only — tidak menyentuh data latih/kandidat)")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--adapter", default=None,
                    help="'latest' = adapter round-N terbaru di checkpoints/; "
                         "path eksplisit (mis. checkpoints/round-11); "
                         "'none'/kosong = base saja (default)")
    ap.add_argument("--per-family", type=int, default=None,
                    help="tugas per keluarga (default: tasks_per_round // 20)")
    ap.add_argument("--samples", type=int, default=None,
                    help="sampel per tugas (default dari config)")
    ap.add_argument("--seed", type=int, default=DEFAULT_PROBE_SEED,
                    help=f"seed tugas segar (default {DEFAULT_PROBE_SEED})")
    ap.add_argument("--rounds", type=int, default=None,
                    help="jumlah ronde untuk proyeksi jalur (a) (default config)")
    ap.add_argument("--bootstrap-candidates", type=int, default=1000,
                    help="jumlah kandidat untuk proyeksi harvest bootstrap jalur (b)")
    ap.add_argument("--out", default=None,
                    help="path output JSON (default runs/probe-fresh-<ts>.json)")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    n_fam = len(taskgen.FAMILIES)
    per_family = args.per_family or max(1, int(cfg.get("tasks_per_round", 60)) // n_fam)
    probe_cfg = dict(cfg)
    if args.samples:
        probe_cfg["samples_per_task"] = args.samples

    if seed_clashes(args.seed, cfg):
        print(f"⚠️ Seed probe {args.seed} BENTROK dengan seed latih/beku — hasil "
              "tidak lagi 'segar'. Pilih --seed lain (mis. 4242).")

    tasks = sample_fresh_tasks(per_family, args.seed)
    n_fams = len({t.family for t in tasks})
    n_cand_plan = len(tasks) * int(probe_cfg["samples_per_task"])
    print(f"=== PROBE FRESH: {len(tasks)} tugas ({n_fams} keluarga x {per_family}) "
          f"x {probe_cfg['samples_per_task']} sampel = {n_cand_plan} kandidat — "
          f"seed {args.seed} ===")

    ckpt = os.path.join(ROOT, cfg.get("output_dir", "checkpoints"))
    runs_dir = os.path.join(ROOT, cfg.get("runs_dir", "runs"))

    # --- Resolusi adapter --------------------------------------------------
    adapter = None
    if args.adapter not in (None, "", "none"):
        if args.adapter == "latest":
            adapter = find_latest_adapter(ckpt)
            if adapter is None:
                print(f"⚠️ Tidak ada adapter round-N lengkap di {ckpt} — ukur base "
                    "saja. (Sesi Colab baru? Jalankan restore checkpoint dulu — "
                    "sel setup notebook / run_round auto-resume.)")
        else:
            adapter = args.adapter
            if not (os.path.isdir(adapter)
                    and os.path.exists(os.path.join(adapter, "adapter_config.json"))):
                raise SystemExit(f"Adapter tidak ditemukan/tak valid: {adapter}")

    measurements = {}
    base, base_tag, base_secs = measure_model(cfg["model"], tasks, probe_cfg, None)
    measurements["base"] = {"model_tag": base_tag, "seconds": base_secs, **base}
    print(f"[base] pass@1={base['pass@1']:.3f} pass@{base['k']}={base['pass@k']:.3f} "
          f"| negatif {base['n_negative']}/{base['n_candidates']} "
          f"({base['negative_rate']:.1%}) | {base['tasks_solved']}/{base['n_tasks']} "
          f"tugas solved | {base_secs}s")
    for fam in sorted(base["per_family"]):
        f = base["per_family"][fam]
        print(f"    {fam:<20} neg {f['n_neg']:>2}/{f['n_cand']:<3} "
              f"solved {f['tasks_solved']}/{f['n_tasks']}")

    gain = None
    if adapter:
        a, a_tag, a_secs = measure_model(cfg["model"], tasks, probe_cfg, adapter)
        measurements["adapter"] = {"adapter": adapter, "model_tag": a_tag,
                                   "seconds": a_secs, **a}
        gain = {k: round(a[k] - base[k], 4) for k in ("pass@1", "pass@k", "negative_rate")}
        print(f"[adapter {os.path.basename(adapter)}] pass@1={a['pass@1']:.3f} "
              f"pass@{a['k']}={a['pass@k']:.3f} | negatif {a['n_negative']}/"
              f"{a['n_candidates']} ({a['negative_rate']:.1%}) | {a_secs}s")
        print(f"[learning gain] pass@1 {gain['pass@1']:+.3f} | pass@k "
              f"{gain['pass@k']:+.3f} | negative_rate {gain['negative_rate']:+.3f}")

    hist = load_hist_pass_rates(runs_dir, args.rounds or int(cfg.get("rounds", 5)))
    projection = project_gate(base, cfg, hist_rates=hist, rounds=args.rounds,
                              bootstrap_candidates=args.bootstrap_candidates)
    print("=== PROYEKSI GATE §3.3 ===")
    print(projection["verdict"])
    if not hist or all(h is None for h in hist):
        print("ℹ️ Pass rate historis tidak ditemukan (runs/ronde-*.json) — decay "
              "ronde 2+ pakai laju ronde sebelumnya (upper bound).")

    ts = time.strftime("%Y%m%d-%H%M%S")
    out = args.out or os.path.join(runs_dir, f"probe-fresh-{ts}.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    payload = {
        "kind": "probe-fresh",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git": git_hash(),
        "config": os.path.relpath(args.config, ROOT).replace(os.sep, "/"),
        "model": cfg["model"],
        "seed": args.seed,
        "per_family": per_family,
        "n_tasks": len(tasks),
        "samples_per_task": int(probe_cfg["samples_per_task"]),
        "families_sig": taskgen.families_signature(),
        "adapter_arg": args.adapter,
        "measurements": measurements,
        "learning_gain": gain,
        "gate_projection": projection,
        "note": ("Diagnostik read-only — hasil probe TIDAK masuk "
                 "candidates_accum/dataset_accum (spec §3.4 single-generasi; "
                 "tugas segar probe di luar distribusi latih run fresh)."),
    }
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out)
    print(f"\nSelesai. Laporan: {out}")


if __name__ == "__main__":
    main()