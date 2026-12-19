"""Analisis learnability per keluarga dari log ronde Fase 0 (murni Python, tanpa torch).

Dua sumbu data per ronde (runs/ronde-N.json):
  - sampling.per_task : tugas BARU tiap ronde (instance_id train-rN-...) →
                        distribusi kesulitan sampling per ronde. INI sumber sinyal
                        belajar yang sesungguhnya (kolam eval cepat jenuh).
  - eval.per_family   : kolam eval BEKU (pool_seed 777, tugas sama antar ronde,
                        pass@1 = greedy) → trajectory kemampuan, cepat saturasi.

Klasifikasi keluarga (bahan reward learnability Fase 1):
  - SUSPECT-VERIFIER : sampling 0-pass semua ronde → audit verifier/taskgen DULU
                       (pola persis bug caesar_cipher Fase 0)
  - top1-unstable    : eval pass@1 osilasi antar ronde padahal pass@4 tinggi →
                       kemampuan utuh, mode greedy bergeser; pass@1 task-tunggal
                       pada pool beku = sinyal reward yang BERISIK
  - learned-in-run   : ada improvement nyata (eval naik ke sempurna, ATAU tren
                       sampling naik dari rendah ke tinggi)
  - mastered-static  : eval sempurna sejak ronde 1 DAN sampling stabil tinggi →
                       tidak pernah menghasilkan sinyal belajar baru
  - partial-zone     : masih ada tugas 0 < n_passed < n_samples di ronde terakhir
  - plateau-high / stagnant : fallback

Pemakaian:
  python -m src.analyze_learnability                     # cetak ke stdout
  python -m src.analyze_learnability --out runs/learnability-fase0.md
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_rounds(runs_dir: str) -> list[dict]:
    """Hanya file runs/ronde-N.json non-rekursif (archive/ diabaikan — konvensi run_round)."""
    pat = os.path.join(runs_dir, "ronde-*.json")
    out = []
    for p in sorted(glob.glob(pat)):
        m = re.search(r"ronde-(\d+)\.json$", os.path.basename(p))
        if not m:
            continue
        with open(p) as f:
            d = json.load(f)
        out.append(d)
    out.sort(key=lambda d: d.get("round", 0))
    return out


def family_stats(rounds: list[dict]) -> dict[str, dict]:
    fams: dict[str, dict] = {}
    for rd in rounds:
        r = rd.get("round")
        per_task = (rd.get("sampling") or {}).get("per_task") or []
        for t in per_task:
            fam = t["family"]
            f = fams.setdefault(fam, {"train": [], "eval": [], "buckets": {}})
            f["train"].append((r, t["n_passed"], t["n_samples"]))
            b = f["buckets"].setdefault(r, {"zero": 0, "partial": 0, "all": 0})
            np_, ns = t["n_passed"], t["n_samples"]
            b["zero" if np_ == 0 else "all" if np_ >= ns else "partial"] += 1
        for fam, e in (rd.get("eval", {}).get("per_family") or {}).items():
            f = fams.setdefault(fam, {"train": [], "eval": [], "buckets": {}})
            f["eval"].append((r, e["pass1"], e["n"], e["passk"]))
    for f in fams.values():
        f["train"].sort(key=lambda x: x[0])
        f["eval"].sort(key=lambda x: x[0])
    return fams


def classify(f: dict) -> tuple[str, str]:
    ev = f["eval"]
    tr = f["train"]
    if not ev:
        return "no-eval", "tidak ada data eval"

    p1s = [p / n for _, p, n, _ in ev if n]
    pks = [pk / n for _, _, n, pk in ev if n]
    rates = [np_ / ns for _, np_, ns in tr if ns]
    last_eval, last_pk = p1s[-1], pks[-1]

    # 1) suspect verifier: 0-pass semua ronde sampling
    if tr and all(np_ == 0 for _, np_, _ in tr):
        return ("SUSPECT-VERIFIER",
                f"sampling 0-pass di semua {len(tr)} ronde — periksa verifier/taskgen DULU")

    # 2) top-1 tidak stabil: osilasi BERULANG (>=2 penurunan >=0.3 lalu pulih)
    #    ATAU berakhir di bawah puncak — dengan pass@4 akhir tinggi (kemampuan
    #    utuh → mode greedy yang bergeser, bukan kemampuan yang hilang)
    drops = [a - b for a, b in zip(p1s, p1s[1:]) if a - b >= 0.3]
    ends_low = last_eval < max(p1s) - 1e-9
    if ((len(drops) >= 2 or (ends_low and last_pk >= 0.8))
            and (max(p1s) - min(p1s)) >= 0.3 and pks[-1] >= 0.8):
        traj = "→".join(f"{v:.1f}" for v in p1s)
        return ("top1-unstable",
                f"eval pass@1 {traj} — {len(drops)}x turun ≥0.3 lalu pulih; "
                f"pass@4 akhir {last_pk:.1f} — kemampuan utuh, greedy drift antar ronde")

    # 3) learned-in-run
    eval_learned = p1s[0] < 1.0 - 1e-9 and last_eval >= 1.0 - 1e-9
    samp_learned = len(rates) >= 2 and rates[0] < 0.9 and rates[-1] >= 0.9
    if eval_learned or samp_learned:
        parts = []
        if eval_learned:
            parts.append(f"eval {p1s[0]:.2f}→{last_eval:.2f}")
        if samp_learned:
            parts.append(f"sampling {rates[0]:.2f}→{rates[-1]:.2f}")
        return "learned-in-run", "; ".join(parts)

    # 4) mastered-static: eval + pass@4 sempurna di ronde terakhir
    #    (pks/rates sudah RATIO 0..1 — jangan bandingkan dengan count absolut)
    if last_eval >= 1.0 - 1e-9 and pks[-1] >= 1.0 - 1e-9:
        sr = f"{rates[0]:.2f}→{rates[-1]:.2f}" if len(rates) >= 2 else "—"
        return ("mastered-static",
                f"eval sempurna sejak ronde {ev[0][0]}; tren sampling {sr} (tanpa sinyal baru)")

    # 5) fallback
    buckets = f["buckets"].get(ev[-1][0], {})
    if buckets.get("partial", 0) > 0:
        return ("partial-zone",
                f"ronde {ev[-1][0]}: {buckets['partial']} tugas zona parsial "
                f"({buckets['zero']} zero / {buckets['all']} all-pass)")
    if last_eval >= 0.8:
        return "plateau-high", f"eval {p1s[0]:.2f}→{last_eval:.2f} datar"
    return "stagnant", f"eval {p1s[0]:.2f}→{last_eval:.2f}"


def render(rounds: list[dict], fams: dict[str, dict]) -> str:
    L: list[str] = []
    n_rounds = len(rounds)

    # pre-pass: klasifikasi semua keluarga + agregat sampling per ronde (tabel & narasi)
    labels: dict[str, tuple[str, str]] = {fam: classify(fams[fam]) for fam in sorted(fams)}
    counts: dict[str, int] = {}
    for label, _ in labels.values():
        counts[label] = counts.get(label, 0) + 1

    def agg(rd: dict) -> dict[str, int]:
        a = {"zero": 0, "partial": 0, "all": 0}
        for t in (rd.get("sampling") or {}).get("per_task") or []:
            np_, ns = t["n_passed"], t["n_samples"]
            a["zero" if np_ == 0 else "all" if np_ >= ns else "partial"] += 1
        return a

    aggs = [agg(rd) for rd in rounds]
    rnums = [rd.get("round") for rd in rounds]

    def eval_ratio(f: dict, i: int) -> float:
        _, p, n, _ = f["eval"][i]
        return p / n if n else 0.0

    def first_perf_round(f: dict):
        return next((r for r, p, n, _ in f["eval"] if n and p / n >= 1.0 - 1e-9), None)

    L.append("# Learnability analysis — Fase 0 (run fresh)")
    L.append("")
    dates = sorted({str(rd.get("timestamp", ""))[:10] for rd in rounds} - {""})
    date_str = dates[0] if len(dates) == 1 else (f"{dates[0]}..{dates[-1]}" if dates else "?")
    L.append(f"Sumber: `runs/ronde-1..{n_rounds}.json` (run fresh {date_str}; "
             f"archive/ pra-fresh diabaikan). Digenerate `src/analyze_learnability.py` "
             f"(murni Python; jalankan ulang setelah ronde baru).")
    L.append("")
    L.append("Catatan semantik: **eval pass@1 = greedy** pada kolam beku (tugas sama "
             "antar ronde); **sampling = tugas baru per ronde** (4 sampel/tugas). "
             "Kolam beku saturasi cepat — sinyal belajar yang hidup ada di kolom sampling.")
    L.append("")

    # --- ringkasan agregat per ronde ---
    L.append("## Distribusi tugas sampling per ronde")
    L.append("")
    L.append("| Ronde | tugas | 0-pass | parsial (0<n<N) | all-pass | pass rate sampel |")
    L.append("|---|---|---|---|---|---|")
    for i, rd in enumerate(rounds):
        s = rd.get("sampling") or {}
        a = aggs[i]
        L.append(f"| {rd.get('round')} | {s.get('n_tasks','?')} | {a['zero']} | "
                 f"{a['partial']} | {a['all']} | {s.get('pass_rate','?')} |")
    L.append("")
    first_a, last_a = aggs[0], aggs[-1]
    peak_i = max(range(n_rounds), key=lambda i: aggs[i]["all"])
    tail = ", ".join(f"ronde {rnums[i]}={aggs[i]['partial']}"
                     for i in range(max(0, n_rounds - 3), n_rounds))
    L.append(f"Tren: tugas 0-pass {first_a['zero']}→{last_a['zero']}, all-pass "
             f"{first_a['all']}→{last_a['all']} (puncak {aggs[peak_i]['all']} di ronde "
             f"{rnums[peak_i]}) — sampling bergeser ke kesulitan atas seiring model "
             f"membaik. Zona parsial (yang paling informatif) memuncak di ronde awal lalu "
             f"menipis (3 ronde terakhir: {tail}).")
    L.append("")

    # --- tabel keluarga ---
    L.append("## Per keluarga (urut alfabet)")
    L.append("")
    L.append("| Keluarga | eval pass@1 (greedy, kolam beku) | tren sampling | klasifikasi | alasan |")
    L.append("|---|---|---|---|---|")
    for fam in sorted(fams):
        f = fams[fam]
        label, why = labels[fam]
        p1s = "→".join(f"{p}/{n}" for _, p, n, _ in f["eval"])
        rates = [np_ / ns for _, np_, ns in f["train"] if ns]
        tr_str = (f"{rates[0]:.2f}→{rates[-1]:.2f}" if len(rates) >= 2
                  else (f"{rates[0]:.2f}" if rates else "—"))
        L.append(f"| `{fam}` | {p1s} | {tr_str} | **{label}** | {why} |")
    L.append("")

    # --- rekap ---
    L.append("## Rekap klasifikasi")
    L.append("")
    for lab, c in sorted(counts.items(), key=lambda kv: -kv[1]):
        L.append(f"- **{lab}**: {c} keluarga")
    L.append("")

    # --- temuan ---
    L.append("## Temuan kunci (bahan desain Fase 1)")
    L.append("")
    # 1) saturasi kolam beku — dihitung: ronde pertama di mana SEMUA keluarga sempurna
    #    dan tetap sempurna sejak situ (menggantikan angka hardcode yang cepat basi)
    perfect_r1 = [fam for fam in sorted(fams)
                  if fams[fam]["eval"] and eval_ratio(fams[fam], 0) >= 1.0 - 1e-9]
    by_round: dict = {}
    for fam, f in fams.items():
        for r, p, n, _ in f["eval"]:
            by_round.setdefault(r, []).append(bool(n) and p / n >= 1.0 - 1e-9)
    sorted_r = sorted(by_round)
    stay_from = next((r for i, r in enumerate(sorted_r)
                      if all(all(by_round[rr]) for rr in sorted_r[i:])), None)
    late = [f"{fam} (ronde {first_perf_round(fams[fam])})"
            for fam in sorted(fams)
            if fams[fam]["eval"] and eval_ratio(fams[fam], 0) < 1.0 - 1e-9]
    sat = (f"{len(fams)}/{len(fams)} keluarga sempurna sejak ronde {stay_from} "
           f"(bertahan sampai ronde {rnums[-1]})" if stay_from is not None
           else "kolam beku BELUM sepenuhnya sempurna")
    late_txt = f"; menyusul kemudian: {', '.join(late)}" if late else ""
    L.append(f"1. **Kolam eval beku sudah jenuh — jangan jadi sumber reward Fase 1.** "
             f"{sat} — {len(perfect_r1)} di antaranya sudah sempurna sejak ronde 1"
             f"{late_txt}. Reward learnability harus dihitung dari **tugas baru per "
             f"ronde** (seperti data sampling `train-rN-*`), bukan dari pool beku — "
             f"kalau tidak, sinyalnya mati di ronde pertama.")
    # 2) kasus top-1 tidak stabil — narasi dari hasil classify + rentang pass@4
    som = fams.get("sum_of_multiples")
    if som and som["eval"]:
        pks = [pk for _, _, _, pk in som["eval"]]
        L.append("2. **`sum_of_multiples` = kasus top-1 tidak stabil.** "
                 f"{labels['sum_of_multiples'][1]} (pass@4 sepanjang run: "
                 f"{min(pks)}–{max(pks)}/10). Implikasi: pass@1 task-tunggal pada "
                 "instance tetap adalah sinyal reward yang berisik; gunakan pass@k "
                 "atau tugas segar. Ini juga menjelaskan keputusan Fase 0 untuk tidak "
                 "'mengejar' keluarga ini.")
    # 3) success story + pelajaran
    par = fams.get("pascal_row")
    if par and par["eval"]:
        traj = "→".join(f"{p}/{n}" for _, p, n, _ in par["eval"])
        L.append(f"3. **`pascal_row` = success story + pelajaran.** Eval {traj}: "
                 "RFT benar-benar MENGGAJARKANNYA, tapi dengan penurunan sementara "
                 "lebih dulu (distribution shift sebelum capability naik). Reward "
                 "Fase 1 harus mentoleransi regresi sementara — jangan menghukum "
                 "keluarga yang turun sebelum naik.")
    # 4) learned-in-run + sub-pola (dihitung dari data, bukan daftar hardcode)
    learned = [fam for fam in sorted(fams) if labels[fam][0] == "learned-in-run"]
    if learned:
        pool_easy = [f for f in learned if eval_ratio(fams[f], 0) >= 1.0 - 1e-9]
        late_learn = [f for f in learned if f not in pool_easy]
        parts = []
        if pool_easy:
            parts.append(f"{len(pool_easy)} keluarga — eval beku sempurna sejak ronde 1 "
                         f"TAPI sampling segar mulai rendah lalu naik ke 1.00: instance "
                         f"kolam beku lebih mudah daripada instance segar dari generator "
                         f"yang sama")
        if late_learn:
            starts = "/".join(f"{eval_ratio(fams[f], 0):.2f}" for f in late_learn)
            parts.append(f"{len(late_learn)} keluarga (eval mulai {starts} → 1.00: "
                         f"{', '.join(f'`{f}`' for f in late_learn)}) — eval beku JUGA "
                         f"naik, learning telat yang nyata")
        L.append(f"4. **{len(learned)} keluarga `learned-in-run`** "
                 f"({', '.join(f'`{f}`' for f in learned)}). Sub-pola: "
                 + "; ".join(parts)
                 + ". Lagi-lagi argumen untuk reward berbasis tugas segar.")
    # 5) kanari verifier
    n_sus = counts.get("SUSPECT-VERIFIER", 0)
    if n_sus == 0:
        L.append(f"5. **Tidak ada SUSPECT-VERIFIER di {n_rounds} ronde fresh** — "
                 "kanari bug verifier (pola caesar: 0-pass panjang) bersih. "
                 "Pertahankan cek ini sebagai regression guard tiap batch ronde baru.")
    else:
        sus = [f for f in sorted(fams) if labels[f][0] == "SUSPECT-VERIFIER"]
        L.append(f"5. **⚠️ {n_sus} keluarga SUSPECT-VERIFIER** "
                 f"({', '.join(f'`{f}`' for f in sus)}) — sampling 0-pass konsisten: "
                 "audit verifier/taskgen SEBELUM trust run ini.")
    L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="Analisis learnability log ronde Fase 0")
    ap.add_argument("--runs-dir", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--out", default=None, help="path file markdown (default: stdout)")
    args = ap.parse_args()

    rounds = load_rounds(args.runs_dir)
    if not rounds:
        raise SystemExit(f"tidak ada runs/ronde-*.json di {args.runs_dir}")
    fams = family_stats(rounds)
    report = render(rounds, fams)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(report + "\n")
        print(f"ditulis: {args.out} ({len(rounds)} ronde, {len(fams)} keluarga)")
    else:
        print(report)


if __name__ == "__main__":
    main()
