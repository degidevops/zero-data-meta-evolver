"""Evaluasi Fase 0.5: apakah "naluri" laten bisa memprediksi kesulitan dan
meranking sampel BEFORE/TANPA mempercayai verifier?

Tiga metrik utama (semua pada kolam eval beku; model = base [+ adapter]):
1. sample_auc — skor alignment memisahkan solusi lulus vs gagal (SEMUA
   kandidat ter-skor, label = hasil verifikasi).
2. rerank hit@1/@2 pada tugas MIXED (>=1 lulus, >=1 gagal) — pembanding:
   (a) baseline acak (hipergeometrik), (b) baseline zero-shot cos(z_spec,
   z_kand) tanpa predictor. Ini metrik yang paling relevan untuk Fase 1
   (router: verifikasi hanya kandidat teratas).
3. task_auc — skor maksimum per tugas memprediksi task solvable
   (informer router compute: tugas tersulit = skor alignment rendah).

Auxiliary: probe keluarga (z_spec -> pass rate keluarga, Leave-One-Family-Out,
Spearman). Hanya 20 keluarga dan prompt identik dalam keluarga — DIRECTIONAL
ONLY, bukan bukti.

Catatan desain: kandidat tanpa kode yang terekstrak dapat skor -1.0 (paling
bawah) — gagal total memang harus paling akhir diranking.
"""
from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn.functional as F

from src import model_io, verifier
from src.jepa_head import embed_texts
from src.jepa_metrics import auc_rank, spearman, summarize_rerank

NO_CODE_SCORE = -1.0


def _embed_map(model, tok, texts, batch_size):
    """texts -> dict text->tensor (embedding unik; urutan dipertahankan)."""
    uniq = list(dict.fromkeys(texts))
    zs = embed_texts(model, tok, uniq, batch_size=batch_size)
    return dict(zip(uniq, zs))


def run_eval(model, tok, predictor, pool, ecfg, vcfg, log=print):
    """Generate + verifikasi + skoring pada pool -> dict metrik.

    ecfg: kunci n_samples, temperature, top_p, gen_batch_size,
    max_new_tokens, embed_batch_size. vcfg: timeout_sec, mem_limit_mb.
    """
    k = max(1, ecfg.get("n_samples", 8))  # >=1 sampel/tugas: task_max tak pernah kosong
    prompts = [t.prompt for t in pool]
    log(f"generasi {len(pool)} tugas x {k} sampel "
        f"(suhu {ecfg.get('temperature', 0.9)})...")
    outs = model_io.generate_many(
        model, tok, prompts, n_samples=k,
        max_new_tokens=ecfg.get("max_new_tokens", 384),
        temperature=ecfg.get("temperature", 0.9),
        top_p=ecfg.get("top_p", 0.95),
        batch_size=ecfg.get("gen_batch_size", 8))
    model_io.free_memory()

    # --- verifikasi (subprocess terisolasi; sama dengan pipeline Fase 0) ----
    timeout = vcfg.get("timeout_sec", 10)
    mem = vcfg.get("mem_limit_mb", 1024)
    task_cands = []  # per tugas: list[(code|None, passed)]
    for task, samples in zip(pool, outs):
        cands = []
        for s in samples:
            code = verifier.extract_code(s)
            v = verifier.verify_solution(s, task, timeout, mem)
            cands.append((code, v["passed"]))
        task_cands.append(cands)
    n_cand = sum(len(c) for c in task_cands)
    n_pass = sum(1 for c in task_cands for _, p in c if p)
    log(f"verifikasi: {n_pass}/{n_cand} lulus ({n_pass / max(1, n_cand):.1%})")

    # --- embedding: spec unik + semua kode kandidat --------------------------
    ebs = ecfg.get("embed_batch_size", 16)
    spec_z = _embed_map(model, tok, prompts, ebs)
    code_keys = [(ti, ci) for ti, cands in enumerate(task_cands)
                 for ci, (code, _) in enumerate(cands) if code]
    code_z = {}
    if code_keys:
        # P3: normalisasi sebelum embed — identik dengan jalur latih (run_round
        # menyimpan "solution": norm_code(code) dan train_jepa meng-embed versi
        # ternormalisasi). Kode mentah = distribusi input beda saat eval.
        codes = [verifier.norm_code(task_cands[ti][ci][0]) for ti, ci in code_keys]
        zs_all = embed_texts(model, tok, codes, batch_size=ebs)
        for key, z in zip(code_keys, zs_all):
            code_z[key] = z
    model_io.free_memory()

    # --- skoring -------------------------------------------------------------
    if predictor is not None:
        predictor = predictor.to("cpu")  # embedding di CPU; skoring murah di CPU
        predictor.eval()
        with torch.no_grad():
            all_sz = torch.stack([spec_z[p] for p in prompts])
            ph = predictor(all_sz)  # (n_tasks, H) prediksi laten solusi
    else:
        ph = None

    rows = []  # (task_idx, score_trained, score_raw, passed)
    for ti, task in enumerate(pool):
        zs = spec_z[task.prompt]
        for ci, (code, passed) in enumerate(task_cands[ti]):
            zc = code_z.get((ti, ci))
            if zc is None:
                st = sr = NO_CODE_SCORE
            else:
                sr = float(F.cosine_similarity(zs.unsqueeze(0), zc.unsqueeze(0)))
                st = (float(F.cosine_similarity(ph[ti].unsqueeze(0), zc.unsqueeze(0)))
                      if ph is not None else sr)
            rows.append((ti, st, sr, bool(passed)))

    # --- metrik ----------------------------------------------------------------
    sample_auc_tr = auc_rank([r[1] for r in rows], [r[3] for r in rows])
    sample_auc_raw = auc_rank([r[2] for r in rows], [r[3] for r in rows])

    by_task_tr, by_task_raw = defaultdict(list), defaultdict(list)
    for ti, st, sr, passed in rows:
        by_task_tr[ti].append((st, passed))
        by_task_raw[ti].append((sr, passed))
    rr_tr = summarize_rerank([by_task_tr[i] for i in range(len(pool))])
    rr_raw = summarize_rerank([by_task_raw[i] for i in range(len(pool))])

    # task-level: skor max per tugas vs solvable
    task_max_tr, task_solvable = [], []
    for i in range(len(pool)):
        items = by_task_tr[i]
        task_max_tr.append(max(s for s, _ in items))
        task_solvable.append(1 if any(p for _, p in items) else 0)
    task_auc_tr = auc_rank(task_max_tr, task_solvable)
    task_max_raw = [max(s for s, _ in by_task_raw[i]) for i in range(len(pool))]
    task_auc_raw = auc_rank(task_max_raw, task_solvable)

    # --- probe keluarga (directional only) ------------------------------------
    fam_stats = _family_stats(pool, task_cands, spec_z)
    probe = None
    if ecfg.get("probe", True) and len(fam_stats) >= 3:
        probe = _lofo_family_probe(fam_stats)

    return {
        "n_tasks": len(pool),
        "n_samples_per_task": k,
        "n_candidates": n_cand,
        "n_passed": n_pass,
        "pass_rate": round(n_pass / max(1, n_cand), 4),
        "sample_auc": {"trained": _r4(sample_auc_tr),
                       "raw_cosine": _r4(sample_auc_raw)},
        "rerank": {**rr_tr, "raw_cosine": rr_raw},
        "task_auc": {"trained_max": _r4(task_auc_tr),
                     "raw_cosine_max": _r4(task_auc_raw)},
        "family": fam_stats,
        "family_probe": probe,
    }


def _r4(x):
    return round(float(x), 4) if x is not None else None


def _family_stats(pool, task_cands, spec_z):
    """Per keluarga: n_tasks, pass_rate sampel, mean skor max (dipakai probe
    + laporan). spec_z per keluarga = embedding spec (identik dalam keluarga)."""
    by_fam = defaultdict(lambda: {"n_tasks": 0, "n_samp": 0, "n_pass": 0,
                                  "max_scores": [], "spec_z": None, "family": None})
    for ti, task in enumerate(pool):
        f = by_fam[task.family]
        f["family"] = task.family
        f["n_tasks"] += 1
        if f["spec_z"] is None:
            f["spec_z"] = spec_z[task.prompt]
        for _, passed in task_cands[ti]:
            f["n_samp"] += 1
            f["n_pass"] += 1 if passed else 0
    out = []
    for fam in sorted(by_fam):
        f = by_fam[fam]
        out.append({"family": fam, "n_tasks": f["n_tasks"],
                    "n_samples": f["n_samp"],
                    "pass_rate": round(f["n_pass"] / max(1, f["n_samp"]), 4),
                    "_spec_z": f["spec_z"]})
    return out


def _lofo_family_probe(fam_stats, seed=42, steps=300, lr=0.05):
    """Leave-One-Family-Out linear probe: z_spec keluarga -> pass rate.

    Regresi logistik full-batch (tanpa sklearn), L2 kecil. Return dict
    spearman + prediksi per keluarga. 20 keluarga = directional only.
    """
    fams = [f["family"] for f in fam_stats]
    zs = torch.stack([f["_spec_z"] for f in fam_stats])
    ys = torch.tensor([f["pass_rate"] for f in fam_stats], dtype=torch.float32)
    oof = [0.0] * len(fams)
    for fi in range(len(fams)):
        tr = [i for i in range(len(fams)) if i != fi]
        torch.manual_seed(seed)
        W = torch.zeros(zs.shape[1], 1, requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([W, b], lr=lr)
        Xtr, ytr = zs[tr], ys[tr].unsqueeze(1)  # (n,1) — jangan biarkan broadcast (n,n)
        for _ in range(steps):
            logits = Xtr @ W + b
            loss = F.binary_cross_entropy_with_logits(logits, ytr) \
                + 1e-3 * (W * W).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            oof[fi] = float(torch.sigmoid(zs[fi] @ W + b))
    rho = spearman(oof, [f["pass_rate"] for f in fam_stats])
    per_fam = [{"family": f, "pass_rate": fpr, "oof_pred": round(p, 4)}
               for f, fpr, p in zip(fams, [f["pass_rate"] for f in fam_stats], oof)]
    return {"spearman": _r4(rho), "n_families": len(fams), "per_family": per_fam,
            "note": f"{len(fams)} keluarga, prompt identik dalam keluarga — directional only"}
