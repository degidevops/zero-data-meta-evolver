"""Evaluasi model pada kolam held-out beku: pass@1 (greedy) & pass@k (sample).

Pool eval TIDAK PERNAH dipakai untuk training (seed beku di config), jadi
kenaikan metrik = generalisasi nyata, bukan hafalan.
"""
from __future__ import annotations

from src import model_io, verifier


def evaluate_model(model, tok, pool, cfg, log=print):
    prompts = [t.prompt for t in pool]
    mnt = cfg.get("max_new_tokens", 384)
    bs = cfg.get("gen_batch_size", 8)
    k = cfg.get("eval_pass_k", 4)
    vt = cfg.get("verifier", {})
    timeout = vt.get("timeout_sec", 10)
    mem = vt.get("mem_limit_mb", 1024)

    # pass@1: greedy
    greedy = model_io.generate_many(model, tok, prompts, n_samples=1,
                                    temperature=None, max_new_tokens=mnt,
                                    batch_size=bs)
    # pass@k: k sampel bersuhu, lulus jika salah satu benar
    sampled = model_io.generate_many(model, tok, prompts, n_samples=k,
                                     temperature=0.8, top_p=0.95,
                                     max_new_tokens=mnt, batch_size=bs)

    per_family = {}
    p1 = pk = n = 0
    for i, task in enumerate(pool):
        v1 = verifier.verify_solution(greedy[i][0], task, timeout, mem)
        okk = any(verifier.verify_solution(s, task, timeout, mem)["passed"]
                  for s in sampled[i])
        n += 1
        p1 += int(v1["passed"])
        pk += int(okk)
        f = per_family.setdefault(task.family, {"n": 0, "pass1": 0, "passk": 0})
        f["n"] += 1
        f["pass1"] += int(v1["passed"])
        f["passk"] += int(okk)

    metrics = {
        "pass@1": round(p1 / n, 4) if n else 0.0,
        f"pass@{k}": round(pk / n, 4) if n else 0.0,
        "n_tasks": n,
        "per_family": per_family,
    }
    log(f"  eval held-out: pass@1={metrics['pass@1']:.3f} "
        f"pass@{k}={metrics[f'pass@{k}']:.3f} (n={n})")
    return metrics
