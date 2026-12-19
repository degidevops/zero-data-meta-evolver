"""Metrik murni-Python untuk Fase 0.5 (tanpa dependensi torch — bisa diuji lokal).

Dipakai jepa_eval.py untuk menilai apakah "naluri" (predictor laten) berguna:
- auc_rank: AUC rank-based (Mann-Whitney, ties ditangani midrank)
- summarize_rerank: hit@k pada tugas MIXED vs baseline acak (hipergeometrik)
- spearman: korelasi rank (dipakai probe keluarga — 20 titik, directional only)
"""
from __future__ import annotations

from math import comb


def auc_rank(scores, labels):
    """AUC via Mann-Whitney U dengan midrank untuk ties.

    scores: list[float]; labels: list[{0,1}]. Return None bila hanya ada
    satu kelas (AUC tak terdefinisi).
    """
    labels = [int(x) for x in labels]
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0 or len(scores) != len(labels):
        return None
    pairs = sorted(zip(scores, labels), key=lambda p: p[0])
    n = len(pairs)
    rank_sum_pos = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        midrank = (i + j) / 2.0 + 1.0  # rank mulai 1; rata-rata untuk ties
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum_pos += midrank
        i = j + 1
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def hit_at_k(items, k):
    """items: list[(score, passed_bool)] satu tugas. Urut skor desc, ambil k
    teratas; True bila ada >=1 yang passed. None bila items kosong."""
    if not items:
        return None
    top = sorted(items, key=lambda p: -p[0])[:k]
    return any(bool(p) for _, p in top)


def random_expected_hit(n_items, n_passed, k):
    """Ekspektasi hit@k bila urutan acak: P(>=1 passed di k teratas)
    = 1 - C(n-p, k) / C(n, k) (hipergeometrik). None bila tak valid."""
    n, p = int(n_items), int(n_passed)
    if n == 0 or p == 0:
        return None
    k = min(int(k), n)
    if n - p < k:
        return 1.0  # mustahil menghindari semua yang passed
    return 1.0 - comb(n - p, k) / comb(n, k)


def summarize_rerank(task_items_list, k_values=(1, 2)):
    """task_items_list: list of list[(score, passed)] per tugas. Hanya tugas
    MIXED (>=1 passed dan >=1 failed) yang informatif untuk rerank.

    Return dict: n_mixed_tasks, dan per k: hit@k (rerank skor), random_hit@k
    (baseline acak), lift@k (selisih). Nilai None bila tidak ada tugas mixed.
    """
    mixed = [t for t in task_items_list
             if t and any(p for _, p in t) and not all(p for _, p in t)]
    out = {"n_mixed_tasks": len(mixed)}
    for k in k_values:
        hits, rands = [], []
        for t in mixed:
            h = hit_at_k(t, k)
            if h is not None:
                hits.append(float(h))
            r = random_expected_hit(len(t), sum(1 for _, p in t if p), k)
            if r is not None:
                rands.append(r)
        hk = round(sum(hits) / len(hits), 4) if hits else None
        rk = round(sum(rands) / len(rands), 4) if rands else None
        out[f"hit@{k}"] = hk
        out[f"random_hit@{k}"] = rk
        out[f"lift@{k}"] = (round(hk - rk, 4) if hk is not None and rk is not None else None)
    return out


def _ranks(v):
    """Rank (1-based, midrank untuk ties) dari list nilai."""
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    n = len(order)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and v[order[j + 1]] == v[order[i]]:
            j += 1
        mr = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = mr
        i = j + 1
    return r


def spearman(xs, ys):
    """Korelasi Spearman (Pearson atas rank). None bila <2 titik / semua ties."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    n = len(rx)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx == 0 or vy == 0:
        return None
    return cov / (vx ** 0.5 * vy ** 0.5)
