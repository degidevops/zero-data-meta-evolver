"""Pelatihan predictor Fase 0.5: embed dataset_accum dengan encoder beku,
split train/holdout, latih predictor dengan cosine + VICReg.

Kenapa split PER-SOLUSI (bukan per-spec): prompt tugas IDENTIK dalam satu
keluarga (taskgen.PROMPT_TEMPLATE tidak memuat data instance) — split
per-spec akan membocorkan spec yang sama ke train dan holdout. Split
stratified per keluarga, indeks solusi diacak.

Cache embedding di checkpoints/jepa_cache/ (kunci: fingerprint isi dataset +
tag model) — run ulang tidak menghitung ulang embedding LLM.
"""
from __future__ import annotations

import hashlib
import json
import os
import random

import torch

from src.jepa_head import Predictor, embed_texts, vicreg_loss, cosine_loss


def load_accum(path):
    """Baca dataset_accum.jsonl -> list[dict]. (Sama dengan run_round.load_accum;
    diduplikasi kecil agar run_jepa tidak menarik seluruh run_round.)"""
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:  # B1: konsisten e7bcfa9
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _fingerprint(accum, model_tag):
    h = hashlib.sha256()
    h.update((model_tag or "").encode())
    for ex in accum:
        h.update(ex.get("prompt", "").encode())
        h.update(b"\x00")
        h.update(ex.get("solution", "").encode())
        h.update(b"\x00")
    return h.hexdigest()[:16]


def embed_accum(model, tok, accum, jc, log=print):
    """Embed semua (spec, solusi) accum; cache ke disk.

    Return list item {"spec_z", "sol_z", "family", "prompt", "solution"} —
    tensor float32 CPU, L2-normal. Spec di-embed per prompt UNIK (dalam satu
    keluarga prompt identik, jadi ~20 embedding saja).
    """
    cache_dir = jc.get("emb_cache_dir", "checkpoints/jepa_cache")
    os.makedirs(cache_dir, exist_ok=True)
    tag = _fingerprint(accum, jc.get("model_tag", ""))
    cache_path = os.path.join(cache_dir, f"accum_{tag}.pt")
    if os.path.exists(cache_path):
        try:
            cached = torch.load(cache_path, map_location="cpu", weights_only=False)
            if cached.get("tag") == tag and len(cached["items"]) == len(accum):
                log(f"  embedding cache hit: {cache_path} ({len(accum)} contoh)")
                return cached["items"]
        except Exception as e:  # cache korup -> hitung ulang
            log(f"  [jepa] cache tidak terbaca ({e}) — hitung ulang")

    log(f"  embedding {len(accum)} contoh (encoder beku, batch "
        f"{jc.get('embed_batch_size', 8)})...")
    bs = jc.get("embed_batch_size", 8)
    max_len = jc.get("max_len", 1024)
    prompts = [ex["prompt"] for ex in accum]
    sols = [ex["solution"] for ex in accum]
    uniq = list(dict.fromkeys(prompts))
    upmap = {p: i for i, p in enumerate(uniq)}
    spec_all = embed_texts(model, tok, uniq, batch_size=bs, max_len=max_len)
    sol_all = embed_texts(model, tok, sols, batch_size=bs, max_len=max_len)

    items = []
    for i, ex in enumerate(accum):
        items.append({"spec_z": spec_all[upmap[ex["prompt"]]],
                      "sol_z": sol_all[i],
                      "family": ex.get("family", "?"),
                      "prompt": ex["prompt"],
                      "solution": ex["solution"]})
    torch.save({"tag": tag, "items": items}, cache_path)
    log(f"  embedding selesai -> cache {cache_path}")
    return items


def split_holdout(items, frac=0.2, seed=42):
    """Split stratified per keluarga; holdout per-solusi (lihat docstring).
    Keluarga dengan <3 contoh tidak dikirimi holdout."""
    rng = random.Random(seed)
    by_fam = {}
    for it in items:
        by_fam.setdefault(it["family"], []).append(it)
    tr, ho = [], []
    for f in sorted(by_fam):
        lst = list(by_fam[f])
        rng.shuffle(lst)
        n_ho = max(1, int(round(len(lst) * frac))) if len(lst) >= 3 else 0
        ho.extend(lst[:n_ho])
        tr.extend(lst[n_ho:])
    rng.shuffle(tr)
    rng.shuffle(ho)
    return tr, ho


def train_predictor(items_tr, jc, seed=42, device=None, log=print):
    """Latih predictor cosine + lambda*VICReg. Return (predictor, info)."""
    if len(items_tr) < 2:
        # B3: 1 item = predictor "terlatih" palsu diam-diam (holdout loss tanpa
        # arti, varians nol); guard lama hanya menangkap split kosong.
        raise SystemExit(f"Split latih terlalu kecil (<2 item, dapat {len(items_tr)}) — "
                         "dataset_accum terlalu kecil/ tidak stratified. "
                         "Periksa isi dataset_accum.jsonl.")
    torch.manual_seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    in_dim = items_tr[0]["spec_z"].shape[0]
    pred = Predictor(in_dim, jc.get("hidden_dim", 512),
                     jc.get("predictor_layers", 2),
                     jc.get("dropout", 0.1)).to(dev)

    zs = torch.stack([it["spec_z"] for it in items_tr]).to(dev)
    zt = torch.stack([it["sol_z"] for it in items_tr]).to(dev)

    # gamma VICReg adaptif = RMS std per-dim target latih (vicreg_loss membandingkan
    # gamma terhadap STD per-dim, bukan variance). (gamma paper 25.0 untuk skala
    # embedding lain; skala data kita ~1/sqrt(H).)
    gamma = jc.get("vicreg_gamma")
    if gamma is None:
        gamma = float(zt.var(dim=0).mean().sqrt())
        log(f"  vicreg gamma adaptif (RMS std per-dim target): {gamma:.6f}")
    zeta = jc.get("vicreg_zeta", 1.0)
    lam = jc.get("lambda_vicreg", 0.1)

    opt = torch.optim.AdamW(pred.parameters(), lr=jc.get("lr", 1e-3),
                            weight_decay=jc.get("weight_decay", 1e-4))
    epochs = jc.get("epochs", 30)
    bs = jc.get("batch_size", 64)
    n = len(zs)
    hist = []
    report_every = max(1, epochs // 6)
    for ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        tot = cnt = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            ph = pred(zs[idx])
            loss = cosine_loss(ph, zt[idx]) + lam * vicreg_loss(ph, gamma, zeta)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.detach().item() * len(idx)
            cnt += len(idx)
        hist.append(round(tot / max(1, cnt), 4))
        if (ep + 1) % report_every == 0 or ep == epochs - 1:
            log(f"  jepa epoch {ep + 1}/{epochs}: loss {hist[-1]}")

    info = {"hist": hist, "gamma": round(gamma, 8), "lambda_vicreg": lam,
            "n_train": n, "device": str(dev),
            "n_params": sum(p.numel() for p in pred.parameters())}
    return pred, info


@torch.no_grad()
def holdout_loss(predictor, items_ho):
    """Cosine loss rata-rata pada holdout (tanpa VICReg — murni penyelarasan)."""
    if not items_ho:
        return None
    predictor.eval()
    dev = next(predictor.parameters()).device
    zs = torch.stack([it["spec_z"] for it in items_ho]).to(dev)
    zt = torch.stack([it["sol_z"] for it in items_ho]).to(dev)
    return round(float(cosine_loss(predictor(zs), zt)), 4)


def save_predictor(predictor, path, meta=None):
    # B2: path tanpa komponen direktori (mis. "predictor.pt") -> dirname ""
    # dulu crash di makedirs; buat direktori hanya bila ada.
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    torch.save({"state_dict": predictor.state_dict(),
                "arch": predictor.arch,
                "meta": meta or {}}, path)


def load_predictor(path, device=None):
    """Return (predictor, meta)."""
    ck = torch.load(path, map_location=device or "cpu", weights_only=False)
    a = ck["arch"]
    pred = Predictor(a["in_dim"], a["hidden_dim"], a["n_layers"], a["dropout"])
    pred.load_state_dict(ck["state_dict"])
    pred.eval()
    return pred, ck.get("meta", {})
