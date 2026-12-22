"""Fase 0.5 "naluri": head penyelarasan laten gaya JEPA di atas encoder beku.

Desain (T4-friendly — disepakati 2026-12-19, lihat runs/fase0-hasil.md):
- Encoder = Qwen3 base BEKU (tanpa gradien). Representasi = mean pooling
  final hidden state atas token non-pad, lalu L2-normalisasi. Tidak ada
  target encoder EMA — encoder statis sejak awal (temuan CodeLeWM: target
  nyaris-stabil justru yang stabil; dan hemat ~2x memori di T4 16GB).
- Predictor = MLP kecil (~1M param): z_spec -> z_sol_hat. Satu-satunya
  komponen yang latih ("naluri").
- Loss = cosine (prediksi laten target) + VICReg pada OUTPUT predictor
  (variance + covariance; anti-collapse ke konstanta). gamma VICReg adaptif
  = rata-rata varians per-dim target latih (skala data, bukan konstanta
  paper — lihat train_jepa.py).
- Labels pass/fail TIDAK dipakai saat latih: dataset_accum seluruhnya
  solusi terverifikasi (self-supervised). Diskriminasi diukur hanya saat
  evaluasi (jepa_eval.py) — itu justru tesjujurnya.

Pemakaian saat eval:
    score(task, kandidat) = cos(predictor(z_spec), z_kandidat)
Baseline zero-shot tanpa latih: cos(z_spec, z_kandidat).

Catatan kejujuran: ini "JEPA-flavored" — predictor laten + VICReg, tapi
encoder beku dan tanpa world model transisi. Itu memang ruang lingkup
Fase 0.5; integrasi penuh (EMA target, world model) adalah keputusan
Fase 1+ setelah gerbang Fase 0.5 lulus.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def mean_pool(hidden_states, attention_mask):
    """Mean pooling final hidden state atas token non-pad.
    hidden_states: (B, T, H); attention_mask: (B, T) {0,1}. Return (B, H)."""
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1.0)
    return summed / counts


def span_pool(hidden_states, mask):
    """Mean pooling atas token tempat `mask` True -> (B, H), L2-normal.

    mask: (B, T) bool/0-1. Generalisasi mean_pool utk SEMANGBARG span — mis.
    span prompt vs span solusi pada sekuens [prompt|solusi] (JEPA-T1: z_A dari
    span prompt bergrad, z_B dari span solusi detach). L2-normal agar konsisten
    dgn embed_texts (semua laten unit-norm).
    """
    m = mask.to(hidden_states.dtype).unsqueeze(-1)      # (B, T, 1)
    summed = (hidden_states * m).sum(dim=1)             # (B, H)
    counts = m.sum(dim=1).clamp(min=1.0)                # (B, 1)
    return F.normalize(summed / counts, dim=-1)


def rep_scale(z):
    """Skala representasi batch = RMS std per-dim = var(dim=0).mean().sqrt().

    -> ~0 bila batch kolaps (semua vektor identik). z: (B, H). Return skalar
    float. Dipakai utk (a) gamma VICReg adaptif dan (b) sinyal kolaps monitor
    JEPA-T1 (spec §4.3) — selaras gamma Fase 0.5 (train_jepa: zt.var(0).mean().sqrt()).
    z.shape[0] < 2 (std tak terdefinisi) -> 0.0 (aman, hindari NaN).
    """
    if z.shape[0] < 2:
        return 0.0
    return float(z.var(dim=0).mean().sqrt().item())


@torch.no_grad()
def embed_texts(model, tok, texts, batch_size=8, max_len=1024, device=None):
    """Encoder beku -> embedding mean-pool L2-normal (B, H), float32 di CPU.

    Teks dipotong pada max_len token (prompt tugas & solusi pendek; aman).
    output_hidden_states=True dipakai karena paling portabel lintas versi
    transformers; memori transien semua layer dilepas setelah batch selesai.
    """
    dev = device or next(model.parameters()).device
    if not texts:
        return torch.empty(0)  # pemanggil: dict(zip(...)) -> {} ; tanpa crash torch.cat
    out = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        ids = [tok(t, add_special_tokens=False)["input_ids"][:max_len] for t in chunk]
        max_t = max(len(x) for x in ids)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        input_ids = torch.tensor([x + [pad] * (max_t - len(x)) for x in ids],
                                 dtype=torch.long, device=dev)
        attn = torch.tensor([[1] * len(x) + [0] * (max_t - len(x)) for x in ids],
                            dtype=torch.long, device=dev)
        hs = model(input_ids=input_ids, attention_mask=attn,
                   output_hidden_states=True).hidden_states[-1]
        z = mean_pool(hs, attn)
        out.append(F.normalize(z, dim=-1).float().cpu())
    return torch.cat(out, dim=0)


class Predictor(nn.Module):
    """MLP kecil: encoder_dim -> hidden_dim -> encoder_dim.

    n_layers=2 (default) -> Linear(in,h) + LN + GELU + Dropout + Linear(h,in)
    + LN; ~1.05M param untuk H=1024, h=512. Output se-dimensi encoder agar
    bisa langsung dicosine-kan dengan laten target.
    """

    def __init__(self, in_dim, hidden_dim=512, n_layers=2, dropout=0.1):
        super().__init__()
        n_layers = max(1, int(n_layers))
        layers = []
        d = in_dim
        for _ in range(n_layers - 1):
            layers += [nn.Linear(d, hidden_dim), nn.LayerNorm(hidden_dim),
                       nn.GELU(), nn.Dropout(dropout)]
            d = hidden_dim
        layers += [nn.Linear(d, in_dim), nn.LayerNorm(in_dim)]
        self.net = nn.Sequential(*layers)
        self.arch = {"in_dim": int(in_dim), "hidden_dim": int(hidden_dim),
                     "n_layers": n_layers, "dropout": float(dropout)}

    def forward(self, z):
        return self.net(z)


def vicreg_loss(z, gamma, zeta=1.0):
    """Suku variance + covariance VICReg (Bardes et al. 2022) pada batch
    output predictor (B, D). Invariance-nya digantikan cosine_loss utama.

    gamma: target std SKALAR (adaptif = RMS std per-dim target latih — lihat
    train_jepa.py); relu(gamma - std) dihitung per-dim lalu di-mean — menekan
    prediksi yang mendatar (collapse). zeta: bobot dekorasi-korelasi off-diagonal.
    """
    if z.shape[0] < 2:
        return z.new_zeros(())
    zc = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0) + 1e-4)
    v = F.relu(gamma - std).mean()
    n = zc.shape[0]
    cov = (zc.T @ zc) / (n - 1)
    dim = cov.shape[0]
    off = cov.flatten()[:-1].view(dim - 1, dim + 1)[:, 1:].flatten()
    c = off.pow(2).sum() / dim
    return v + zeta * c


def cosine_loss(pred, target):
    """Rata-rata (1 - cosine similarity). Invarian terhadap skala pred."""
    return (1.0 - F.cosine_similarity(pred, target, dim=-1)).mean()
