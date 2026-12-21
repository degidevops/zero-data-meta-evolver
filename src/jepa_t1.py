"""JEPA-T1 — logika keputusan murni-Python untuk loss prediksi laten + guard.

Konteks (spec `docs/spec-jepa-t1-t2.md` §4, APPROVED 2026-12-21):
    L      = L_token + lambda1(step) * L_jepa
    L_jepa = (1 - cos(z_hat_B, z_B.detach())) + lambda_vicreg * Reg(z_hat_B)

di mana:
  - View primer (Q1): A = spec tugas (prompt), B = solusi terverifikasi.
  - Target encoder = stop-grad pada backbone yang sama (Q4): z_B di-detach,
    tanpa salinan model kedua (aman T4 16GB).
  - Reg = VICReg variance+covariance pada OUTPUT predictor z_hat_B (anti-kolaps),
    gamma adaptif = RMS std per-dim target (pakai ulang param Fase 0.5).
  - lambda1(step): 0 selama warmup_frac, lalu ramp linear 0 -> lambda_max.
  - Guard kolaps: monitor std z_A/z_B/z_hat; alert bila < std_alert_frac x nilai
    awal; rollback lambda1 -> 0 utk ronde berjalan bila kolaps N interval beruntun.
  - Guard konflik gradien: log cosine grad(L_token) vs grad(L_jepa); cosine negatif
    persisten = konflik (audit 2605.15394: cosine positif vs CE = arah sehat).

PENGORGANISAN FILE (deviasi sadar dari spec §4.5 "murni torch", demi testabilitas):
    Lingkungan Termux ini TIDAK punya torch, jadi modul ini SENGAJA memuat HANYA
    logika keputusan murni-Python — jadwal lambda, monitor kolaps, monitor konflik
    gradien, komposisi loss skalar, dan parser config — yang SEMUANYA bisa
    di-unit-test lokal tanpa GPU (lihat `tests/test_jepa_t1.py`).

    Matematika tensor (embed dua view, forward predictor, cosine/VICReg atas
    tensor, cosine gradien) MEMAKAI ULANG helper `src/jepa_head.py` yang sudah
    teruji Fase 0.5 — `mean_pool`, `Predictor`, `cosine_loss`, `vicreg_loss` —
    dan dirangkai di:
      - `src/model_io.py  :: embed_views(...)`            -> (z_A bergrad, z_B detach)
      - `src/train_rft.py :: JepaTrainer.compute_loss(...)` -> rakit L_token +
        lambda1*L_jepa, umpankan std/cosine ke monitor di sini, simpan predictor.pt.
    Bagian torch itu diverifikasi via smoke Colab (spec §4.6), bukan di sini.

Dengan pemisahan ini, logika yang paling rawan bug (jadwal, ambang kolaps,
streak konflik, validasi config) terverifikasi lokal; matematika tensor yang
sudah terbukti tetap dipakai ulang tanpa ditulis ulang.
"""
from __future__ import annotations

__all__ = [
    "lambda_schedule",
    "compose_jepa_loss",
    "CollapseMonitor",
    "GradientConflictMonitor",
    "DEFAULT_JEPA_T1",
    "parse_jepa_t1_config",
]


# ---------------------------------------------------------------------------
# Jadwal lambda1(step) — spec §4.3
# ---------------------------------------------------------------------------
def lambda_schedule(step, total_steps, warmup_frac=0.2, lambda_max=0.1):
    """Bobot lambda1 untuk L_jepa pada langkah optimizer `step` (0-indeks).

    Bentuk: 0 selama warmup (step < warmup_frac * total_steps), lalu ramp LINEAR
    0 -> lambda_max, mencapai lambda_max tepat di step == total_steps, dan tetap
    lambda_max untuk step setelahnya (clamp).

    Args:
        step:        langkah optimizer berjalan (0-indeks). Negatif di-clip ke 0.
        total_steps: total langkah optimizer di run ini (penyebut ramp).
        warmup_frac: fraksi [0,1) awal tanpa L_jepa. Harus di [0, 1).
        lambda_max:  bobot puncak L_jepa. Harus >= 0.

    Returns:
        float lambda1 untuk step ini.

    Raises:
        ValueError: bila warmup_frac di luar [0,1) atau lambda_max negatif.

    Catatan edge:
        - total_steps <= 0 (degenerate, tak terjadi di praktik) -> lambda_max
          (dianggap tanpa warmup; pemanggil tak seharusnya memanggil ini).
        - warmup_frac == 0 -> ramp linear penuh sejak step 0.
    """
    if lambda_max < 0:
        raise ValueError(f"lambda_max harus >= 0, dapat {lambda_max!r}")
    if not (0.0 <= float(warmup_frac) < 1.0):
        raise ValueError(f"warmup_frac harus di [0,1), dapat {warmup_frac!r}")
    step = max(0, int(step))
    total_steps = int(total_steps) if total_steps is not None else 0
    if total_steps <= 0:
        return float(lambda_max)
    warmup_end = float(warmup_frac) * total_steps
    if step < warmup_end:
        return 0.0
    span = total_steps - warmup_end
    if span <= 0:
        return float(lambda_max)
    progress = (step - warmup_end) / span
    progress = min(1.0, max(0.0, progress))
    return float(lambda_max * progress)


# ---------------------------------------------------------------------------
# Komposisi loss skalar — spec §4.3 (matematika tensor di jepa_head)
# ---------------------------------------------------------------------------
def compose_jepa_loss(cosine_val, vicreg_val, lambda_vicreg=0.1):
    """Rakit L_jepa dari dua suku skalar: (1 - cos) + lambda_vicreg * Reg.

    `cosine_val` dan `vicreg_val` adalah nilai tensor yang sudah direduksi jadi
    skalar (jepa_head.cosine_loss & jepa_head.vicreg_loss). Fungsi ini murni
    aritmetika skalar supaya komposisinya bisa diuji lokal;jepa_head yang
    menghitung suku tensor-nya.
    """
    return float(cosine_val) + float(lambda_vicreg) * float(vicreg_val)


# ---------------------------------------------------------------------------
# Monitor kolaps representasi — spec §4.3 (guard kolaps shared-z)
# ---------------------------------------------------------------------------
class CollapseMonitor:
    """Deteksi kolaps representasi dari std z_A / z_B / z_hat per log-interval.

    Semantik (spec §4.3):
      - Interval pertama menetapkan BASELINE = (std_a, std_b, std_pred) awal.
      - Tiap interval berikutnya: `alert` bila SALIHYA satu std <
        std_alert_frac x baseline std-nya (dimana baseline > 0).
      - `rollback` True bila alert terjadi `consecutive` interval BERUNTUN
        -> pemanggil (JepaTrainer) harus set lambda1 -> 0 utk ronde berjalan.

    Edge:
      - baseline <= 0 pada suatu dim -> dim itu tak pernah alert (tak bisa
        dibandingkan; hindari false-positive bila std awal 0/degenerate).
      - record() pertama selalu alert=False (baseline belum tercapai "turun").
    """

    def __init__(self, std_alert_frac=0.5, consecutive=2):
        if not (0.0 < float(std_alert_frac) <= 1.0):
            raise ValueError(
                f"std_alert_frac harus di (0,1], dapat {std_alert_frac!r}")
        if int(consecutive) < 1:
            raise ValueError(f"consecutive harus >= 1, dapat {consecutive!r}")
        self.std_alert_frac = float(std_alert_frac)
        self.consecutive = int(consecutive)
        self.baseline = None          # (std_a, std_b, std_pred) interval awal
        self.last = None              # (std_a, std_b, std_pred) interval terakhir
        self.alert = False
        self.rollback = False
        self.consecutive_alert = 0
        self.n_recorded = 0

    def record(self, std_a, std_b, std_pred):
        """Catat satu interval; return dict state terkini (lihat `state`)."""
        stds = (float(std_a), float(std_b), float(std_pred))
        self.n_recorded += 1
        if self.baseline is None:
            self.baseline = stds
            self.last = stds
            self.alert = False
            self.consecutive_alert = 0
            self.rollback = False
            return self.state
        below = False
        for s, b in zip(stds, self.baseline):
            if b > 0.0 and s < self.std_alert_frac * b:
                below = True
                break
        self.alert = below
        self.consecutive_alert = self.consecutive_alert + 1 if below else 0
        self.rollback = self.consecutive_alert >= self.consecutive
        self.last = stds
        return self.state

    @property
    def state(self):
        """Snapshot untuk ditulis ke runs/ronde-N.json (jepa_t1.std_*/alert/rollback)."""
        la, lb, lp = self.last if self.last else (None, None, None)
        ba, bb, bp = self.baseline if self.baseline else (None, None, None)
        return {
            "std_a": la, "std_b": lb, "std_pred": lp,
            "baseline_a": ba, "baseline_b": bb, "baseline_pred": bp,
            "std_alert_frac": self.std_alert_frac,
            "alert": self.alert,
            "rollback": self.rollback,
            "consecutive_alert": self.consecutive_alert,
            "n_recorded": self.n_recorded,
        }

    def reset(self):
        """Reset untuk ronde baru (baseline interval awal ronde ini)."""
        self.__init__(self.std_alert_frac, self.consecutive)


# ---------------------------------------------------------------------------
# Monitor konflik gradien — spec §4.3 (cosine grad L_token vs grad L_jepa)
# ---------------------------------------------------------------------------
class GradientConflictMonitor:
    """Deteksi konflik gradien dari cosine grad(L_token) vs grad(L_jepa).

    Semantik (spec §4.3 + audit 2605.15394): cosine POSITIF = kedua loss searah
    (sehat); cosine NEGATIF persisten (`consecutive` beruntun) = konflik ->
    pertimbangkan fallback STP / rollback. Monitor ini pasif (hanya melog),
    keputusan aksi ada di pemanggil.
    """

    def __init__(self, consecutive=3):
        if int(consecutive) < 1:
            raise ValueError(f"consecutive harus >= 1, dapat {consecutive!r}")
        self.consecutive = int(consecutive)
        self.cosines = []
        self.negative_streak = 0
        self.persistent_conflict = False

    def record(self, cosine):
        """Catat satu cosine gradien; return dict state terkini."""
        c = float(cosine)
        self.cosines.append(c)
        if c < 0.0:
            self.negative_streak += 1
        else:
            self.negative_streak = 0
        self.persistent_conflict = self.negative_streak >= self.consecutive
        return self.state

    @property
    def state(self):
        n = len(self.cosines)
        return {
            "latest_cosine": self.cosines[-1] if n else None,
            "mean_cosine": (sum(self.cosines) / n) if n else None,
            "negative_streak": self.negative_streak,
            "persistent_conflict": self.persistent_conflict,
            "n_recorded": n,
        }

    def reset(self):
        self.__init__(self.consecutive)


# ---------------------------------------------------------------------------
# Config — spec §4.5 (blok "jepa_t1" di configs/phase0.json)
# ---------------------------------------------------------------------------
DEFAULT_JEPA_T1 = {
    "enabled": False,            # default OFF = perilaku lama (backward-compat)
    "lambda_max": 0.1,           # sweep ablation: {0.03, 0.1, 0.3}
    "warmup_frac": 0.2,          # 20% step awal tanpa L_jepa
    "lambda_vicreg": 0.1,        # bobot Reg VICReg (dari vicreg.lambda)
    "zeta": 1.0,                 # bobot dekorasi-korelasi VICReg
    "ema": False,                # Q4: stop-grad primer; EMA = ablation
    "mode": "views",             # "views" (primer) | "stp" (fallback §4.4)
    "std_alert_frac": 0.5,       # alert bila std < 0.5x baseline
    "collapse_consecutive": 2,   # rollback bila alert 2 interval beruntun
    "grad_conflict_consecutive": 3,  # konflik persisten bila cosine<0 3x beruntun
    "std_log_every": 5,          # log std tiap N step (hemat IO)
}


def parse_jepa_t1_config(cfg=None):
    """Normalisasi blok config `jepa_t1` -> dict datar + default + validasi.

    Menangani bentuk nested spec §4.5 (`"vicreg": {"lambda": .., "zeta": ..}`)
    sekaligus flat (`lambda_vicreg`/`zeta`). Key tak dikenal diabaikan (aman
    terhadap config lama). Raise ValueError utk nilai di luar rentang sah.
    """
    raw = dict(cfg or {})
    vic = raw.get("vicreg") or {}
    if not isinstance(vic, dict):
        raise ValueError("jepa_t1.vicreg harus dict")
    out = dict(DEFAULT_JEPA_T1)
    for k in ("enabled", "lambda_max", "warmup_frac", "ema", "mode",
              "std_alert_frac", "collapse_consecutive",
              "grad_conflict_consecutive", "std_log_every"):
        if k in raw:
            out[k] = raw[k]
    # nested vicreg -> lambda_vicreg / zeta (flat override juga diterima)
    out["lambda_vicreg"] = vic.get(
        "lambda", raw.get("lambda_vicreg", DEFAULT_JEPA_T1["lambda_vicreg"]))
    out["zeta"] = vic.get("zeta", raw.get("zeta", DEFAULT_JEPA_T1["zeta"]))
    # koersikan tipe
    out["enabled"] = bool(out["enabled"])
    out["ema"] = bool(out["ema"])
    for k in ("lambda_max", "warmup_frac", "lambda_vicreg", "zeta",
              "std_alert_frac"):
        out[k] = float(out[k])
    for k in ("collapse_consecutive", "grad_conflict_consecutive",
              "std_log_every"):
        out[k] = int(out[k])
    # validasi
    if not (0.0 <= out["warmup_frac"] < 1.0):
        raise ValueError(
            f"jepa_t1.warmup_frac harus di [0,1), dapat {out['warmup_frac']}")
    if out["lambda_max"] < 0:
        raise ValueError(
            f"jepa_t1.lambda_max harus >= 0, dapat {out['lambda_max']}")
    if out["lambda_vicreg"] < 0:
        raise ValueError(
            f"jepa_t1.vicreg.lambda harus >= 0, dapat {out['lambda_vicreg']}")
    if out["zeta"] < 0:
        raise ValueError(
            f"jepa_t1.vicreg.zeta harus >= 0, dapat {out['zeta']}")
    if not (0.0 < out["std_alert_frac"] <= 1.0):
        raise ValueError(
            f"jepa_t1.std_alert_frac harus di (0,1], dapat {out['std_alert_frac']}")
    if out["collapse_consecutive"] < 1:
        raise ValueError(
            f"jepa_t1.collapse_consecutive harus >= 1, dapat {out['collapse_consecutive']}")
    if out["grad_conflict_consecutive"] < 1:
        raise ValueError(
            f"jepa_t1.grad_conflict_consecutive harus >= 1, dapat {out['grad_conflict_consecutive']}")
    if out["mode"] not in ("views", "stp"):
        raise ValueError(
            f"jepa_t1.mode harus 'views' atau 'stp', dapat {out['mode']!r}")
    return out