"""CLI Fase 0.5: latih + evaluasi "naluri" (predictor laten gaya JEPA).

TERPISAH dari run_round.py (pipeline RFT Fase 0) — tidak menulis ronde,
tidak menyentuh dataset_accum, tidak memicu gerbang collapse. Hanya MEMBACA
dataset_accum.jsonl (untuk latih) dan kolam eval beku (untuk evaluasi).
Output: runs/jepa-<timestamp>.json + push log ke GitHub (best-effort).

Pemakaian (dari root repo):
    python -m src.run_jepa --config configs/jepa.json            # run penuh
    python -m src.run_jepa --config configs/jepa.json --smoke    # versi cepat
    python -m src.run_jepa --config configs/jepa.json --skip-train  # pakai predictor lama

Resource (T4 16GB): peak = model fp16 (~1.5GB) + KV cache generasi + predictor
~1M param + embedding cache ~6MB. Jauh lebih ringan dari ronde RFT penuh.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone

try:
    from src import model_io, sync, taskgen, train_jepa, jepa_eval
except ImportError:  # dijalankan sebagai skrip langsung
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src import model_io, sync, taskgen, train_jepa, jepa_eval

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(ROOT, "configs", "jepa.json")


def load_config(path):
    with open(path) as f:
        return json.load(f)


def resolve_adapter(ckpt_dir, mode, log=print):
    """mode 'auto' -> round-* terbaru dengan adapter; None/'off' -> base;
    string lain -> path adapter (dipakai bila ada)."""
    if not mode or mode == "off":
        return None
    if mode != "auto":
        if os.path.isdir(mode) and os.path.exists(
                os.path.join(mode, "adapter_model.safetensors")):
            return mode
        log(f"⚠️ adapter path '{mode}' tidak ditemukan — pakai base model")
        return None
    best, best_r = None, -1
    for p in glob.glob(os.path.join(ckpt_dir, "round-*")):
        m = re.search(r"round-(\d+)$", os.path.basename(p))
        if m and os.path.exists(os.path.join(p, "adapter_model.safetensors")):
            r = int(m.group(1))
            if r > best_r:
                best, best_r = p, r
    if best:
        log(f"adapter otomatis: {best} (round-{best_r})")
    else:
        log("adapter otomatis: tidak ditemukan — pakai base model")
    return best


def _model_tag(model_id, adapter):
    """Tag unik state encoder untuk fingerprint cache embedding.

    WAJIB menyertakan sha adapter (kalau ada): setelah ronde RFT baru,
    adapter berubah -> embedding spec/solusi harus dihitung ulang, tidak
    boleh pakai cache dari encoder state lain. Tanpa ini, cache lama akan
    dipakai ulang diam-diam dan semua metrik jadi invalid (temuan review #3)."""
    sha = None
    if adapter:
        f = os.path.join(adapter, "adapter_model.safetensors")
        if os.path.exists(f):
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            sha = h.hexdigest()[:16]
    return f"{model_id}|sha={sha or 'base'}"


def resolve_accum(cfg, log=print):
    """dataset_accum.jsonl lokal; bila hilang, coba restore backend sync."""
    path = os.path.join(ROOT, cfg["data"]["accum_path"])
    if not os.path.exists(path):
        log("dataset_accum.jsonl tidak ada lokal — coba restore dari backend sync...")
        ckpt = os.path.join(ROOT, cfg["data"].get("output_dir", "checkpoints"))
        sync.restore_checkpoints(ckpt, cfg, log)
    if os.path.exists(path):
        return train_jepa.load_accum(path), path
    raise SystemExit(
        "dataset_accum.jsonl tidak ditemukan (lokal maupun backend sync). "
        "Jalankan Fase 0 (run_round) minimal 1 ronde dulu, atau set "
        "data.accum_path / sync.checkpoint_backend di configs/jepa.json.")


def main():
    ap = argparse.ArgumentParser(description="Fase 0.5: naluri JEPA (latih+eval)")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--smoke", action="store_true",
                    help="versi cepat (pool kecil, epoch sedikit, tanpa sync)")
    ap.add_argument("--skip-train", action="store_true",
                    help="pakai predictor tersimpan, jangan latih ulang")
    ap.add_argument("--no-sync", action="store_true", help="jangan push GitHub")
    args = ap.parse_args()

    t0 = time.time()
    log = lambda *a: print(*a, flush=True)  # noqa: E731
    cfg = load_config(args.config)
    if args.smoke:
        cfg["jepa"]["epochs"] = min(cfg["jepa"].get("epochs", 30), 5)
        cfg["eval"]["n_samples"] = min(cfg["eval"].get("n_samples", 8), 4)
        cfg["eval"]["pool_per_family"] = min(cfg["eval"].get("pool_per_family", 10), 1)
        cfg["eval"]["max_tasks"] = 8

    ckpt = os.path.join(ROOT, cfg["data"].get("output_dir", "checkpoints"))
    runs_dir = os.path.join(ROOT, cfg["data"].get("runs_dir", "runs"))
    os.makedirs(runs_dir, exist_ok=True)
    jc, ecfg = cfg["jepa"], cfg["eval"]

    # --- 0. adapter (untuk tag encoder + generasi) -----------------------------
    adapter = resolve_adapter(ckpt, ecfg.get("use_adapter", "auto"), log)
    jc = dict(jc)
    jc["model_tag"] = _model_tag(cfg["model"], adapter)
    log(f"model_tag encoder (cache embedding): {jc['model_tag']}")

    log("=" * 60)
    log("FASE 0.5 — naluri laten (JEPA-flavored head) " + ("[SMOKE]" if args.smoke else ""))
    log("=" * 60)

    # --- 1. data latih --------------------------------------------------------
    accum, accum_path = resolve_accum(cfg, log)
    log(f"dataset akumulasi: {len(accum)} solusi ({accum_path})")
    if not accum:
        raise SystemExit("dataset_accum kosong — tidak ada yang bisa dilatih.")

    # --- 2. model (base [+ adapter]) untuk embedding & generasi ----------------
    log(f"memuat model {cfg['model']} (dtype {cfg.get('dtype', 'auto')})...")
    model, tok = model_io.load_base(cfg["model"], cfg.get("dtype", "auto"))
    if adapter:
        model, tok = model_io.load_with_adapter(model, tok, adapter)

    # --- 3. embedding + split + latih predictor ---------------------------------
    items = train_jepa.embed_accum(model, tok, accum, jc, log)
    items_tr, items_ho = train_jepa.split_holdout(
        items, jc.get("holdout_frac", 0.2), cfg.get("seed", 42))
    log(f"split: {len(items_tr)} latih / {len(items_ho)} holdout (per-solusi, "
        f"stratified keluarga)")

    # smoke TIDAK boleh menimpa predictor riil (pola runs_smoke/checkpoints_smoke)
    pred_base = os.path.join(ROOT, "checkpoints_smoke" if args.smoke else
                             cfg["data"].get("output_dir", "checkpoints"))
    pred_path = os.path.join(pred_base, "jepa", "predictor.pt")
    ho_loss = None
    if args.skip_train and not os.path.exists(pred_path):
        log("⚠️ --skip-train tapi predictor.pt tidak ada — latih dari awal")
    if args.skip_train and os.path.exists(pred_path):
        predictor, pmeta = train_jepa.load_predictor(pred_path)
        train_info = pmeta.get("train_info", {})
        ho_loss = pmeta.get("holdout_loss")
        log(f"predictor dimuat dari {pred_path} (--skip-train, "
            f"holdout_loss={ho_loss})")
    else:
        predictor, train_info = train_jepa.train_predictor(items_tr, jc,
                                                           cfg.get("seed", 42), log=log)
        ho_loss = train_jepa.holdout_loss(predictor, items_ho)
        log(f"holdout cosine loss: {ho_loss}")
        train_jepa.save_predictor(predictor, pred_path, meta={"train_info": train_info,
                                                              "holdout_loss": ho_loss})
        log(f"predictor tersimpan: {pred_path}")
    model_io.free_memory()

    # --- 4. evaluasi pada kolam eval beku ---------------------------------------
    pool = taskgen.make_pool(ecfg.get("pool_per_family", 10),
                             ecfg.get("pool_seed", 777),
                             ecfg.get("pool_name", "eval-frozen"))
    if ecfg.get("max_tasks"):
        pool = pool[:ecfg["max_tasks"]]
    log(f"kolam eval: {len(pool)} tugas "
        f"({ecfg.get('pool_name', 'eval-frozen')}, seed {ecfg.get('pool_seed', 777)})")
    metrics = jepa_eval.run_eval(model, tok, predictor, pool, ecfg,
                                 cfg.get("verifier", {}), log)

    # --- 5. verdict gerbang ------------------------------------------------------
    gates = cfg.get("gates", {})
    auc = metrics["sample_auc"]["trained"]
    hit1 = metrics["rerank"].get("hit@1")
    rand1 = metrics["rerank"].get("random_hit@1")
    auc_min = gates.get("sample_auc_min", 0.7)
    ok_auc = auc is not None and auc >= auc_min
    ok_rr = (hit1 is not None and rand1 is not None and hit1 > rand1) \
        if gates.get("rerank_beats_random", True) else True
    if auc is None or hit1 is None:
        verdict = "DATA TERBATAS"
    elif ok_auc and ok_rr:
        verdict = "LULUS"
    else:
        verdict = "BELUM LULUS"

    log("-" * 60)
    log(f"sample AUC (trained): {auc}  (raw cos: {metrics['sample_auc']['raw_cosine']})"
        f"  [gate >= {auc_min}: {'OK' if ok_auc else 'TIDAK'}]")
    log(f"rerank hit@1: {hit1} vs acak {rand1}  (lift {metrics['rerank'].get('lift@1')})"
        f"  [gate > acak: {'OK' if ok_rr else 'TIDAK'}]")
    log(f"rerank hit@2: {metrics['rerank'].get('hit@2')} vs acak {metrics['rerank'].get('random_hit@2')}")
    log(f"task AUC (max skor): {metrics['task_auc']['trained_max']}"
        f"  (raw cos: {metrics['task_auc']['raw_cosine_max']})")
    fp = metrics.get("family_probe") or {}
    if fp:
        log(f"probe keluarga (directional): spearman {fp.get('spearman')} "
            f"n={fp.get('n_families')}")
    log(f"VERDICT: {verdict}")
    log(f"durasi: {time.time() - t0:.0f} dtk")

    # --- 6. tulis hasil + sync ---------------------------------------------------
    result = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "smoke": bool(args.smoke),
        "model": cfg["model"],
        "adapter": os.path.basename(adapter) if adapter else None,
        "adapter_dir": adapter,
        "n_accum": len(accum),
        "predictor": {"path": pred_path,
                      "model_tag": jc.get("model_tag"),
                      "n_params": train_info.get("n_params"),
                      "train_loss_final": (train_info.get("hist") or [None])[-1],
                      "holdout_loss": ho_loss,
                      "gamma_vicreg": train_info.get("gamma"),
                      "skipped_train": bool(args.skip_train)},
        "eval": {k: v for k, v in metrics.items() if k != "family"},
        "family": metrics.get("family"),
        "gates": {"sample_auc_min": auc_min,
                  "ok_auc": ok_auc, "ok_rerank": ok_rr},
        "verdict": verdict,
        "config_snapshot": {"jepa": jc, "eval": ecfg,
                            "verifier": cfg.get("verifier", {})},
        "duration_sec": round(time.time() - t0, 1),
    }
    # spec_z tidak serializable ke JSON — buang dari family stats
    for f in result.get("family") or []:
        f.pop("_spec_z", None)
    out_path = os.path.join(
        runs_dir,
        "jepa-smoke.json" if args.smoke else
        f"jepa-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    log(f"hasil: {out_path}")

    if not args.no_sync and not args.smoke:
        sync.backup_jepa(ckpt, cfg, log)  # best-effort; internal try/except
        sync.git_sync_logs(
            result, cfg, log,
            msg=(f"jepa: Fase 0.5 {verdict} — sample AUC {auc}, "
                 f"hit@1 {hit1} (acak {rand1})"))
    else:
        log("sync log dilewati" + (" (smoke)" if args.smoke else " (--no-sync)"))


if __name__ == "__main__":
    main()
