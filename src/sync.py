"""Sinkronisasi artefak run: log ke GitHub (per ronde) + checkpoint ke storage persisten.

Dua masalah yang dijawab:
1. "Ribet kirim balik" — runs/ (log.md + ronde-N.json) di-commit & push otomatis
   ke GitHub tiap ronde, asalkan GITHUB_TOKEN (atau GH_TOKEN) ter-set.
2. "Colab reset = ngulang lagi" — state training (adapter round-N +
   dataset_accum.jsonl + candidates_accum.jsonl) di-backup tiap ronde ke Google Drive (Colab) atau
   Hugging Face Hub; saat sesi baru, state dipulihkan otomatis sehingga
   training LANJUT dari ronde terakhir, bukan mengulang.

Backend checkpoint: "drive" | "hf" | "auto" | "none".
  auto  -> drive bila /content/drive ter-mount, selain itu hf bila
          HF_TOKEN + sync.hf_repo ter-set, selain itu none.
Env yang dipakai:
  GITHUB_TOKEN / GH_TOKEN  -> push runs/ ke GitHub (fine-grained token, scope: repo)
  HF_TOKEN                 -> backup/restore checkpoint via Hugging Face Hub
  ZDME_HF_REPO             -> override repo HF (default: sync.hf_repo di config)

Semua operasi di sini BEST-EFFORT: kegagalan sync tidak pernah menghentikan
training — hanya dicatat sebagai peringatan. Token tidak pernah dicetak.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_REMOTE = "https://github.com/degidevops/zero-data-meta-evolver.git"

_warned = set()


# ---------------------------------------------------------------------------
# Util
# ---------------------------------------------------------------------------

def _sync_cfg(cfg):
    return cfg.get("sync", {}) or {}


def _git(*args, **kw):
    kw.setdefault("capture_output", True)
    kw.setdefault("text", True)
    kw.setdefault("cwd", ROOT)
    kw.setdefault("timeout", 180)
    return subprocess.run(["git", *args], **kw)


def _redact(s, token):
    if token and s:
        return s.replace(token, "***")
    return s


def _github_token():
    return os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""


def _authed_url(token):
    """URL remote origin dengan token disisipkan (untuk push non-interaktif)."""
    p = _git("remote", "get-url", "origin")
    url = (p.stdout.strip() if p.returncode == 0 else "") or _DEFAULT_REMOTE
    if url.startswith("https://"):
        return url.replace("https://", f"https://x-access-token:{token}@", 1)
    return url  # ssh dkk. — andalkan credential helper yang ada


def _current_branch():
    p = _git("rev-parse", "--abbrev-ref", "HEAD")
    b = p.stdout.strip() if p.returncode == 0 else ""
    return b if b and b != "HEAD" else "main"


# ---------------------------------------------------------------------------
# 1. Push log ke GitHub (per ronde)
# ---------------------------------------------------------------------------

def git_sync_logs(d, cfg, log=print, msg=None):
    """Commit runs/ lalu push ke GitHub. Best-effort; return True bila push ok.

    msg: pesan commit kustom (dipakai run_jepa); None -> pesan default ronde.
    """
    sc = _sync_cfg(cfg)
    if not sc.get("git_push", True):
        return False
    token = _github_token()
    if not token:
        _warn_once("no-token", log,
                   "⚠️ sync log GitHub dilewati: GITHUB_TOKEN tidak di-set "
                   "(log tetap tersimpan lokal di runs/)")
        return False

    runs_dir = os.path.join(ROOT, _sync_cfg(cfg).get("runs_dir", "runs"))
    url = _authed_url(token)
    branch = _current_branch()
    try:
        if _git("config", "user.name").returncode != 0:
            _git("config", "user.name", "colab-auto-sync")
            _git("config", "user.email", "colab-auto-sync@users.noreply.github.com")

        _git("add", "--", runs_dir)
        staged = _git("diff", "--cached", "--quiet").returncode != 0
        if staged:
            if msg is None:
                p1 = (d.get("eval") or {}).get("pass@1")
                msg = (f"run: ronde {d.get('round')} auto-sync — "
                       f"pass@1 {p1 if p1 is not None else '-'} ({d.get('status', '?')})")
            pc = _git("commit", "-m", msg)
            if pc.returncode != 0:  # C-misc: dulu returncode commit diabaikan
                log("⚠️ sync log: git commit gagal — "
                    + _redact((pc.stderr or "").strip(), token)[:200])
                return False

        # Sinkronkan dulu (ronde sebelumnya / commit manual lain), baru push.
        p = _git("pull", "--rebase", url, branch)
        if p.returncode != 0:
            _git("rebase", "--abort")
            log("⚠️ sync log: pull --rebase gagal (kemungkinan konflik di runs/) "
                "— push dilewati, log tetap aman di lokal")
            return False
        p = _git("push", url, f"HEAD:{branch}")
        if p.returncode != 0:
            log("⚠️ sync log: push ditolak — " + _redact((p.stderr or "").strip(), token)[:300])
            return False
        log(f"📤 sync log GitHub OK ({branch}"
            + (", commit baru" if staged else ", sudah sinkron") + ")")
        return True
    except Exception as e:
        log(f"⚠️ sync log GitHub gagal (tidak menggangu training): "
            f"{_redact(str(e), token)[:300]}")
        return False


# ---------------------------------------------------------------------------
# 2. Checkpoint: pilih backend
# ---------------------------------------------------------------------------

def _drive_root(cfg):
    sub = _sync_cfg(cfg).get("drive_subfolder", "zero-data-meta-evolver/checkpoints")
    return os.path.join("/content", "drive", "MyDrive", sub)


def _drive_mounted():
    return os.path.isdir("/content/drive/MyDrive")


def _hf_repo(cfg):
    # Env override config (sesuai docstring modul) — pindah repo ad-hoc
    # tanpa edit config; config jadi default bila env tidak di-set.
    return os.environ.get("ZDME_HF_REPO") or _sync_cfg(cfg).get("hf_repo") or ""


def _hf_token():
    """Token HF dari env; kosong -> andalkan login tersimpan (huggingface-cli)."""
    return os.environ.get("HF_TOKEN") or ""


def _hf_logged_in():
    """Ada login tersimpan? (env token ATAU file token cache huggingface_hub)."""
    if _hf_token():
        return True
    for home in (os.environ.get("HF_HOME"),
                 os.path.join(os.path.expanduser("~"), ".cache", "huggingface"),
                 os.path.join(os.path.expanduser("~"), ".huggingface")):
        if home and os.path.isfile(os.path.join(home, "token")):
            return True
    return False


def _hf_api():
    """(api, token) — token=None berarti pakai login tersimpan di mesin itu."""
    from huggingface_hub import HfApi
    tok = _hf_token() or None
    return HfApi(), tok


def _ensure_hf_repo(api, repo, token=None, log=print):
    """Buat repo HF privat bila belum ada (best-effort)."""
    try:
        api.repo_info(repo_id=repo, repo_type="model", token=token)
        return True
    except Exception:
        pass
    try:
        api.create_repo(repo_id=repo, repo_type="model", private=True,
                        exist_ok=True, token=token)
        log(f"☁️ repo HF dibuat (privat): {repo}")
        return True
    except Exception as e:
        log(f"⚠️ gagal membuat repo HF {repo}: {e}")
        return False


def _backend(cfg, log):
    b = (_sync_cfg(cfg).get("checkpoint_backend") or "auto").lower()
    if b == "drive":
        return "drive" if _drive_mounted() else None
    if b == "hf":
        return "hf" if (_hf_repo(cfg) and _hf_logged_in()) else None
    if b == "none":
        return None
    # auto
    if _drive_mounted():
        return "drive"
    if _hf_repo(cfg) and _hf_logged_in():
        return "hf"
    return None


def _warn_once(key, log, msg):
    if key not in _warned:
        _warned.add(key)
        log(msg)


# ---------------------------------------------------------------------------
# 3. Checkpoint: backup per ronde
# ---------------------------------------------------------------------------

def backup_checkpoints(ckpt_dir, r, cfg, log=print):
    """Backup dataset akum + adapter round-r ke backend terpilih. Best-effort."""
    backend = _backend(cfg, log)
    if backend is None:
        _warn_once("no-backend", log,
                   "⚠️ backup checkpoint dilewati: tidak ada backend "
                   "(mount Google Drive, atau set HF_TOKEN + sync.hf_repo). "
                   "Bila Colab reset, training harus mengulang.")
        return False
    accum = os.path.join(ckpt_dir, "dataset_accum.jsonl")
    cand = os.path.join(ckpt_dir, "candidates_accum.jsonl")
    rd = os.path.join(ckpt_dir, f"round-{r}")
    try:
        if backend == "drive":
            root = _drive_root(cfg)
            os.makedirs(root, exist_ok=True)
            if os.path.exists(accum):
                shutil.copy2(accum, os.path.join(root, "dataset_accum.jsonl"))
            if os.path.exists(cand):
                shutil.copy2(cand, os.path.join(root, "candidates_accum.jsonl"))
            if os.path.isdir(rd):
                shutil.copytree(rd, os.path.join(root, f"round-{r}"),
                                dirs_exist_ok=True)
            # Pointer informatif: restore HF membacanya (mempersempit pattern);
            # restore Drive menyalin semua direktori round-* apa adanya.
            with open(os.path.join(root, "latest"), "w") as f:
                f.write(str(r))
        else:  # hf
            api, tok = _hf_api()
            repo = _hf_repo(cfg)
            if not _ensure_hf_repo(api, repo, tok, log):
                return False
            if os.path.exists(accum):
                api.upload_file(repo_id=repo, path_or_fileobj=accum,
                                path_in_repo="dataset_accum.jsonl",
                                repo_type="model", token=tok)
            if os.path.exists(cand):
                api.upload_file(repo_id=repo, path_or_fileobj=cand,
                                path_in_repo="candidates_accum.jsonl",
                                repo_type="model", token=tok)
            if os.path.isdir(rd):
                api.upload_folder(repo_id=repo, folder_path=rd,
                                  path_in_repo=f"round-{r}",
                                  repo_type="model", token=tok)
            api.upload_file(repo_id=repo, path_or_fileobj=str(r).encode(),
                            path_in_repo="latest", repo_type="model", token=tok)
        log(f"💾 backup checkpoint round-{r} OK ({backend})")
        return True
    except Exception as e:
        log(f"⚠️ backup checkpoint round-{r} gagal (tidak menggangu training): {e}")
        return False


def backup_jepa(ckpt_dir, cfg, log=print):
    """Backup predictor laten Fase 0.5 (checkpoints/jepa/predictor.pt, ~1 MB)
    ke backend terpilih. Best-effort — kegagalan tidak membatalkan hasil run."""
    jp = os.path.join(ckpt_dir, "jepa", "predictor.pt")
    if not os.path.exists(jp):
        return False
    backend = _backend(cfg, log)
    if backend is None:
        _warn_once("no-backend", log,
                   "⚠️ backup predictor jepa dilewati: tidak ada backend "
                   "(set HF_TOKEN + sync.hf_repo, atau backend 'drive').")
        return False
    try:
        if backend == "drive":
            root = _drive_root(cfg)
            dst_dir = os.path.join(root, "jepa")
            os.makedirs(dst_dir, exist_ok=True)
            shutil.copy2(jp, os.path.join(dst_dir, "predictor.pt"))
        else:  # hf
            api, tok = _hf_api()
            repo = _hf_repo(cfg)
            if not _ensure_hf_repo(api, repo, tok, log):
                return False
            api.upload_file(repo_id=repo, path_or_fileobj=jp,
                            path_in_repo="jepa/predictor.pt",
                            repo_type="model", token=tok)
        log(f"💾 backup predictor jepa OK ({backend})")
        return True
    except Exception as e:
        log(f"⚠️ backup predictor jepa gagal (tidak mengganggu hasil): {e}")
        return False


# ---------------------------------------------------------------------------
# 4. Checkpoint: restore di sesi baru
# ---------------------------------------------------------------------------

def restore_checkpoints(ckpt_dir, cfg, log=print):
    """Pulihkan state training dari backend bila lokal kosong (Colab reset).

    Return TRI-STATE (C4): "restored" = state dipulihkan; "local" = lokal sudah
    punya state (tidak perlu restore); "empty" = backend terjangkau tapi kosong
    (mulai ronde 1 sah); "failed" = backend tak terjangkau/error — state remote
    TIDAK diketahui, pemanggil harus skip backup remote agar tidak menimpa
    riwayat yang mungkin masih sehat. Tidak menimpa state lokal yang ada.
    """
    accum = os.path.join(ckpt_dir, "dataset_accum.jsonl")
    cand = os.path.join(ckpt_dir, "candidates_accum.jsonl")
    if os.path.exists(accum):
        # C-misc: guard dulu hanya accum — candidates_accum yang hilang membuat
        # restore ter-skip diam-diam (bahan JEPA-T2 tidak lengkap).
        if not os.path.exists(cand):
            log("⚠️ dataset_accum ada lokal tapi candidates_accum.jsonl HILANG — "
                "bahan JEPA-T2 tidak lengkap. Restore otomatis dilewati (state "
                "lokal tidak ditimpa); hapus state lokal yang tak lengkap atau "
                "pulihkan manual dari backend bila perlu.")
        return "local"  # lokal sudah punya state — jangan ditimpa
    backend = _backend(cfg, log)
    if backend is None:
        log("⚠️ backend checkpoint TIDAK tersedia — training mulai dari ronde 1 "
            "TANPA state lama (Colab reset = ngulang dari awal).")
        log("   Solusi: set HF_TOKEN (Colab: Runtime > Secrets > nama 'HF_TOKEN'), "
            "atau pakai backend 'drive' + mount Google Drive.")
        return "failed"  # C4: remote mungkin tetap berisi state — jangan ditimpa
    try:
        if backend == "drive":
            root = _drive_root(cfg)
            if not os.path.isdir(root):
                log(f"⚠️ Drive ter-mount tapi folder checkpoint tidak ada ({root}) "
                    "— mulai dari ronde 1.")
                return "empty"
            src_accum = os.path.join(root, "dataset_accum.jsonl")
            restored = False
            if os.path.exists(src_accum):
                os.makedirs(ckpt_dir, exist_ok=True)
                shutil.copy2(src_accum, accum)
                restored = True
            src_cand = os.path.join(root, "candidates_accum.jsonl")
            if os.path.exists(src_cand):
                os.makedirs(ckpt_dir, exist_ok=True)
                shutil.copy2(src_cand,
                             os.path.join(ckpt_dir, "candidates_accum.jsonl"))
                restored = True
            for name in sorted(os.listdir(root)):
                if re.fullmatch(r"round-\d+", name) and os.path.isdir(os.path.join(root, name)):
                    os.makedirs(ckpt_dir, exist_ok=True)
                    shutil.copytree(os.path.join(root, name),
                                    os.path.join(ckpt_dir, name), dirs_exist_ok=True)
                    restored = True
            src_jp = os.path.join(root, "jepa", "predictor.pt")
            if os.path.exists(src_jp):
                dst_jp = os.path.join(ckpt_dir, "jepa", "predictor.pt")
                os.makedirs(os.path.dirname(dst_jp), exist_ok=True)
                shutil.copy2(src_jp, dst_jp)
                restored = True
            if restored:
                log(f"♻️ checkpoint dipulihkan dari Google Drive ({root})")
                return "restored"
            log(f"⚠️ folder Drive {root} kosong — mulai dari ronde 1.")
            return "empty"
        else:  # hf
            from huggingface_hub import snapshot_download
            repo = _hf_repo(cfg)
            tok = _hf_token() or None
            try:
                from huggingface_hub import hf_hub_download
                latest_p = hf_hub_download(repo_id=repo, filename="latest",
                                           repo_type="model", token=tok)
                with open(latest_p) as f:
                    n = int(f.read().strip())
                patterns = [f"round-{n}/**", "dataset_accum.jsonl",
                            "candidates_accum.jsonl", "jepa/predictor.pt"]
            except Exception:
                patterns = ["round-*/**", "dataset_accum.jsonl",
                            "candidates_accum.jsonl", "jepa/predictor.pt"]
            snapshot_download(repo_id=repo, allow_patterns=patterns,
                              local_dir=ckpt_dir, token=tok)
            if os.path.exists(accum):
                log(f"♻️ checkpoint dipulihkan dari Hugging Face Hub ({repo})")
                return "restored"
            log(f"⚠️ repo HF {repo} tidak berisi checkpoint (pattern {patterns}) "
                "— mulai dari ronde 1.")
            return "empty"
    except Exception as e:
        log(f"⚠️ restore checkpoint gagal (lanjut tanpa state lama): {e}")
        return "failed"  # C4: remote tidak diketahui — pemanggil skip backup remote


# ---------------------------------------------------------------------------
# 5. Deteksi ronde lanjutan (auto-resume)
# ---------------------------------------------------------------------------

def detect_start_round(ckpt_dir, log=print):
    """Ronde berikutnya = max(round-N dengan adapter) + 1; 1 bila bersih."""
    best = 0
    if os.path.isdir(ckpt_dir):
        for name in os.listdir(ckpt_dir):
            m = re.fullmatch(r"round-(\d+)", name)
            # A3: kedua file wajib ada — direktori berisi config saja (crash di
            # tengah save_pretrained) bukan adapter utuh; backup/parsial tidak valid.
            if m and os.path.isfile(os.path.join(ckpt_dir, name, "adapter_config.json")) \
                    and os.path.isfile(os.path.join(ckpt_dir, name,
                                                    "adapter_model.safetensors")):
                best = max(best, int(m.group(1)))
    return best + 1
