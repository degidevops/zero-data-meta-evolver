"""Verifikasi solusi: ekstrak kode dari output model, eksekusi di subprocess
terisolasi dengan batas timeout/memori, jalankan hidden tests. Reward: biner.

Keamanan eksekusi (MVP+ — cukup untuk VM sementara seperti Colab/Kaggle):
- subprocess terpisah + timeout keras + os.killpg saat timeout (cucu proses
  hasil fork solusi ikut mati — start_new_session=True)
- resource limits via preexec_fn: memori (RLIMIT_AS), CPU (RLIMIT_CPU),
  ukuran file (RLIMIT_FSIZE), jumlah proses (RLIMIT_NPROC anti fork-bomb)
- env MINIMAL (PATH/HOME/LANG/TMPDIR/PYTHONIOENCODING): token seperti
  GITHUB_TOKEN/HF_TOKEN TIDAK pernah terlihat oleh kode solusi
- hidden tests dikirim via STDIN dan dimuat runner SEBELUM kode solusi
  di-exec; cases.json tidak pernah menyentuh disk -> tidak bisa ditulis-uang
  maupun dibaca solusi (stdin sudah dikuras sebelum exec)
- verdict runner: returncode 0 WAJIB; hanya baris TERAKHIR non-kosong yang
  di-parse; skema verdict ketat; cross-check baris detail "ZDME-T i ok" per
  test (stdout palsu tanpa eksekusi test nyata tidak konsisten)
- stdout dibatasi 1 MB (anomali/print-loop patologis)
- strict-tipe DUA ARAH untuk bool (True != 1 dan 1 != True)

Sisa risiko yang DITERIMA di level MVP+ (butuh container/gVisor — Fase 1+):
kode solusi dieksekusi di proses yang SAMA dengan runner verdict; solusi yang
sengaja dirakit penyerang (monkey-patch perbandingan, atau mengarang verdict +
detail yang konsisten bila tahu jumlah test) tidak bisa dihentikan in-process.
Mitigasi MVP+: tidak ada file test di disk, stdin dikuras, env minimal,
limit proses/memori. Untuk Fase 1 (proposer berevolusi): pisah proses
eksekusi/penilaian atau container.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import tempfile

_FENCE_RE = re.compile(r"```[a-zA-Z]*\s*\n(.*?)```", re.DOTALL)

_MAX_OUT = 1_000_000  # stdout runner wajar: verdict + <1 baris detail per test

# Runner yang dieksekusi di subprocess: muat hidden tests dari STDIN (sebelum
# kode solusi di-exec), load solusi, jalankan semua test case.
RUNNER_SRC = """
import json, sys, io, contextlib, importlib.util

def main():
    # 1) Muat hidden tests DARI STDIN sebelum kode solusi dieksekusi —
    #    test tidak pernah ada di disk; stdin sudah dikuras sebelum exec,
    #    jadi kode solusi tidak bisa membaca args/expected.
    try:
        cases = json.loads(sys.stdin.read())
        if not isinstance(cases, list):
            raise ValueError("cases bukan list")
        for c in cases:
            if not (isinstance(c, dict) and isinstance(c.get("args"), list)
                    and "expected" in c):
                raise ValueError("case tidak valid: wajib dict args(list)+expected")
    except BaseException as e:
        print(json.dumps({"passed": 0, "total": -1, "fails": ["cases: " + repr(e)[:300]]}))
        return
    # 2) Baru exec kode solusi
    sol_path, func_name = sys.argv[1], sys.argv[2]
    try:
        spec = importlib.util.spec_from_file_location("solution", sol_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, func_name)
    except BaseException as e:
        print(json.dumps({"passed": 0, "total": -1, "fails": ["load: " + repr(e)[:300]]}))
        return
    # 3) Jalankan test. Setiap hasil dicatat sebagai baris detail "ZDME-T i ok"
    #    (di luar redirect) untuk cross-check di induk — verdict stdout palsu
    #    tanpa eksekusi nyata tidak akan konsisten dengan detail ini.
    passed, fails = 0, []
    for i, c in enumerate(cases):
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                got = fn(*c["args"])
            ok = bool(got == c["expected"])
            if isinstance(c["expected"], bool) != isinstance(got, bool):
                ok = False  # strict dua arah: True != 1 dan 1 != True
            if ok:
                passed += 1
            elif len(fails) < 5:
                fails.append({"args": c["args"], "expected": repr(c["expected"]), "got": repr(got)[:120]})
        except BaseException as e:
            if len(fails) < 5:
                fails.append({"args": c["args"], "error": repr(e)[:200]})
            ok = False
        print("ZDME-T %d %d" % (i, 1 if ok else 0))
    print(json.dumps({"passed": passed, "total": len(cases), "fails": fails}))

main()
"""


def norm_code(code):
    """Normalisasi kode (dipakai bersama run_round & jepa_eval — satu-satunya
    tempat definisi agar jalur embed latih dan eval JEPA identik)."""
    return "\n".join(line.rstrip() for line in (code or "").strip().splitlines())


def extract_code(text):
    """Ambil kode Python dari output mentah model (fenced block / teks polos)."""
    if not text:
        return None
    blocks = [b.strip() for b in _FENCE_RE.findall(text) if b.strip()]
    if blocks:
        return blocks[0]
    t = text.strip()
    if t.startswith("```"):  # fence tidak ditutup
        t = re.sub(r"^```[a-zA-Z]*\s*\n?", "", t)
        t = re.sub(r"\n?```\s*$", "", t)
        return t.strip() or None
    idx = t.find("def ")
    if idx >= 0:
        return t[idx:].strip()
    return t or None


def _minimal_env():
    """Env minimal untuk subprocess verifier — token/secret induk (GITHUB_TOKEN,
    HF_TOKEN, dsb.) TIDAK diwariskan ke kode solusi."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", ""),
        "LANG": "C.UTF-8",
        "PYTHONIOENCODING": "utf-8",
    }
    tmp = os.environ.get("TMPDIR") or tempfile.gettempdir()
    if tmp:
        env["TMPDIR"] = tmp
    return env


def _preexec(mode, timeout, mem_limit_mb):
    """Mode 'full'  : RLIMIT_AS + RLIMIT_CPU + RLIMIT_FSIZE + RLIMIT_NPROC (Colab/Linux normal).
    Mode 'no_as'  : CPU + FSIZE + NPROC saja (Termux/bionic: RLIMIT_AS kecil membuat
                    linker gagal spawn — diverifikasi lewat probe).
    Mode 'none'   : tanpa preexec_fn; hanya timeout subprocess."""
    def _set():
        try:
            import resource
            if mode == "full":
                mem = int(mem_limit_mb) * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
            cpu = int(timeout) + 2
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
            resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
            # Anti fork-bomb: batas jumlah proses per-uid bagi keturunan runner.
            # Nilai longgar (512) agar tidak false-negative di VM yang sudah
            # padat proses; kegagalan setrlimit di platform tertentu diabaikan.
            resource.setrlimit(resource.RLIMIT_NPROC, (512, 512))
        except Exception:
            pass  # platform tanpa resource module: andalkan timeout subprocess
    return _set


_limits_mode = None  # cache hasil probe per proses


def _detect_limits_mode(timeout=30, mem_limit_mb=1024):
    """Probe sekali: subprocess trivial dengan limit penuh. Turun grade bila gagal."""
    global _limits_mode
    if _limits_mode is not None:
        return _limits_mode
    env = _minimal_env()
    for mode in ("full", "no_as", "none"):
        if mode == "none":
            _limits_mode = "none"
            return _limits_mode
        try:
            proc = subprocess.run(
                [sys.executable, "-c", "pass"],
                capture_output=True, timeout=60, env=env,
                preexec_fn=_preexec(mode, timeout, mem_limit_mb))
            if proc.returncode == 0:
                _limits_mode = mode
                return _limits_mode
        except Exception:
            pass
    _limits_mode = "none"
    return _limits_mode


def _kill_group(proc):
    """Matikan seluruh process-group (termasuk cucu proses hasil fork solusi).
    proc dibuat dengan start_new_session=True sehingga pgid == proc.pid."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.communicate(timeout=10)  # reap + drain pipe
    except Exception:
        pass


def verify_code(code, func_name, test_cases, timeout=10.0, mem_limit_mb=1024):
    """Jalankan kode against hidden tests. Return dict passed/n_passed/total/error."""
    total = len(test_cases)

    def fail(err, n=0):
        return {"passed": False, "n_passed": n, "total": total, "error": err}

    if not code or not code.strip():
        return fail("kode kosong")
    if not test_cases:
        return fail("suite test kosong — verdict tidak trustworthy")
    try:
        compile(code, "<solution>", "exec")
    except (SyntaxError, ValueError) as e:
        return fail(f"sintaks: {e}")

    with tempfile.TemporaryDirectory(prefix="verify_") as td:
        sol = os.path.join(td, "solution.py")
        runner = os.path.join(td, "runner.py")
        with open(sol, "w", encoding="utf-8") as f:
            f.write(code)
        with open(runner, "w", encoding="utf-8") as f:
            f.write(RUNNER_SRC)
        mode = _detect_limits_mode(timeout, mem_limit_mb)
        env = _minimal_env()
        payload = json.dumps(test_cases)
        try:
            proc = subprocess.Popen(
                [sys.executable, runner, sol, func_name],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, cwd=td, env=env,
                start_new_session=True,
                preexec_fn=_preexec(mode, timeout, mem_limit_mb) if mode != "none" else None,
            )
        except Exception as e:
            return fail(f"spawn: {e!r}")
        try:
            out, err = proc.communicate(input=payload, timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            return fail(f"timeout >{timeout}s")

        # Gate returncode: runner yang dimatikan/di-exit paksa kode solusi
        # (os._exit) tidak bisa mengklaim verdict yang valid.
        if proc.returncode != 0:
            e = (err or "").strip().splitlines()
            return fail(f"runner rc={proc.returncode}: " + (e[-1][:200] if e else "tanpa stderr"))
        if len(out or "") > _MAX_OUT:
            return fail("stdout runner di atas batas — anomali/print-loop")

        # Parse HANYA baris terakhir non-kosong (verdict runner); stdout palsu
        # di tengah tidak lagi valid.
        result = None
        lines = [l for l in (out or "").splitlines() if l.strip()]
        if lines:
            last = lines[-1].strip()
            if last.startswith("{"):
                try:
                    result = json.loads(last)
                except json.JSONDecodeError:
                    result = None
        if not isinstance(result, dict) or "passed" not in result or "total" not in result:
            e = (err or "").strip().splitlines()
            return fail("runner gagal: " + (e[-1][:200] if e else "verdict tidak ditemukan di stdout"))
        try:
            n_passed = int(result.get("passed", 0))
        except (TypeError, ValueError):
            return fail("verdict passed bukan angka")

        # Cross-check detail eksekusi: jumlah baris "ZDME-T i ok" harus persis
        # == total, dan semua ber-ok bila verdict mengklaim passed == total.
        det = [l.strip() for l in (out or "").splitlines()
               if l.strip().startswith("ZDME-T ")]
        n_det_ok = sum(1 for l in det if l.endswith(" 1"))
        if len(det) != total or (n_passed == total and n_det_ok != total):
            return fail("cross-check detail gagal — verdict tidak konsisten "
                        "dengan eksekusi test (indikasi stdout palsu)")

        ok = (result.get("total") == total) and (n_passed == total)
        return {
            "passed": ok,
            "n_passed": n_passed,
            "total": total,
            "error": None if ok else json.dumps(result.get("fails", []))[:400],
        }


def verify_solution(model_output, task, timeout=10.0, mem_limit_mb=1024):
    """Verifikasi satu output model untuk satu Task."""
    code = extract_code(model_output)
    if not code:
        return {"passed": False, "n_passed": 0, "total": len(task.test_cases),
                "error": "tidak ada kode yang terekstrak"}
    return verify_code(code, task.func_name, task.test_cases, timeout, mem_limit_mb)
