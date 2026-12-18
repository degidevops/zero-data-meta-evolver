"""Verifikasi solusi: ekstrak kode dari output model, eksekusi di subprocess
terisolasi dengan batas timeout/memori, jalankan hidden tests. Reward: biner.

Keamanan eksekusi (cukup untuk VM sementara seperti Colab):
- subprocess terpisah + timeout keras
- resource limits via preexec_fn (memori RLIMIT_AS, CPU RLIMIT_CPU, file RLIMIT_FSIZE)
- cwd sementara (TemporaryDirectory), stdout/stderr model di-capture
Catatan: ini isolation level MVP, bukan sandbox keamanan penuh. Untuk Fase 1+
(agen menulis pipeline-nya sendiri) pertimbangkan container/gVisor.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile

_FENCE_RE = re.compile(r"```[a-zA-Z]*\s*\n(.*?)```", re.DOTALL)

# Runner yang dieksekusi di subprocess: load solusi, jalankan semua test case.
RUNNER_SRC = """
import json, sys, io, contextlib, importlib.util

def main():
    sol_path, cases_path, func_name = sys.argv[1], sys.argv[2], sys.argv[3]
    try:
        spec = importlib.util.spec_from_file_location("solution", sol_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, func_name)
    except BaseException as e:
        print(json.dumps({"passed": 0, "total": -1, "fails": ["load: " + repr(e)[:300]]}))
        return
    try:
        cases = json.load(open(cases_path))
    except BaseException as e:
        print(json.dumps({"passed": 0, "total": -1, "fails": ["cases: " + repr(e)[:300]]}))
        return
    passed, fails = 0, []
    for c in cases:
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                got = fn(*c["args"])
            ok = bool(got == c["expected"])
            if isinstance(c["expected"], bool) and not isinstance(got, bool):
                ok = False  # True != 1 di Python; tipe bool harus strict
            if ok:
                passed += 1
            elif len(fails) < 5:
                fails.append({"args": c["args"], "expected": repr(c["expected"]), "got": repr(got)[:120]})
        except BaseException as e:
            if len(fails) < 5:
                fails.append({"args": c["args"], "error": repr(e)[:200]})
    print(json.dumps({"passed": passed, "total": len(cases), "fails": fails}))

main()
"""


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


def _preexec(mode, timeout, mem_limit_mb):
    """Mode 'full'  : RLIMIT_AS + RLIMIT_CPU + RLIMIT_FSIZE (Colab/Linux normal).
    Mode 'no_as'  : CPU + FSIZE saja (Termux/bionic: RLIMIT_AS kecil membuat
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
        except Exception:
            pass  # platform tanpa resource module: andalkan timeout subprocess
    return _set


_limits_mode = None  # cache hasil probe per proses


def _detect_limits_mode(timeout=30, mem_limit_mb=1024):
    """Probe sekali: subprocess trivial dengan limit penuh. Turun grade bila gagal."""
    global _limits_mode
    if _limits_mode is not None:
        return _limits_mode
    for mode in ("full", "no_as", "none"):
        if mode == "none":
            _limits_mode = "none"
            return _limits_mode
        try:
            proc = subprocess.run(
                [sys.executable, "-c", "pass"],
                capture_output=True, timeout=60,
                preexec_fn=_preexec(mode, timeout, mem_limit_mb))
            if proc.returncode == 0:
                _limits_mode = mode
                return _limits_mode
        except Exception:
            pass
    _limits_mode = "none"
    return _limits_mode


def verify_code(code, func_name, test_cases, timeout=10.0, mem_limit_mb=1024):
    """Jalankan kode against hidden tests. Return dict passed/n_passed/total/error."""
    total = len(test_cases)

    def fail(err, n=0):
        return {"passed": False, "n_passed": n, "total": total, "error": err}

    if not code or not code.strip():
        return fail("kode kosong")
    try:
        compile(code, "<solution>", "exec")
    except SyntaxError as e:
        return fail(f"sintaks: {e}")

    with tempfile.TemporaryDirectory(prefix="verify_") as td:
        sol = os.path.join(td, "solution.py")
        cases = os.path.join(td, "cases.json")
        runner = os.path.join(td, "runner.py")
        with open(sol, "w") as f:
            f.write(code)
        with open(cases, "w") as f:
            json.dump(test_cases, f)
        with open(runner, "w") as f:
            f.write(RUNNER_SRC)
        mode = _detect_limits_mode(timeout, mem_limit_mb)
        try:
            proc = subprocess.run(
                [sys.executable, runner, sol, cases, func_name],
                capture_output=True, text=True, timeout=timeout, cwd=td,
                preexec_fn=_preexec(mode, timeout, mem_limit_mb) if mode != "none" else None,
            )
        except subprocess.TimeoutExpired:
            return fail(f"timeout >{timeout}s")
        except Exception as e:
            return fail(f"spawn: {e!r}")

        out = (proc.stdout or "").strip().splitlines()
        result = None
        for line in reversed(out):
            line = line.strip()
            if line.startswith("{"):
                try:
                    result = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
        if result is None:
            err = (proc.stderr or "").strip().splitlines()
            return fail("runner gagal: " + (err[-1][:200] if err else f"rc={proc.returncode}"))
        n_passed = int(result.get("passed", 0))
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
