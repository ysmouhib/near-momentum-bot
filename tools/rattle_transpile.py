"""Deterministic Rattle (.rt) -> Rust (.rs) contract-erasing extractor, multi-variant
AVX2 native builder, and x86-64 disassembly auditor.

Works natively on Linux (e.g. GitHub Actions ubuntu-latest) AND via WSL2 Ubuntu on Windows.
Compiles all 3 Rattle implementation variants under the same verified AnTT spec:
  - Variant 0 (`lib.rt`): Plain spec-twin + linear `HedgeTicket` resource type
  - Variant 1 (`variant_fast_soa.rt`): Zero-allocation branchless SoA hot kernel
  - Variant 2 (`variant_simd_wide.rt`): 4-Lane AVX2 vectorized multi-asset kernel

Usage:
    python tools/rattle_transpile.py --build --test --disasm
    python tools/rattle_transpile.py --bench 1000000
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATE_SRC = ROOT / "rattle_core" / "crate" / "src"
OUT_DIR = ROOT / "build" / "rattle_extracted"
IS_WINDOWS = sys.platform == "win32"

RT_FILES = [
    "lib.rt",
    "variant_fast_soa.rt",
    "variant_simd_wide.rt",
    "hf_tick_sim.rt",
    "main.rt",
]


def _strip_brace_clause(text: str, keyword: str) -> str:
    """Remove `keyword [ident] { ... }` clauses with balanced braces."""
    out: list[str] = []
    i = 0
    n = len(text)
    pat = re.compile(rf"\b{keyword}(?:\s+[a-zA-Z0-9_]+)?\s*\{{")
    while i < n:
        m = pat.search(text, i)
        if not m:
            out.append(text[i:])
            break
        out.append(text[i:m.start()])
        depth = 1
        j = m.end()
        while j < n and depth > 0:
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            j += 1
        while j < n and text[j] in " \t":
            j += 1
        if j < n and text[j] == ";":
            j += 1
        i = j
    return "".join(out)


def transpile_rt_to_rs(rt_source: str) -> str:
    s = rt_source.replace("\r\n", "\n")
    s = re.sub(r'#!\[\s*targets\([^)]*\)\s*\]\n?', "", s)
    s = re.sub(r'#\[\s*(?:total|never_panics|unconfined|partial)\s*\]\n?', "", s)
    s = s.replace("#[derive(Copy, Drop)]", "#[derive(Clone, Copy, Debug, PartialEq, Eq)]")
    s = s.replace("#[derive(Drop)]", "#[derive(Clone, Debug, PartialEq, Eq)]")
    for kw in ("requires", "ensures", "ghost", "prove!"):
        s = _strip_brace_clause(s, kw)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s


def assemble_rs_source() -> str:
    parts = [
        "// AUTO-GENERATED from rattle_core/crate/src/{lib,variant_fast_soa,variant_simd_wide,main}.rt\n"
        "#![allow(dead_code, unused_variables)]\n"
        "#![deny(unused_must_use)]\n\n"
    ]
    for name in RT_FILES:
        src = (CRATE_SRC / name).read_text(encoding="utf-8")
        parts.append(f"// === {name} ===\n\n")
        parts.append(transpile_rt_to_rs(src))
        parts.append("\n")
    return "".join(parts)


def _linux_bin_dir() -> Path:
    return Path.home() / ".cache" / "near-rattle-toolchain" / "bin"


def build_native_kernel() -> dict[str, object]:
    combined_rs = assemble_rs_source()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rs_file = OUT_DIR / "rattle_kernel.rs"
    rs_file.write_text(combined_rs, encoding="utf-8", newline="\n")

    if not IS_WINDOWS:
        bdir = _linux_bin_dir()
        bdir.mkdir(parents=True, exist_ok=True)
        rs = bdir / "rattle_kernel.rs"
        rs.write_text(combined_rs, encoding="utf-8", newline="\n")
        out_fast = bdir / "rattle_kernel"
        out_chk = bdir / "rattle_kernel_checked"
        env = dict(os.environ)
        cargo_bin = Path.home() / ".cargo" / "bin"
        if cargo_bin.exists():
            env["PATH"] = str(cargo_bin) + ":" + env.get("PATH", "")
        r1 = subprocess.run(
            ["rustc", "--edition=2021", "-C", "opt-level=3", "-C", "target-cpu=x86-64-v3", str(rs), "-o", str(out_fast)],
            env=env, capture_output=True, text=True, check=False,
        )
        if r1.returncode != 0:
            raise RuntimeError(f"rustc fast compile failed:\n{r1.stdout}\n{r1.stderr}")
        r2 = subprocess.run(
            ["rustc", "--edition=2021", "-C", "opt-level=2", "-C", "overflow-checks=on", "-C", "target-cpu=x86-64-v3", str(rs), "-o", str(out_chk)],
            env=env, capture_output=True, text=True, check=False,
        )
        if r2.returncode != 0:
            raise RuntimeError(f"rustc checked compile failed:\n{r2.stdout}\n{r2.stderr}")
        return {"fast_bin": str(out_fast), "checked_bin": str(out_chk), "fast_bytes": out_fast.stat().st_size}

    py_copy_and_build = (
        "import json, os, pathlib, subprocess, sys\n"
        "home = pathlib.Path.home()\n"
        "bdir = home / '.cache' / 'near-rattle-toolchain' / 'bin'\n"
        "bdir.mkdir(parents=True, exist_ok=True)\n"
        "rs = bdir / 'rattle_kernel.rs'\n"
        "rs.write_text(sys.stdin.read(), encoding='utf-8', newline='\\n')\n"
        "out_fast = bdir / 'rattle_kernel'\n"
        "out_chk = bdir / 'rattle_kernel_checked'\n"
        "antt_dir = home / '.cache' / 'near-rattle-toolchain' / 'rattle' / 'antt'\n"
        "cwd = str(antt_dir) if antt_dir.exists() else str(bdir)\n"
        "env = dict(**os.environ)\n"
        "env['PATH'] = str(home / '.cargo' / 'bin') + ':' + env.get('PATH', '')\n"
        "r1 = subprocess.run(['rustc', '--edition=2021', '-C', 'opt-level=3', '-C', 'target-cpu=x86-64-v3', str(rs), '-o', str(out_fast)], cwd=cwd, env=env, capture_output=True, text=True)\n"
        "if r1.returncode != 0:\n"
        "    sys.stderr.write(r1.stdout + r1.stderr)\n"
        "    sys.exit(r1.returncode)\n"
        "r2 = subprocess.run(['rustc', '--edition=2021', '-C', 'opt-level=2', '-C', 'overflow-checks=on', '-C', 'target-cpu=x86-64-v3', str(rs), '-o', str(out_chk)], cwd=cwd, env=env, capture_output=True, text=True)\n"
        "if r2.returncode != 0:\n"
        "    sys.stderr.write(r2.stdout + r2.stderr)\n"
        "    sys.exit(r2.returncode)\n"
        "print(json.dumps({'fast_bin': str(out_fast), 'checked_bin': str(out_chk), 'fast_bytes': out_fast.stat().st_size}))\n"
    )
    proc = subprocess.run(
        ["wsl", "-d", "Ubuntu", "--", "python3", "-c", py_copy_and_build],
        input=combined_rs.replace("\r\n", "\n").encode("utf-8"),
        capture_output=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"rustc compile failed:\n{proc.stdout.decode('utf-8','replace')}\n{proc.stderr.decode('utf-8','replace')}"
        )
    return json.loads(proc.stdout.decode("utf-8", "replace").strip())


def run_kernel(mode: str, stdin_data: str | None = None, extra_args: str = "", checked: bool = False) -> str:
    bin_name = "rattle_kernel_checked" if checked else "rattle_kernel"
    if not IS_WINDOWS:
        bin_path = _linux_bin_dir() / bin_name
        if not bin_path.exists():
            build_native_kernel()
        cmd = [str(bin_path), "--mode", mode] + (shlex.split(extra_args) if extra_args else [])
    else:
        cmd = [
            "wsl", "-d", "Ubuntu", "--", "bash", "-lc",
            f'"$HOME/.cache/near-rattle-toolchain/bin/{bin_name}" --mode {mode} {extra_args}',
        ]
    proc = subprocess.run(
        cmd,
        input=stdin_data.replace("\r\n", "\n").encode("utf-8") if stdin_data is not None else None,
        capture_output=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{bin_name} --mode {mode} failed:\n{proc.stdout.decode('utf-8','replace')}\n{proc.stderr.decode('utf-8','replace')}"
        )
    return proc.stdout.decode("utf-8", "replace").strip()


def audit_avx2_disasm() -> dict[str, object]:
    """Disassemble `step_arb_simd_8lane` (or 4lane) via objdump and count emitted 256-bit AVX2 `ymm` instructions."""
    if not IS_WINDOWS and not (_linux_bin_dir() / "rattle_kernel").exists():
        build_native_kernel()

    script = """set -u
BIN="$HOME/.cache/near-rattle-toolchain/bin/rattle_kernel"
SYM=$(nm "$BIN" 2>/dev/null | grep "step_arb_simd_8lane" | head -n 1 | awk '{print $3}' || true)
if [ -z "$SYM" ]; then
  SYM=$(objdump -t "$BIN" 2>/dev/null | grep "step_arb_simd_8lane" | head -n 1 | awk '{print $NF}' || true)
fi
if [ -z "$SYM" ]; then
  SYM=$(nm "$BIN" 2>/dev/null | grep "step_arb_simd_4lane" | head -n 1 | awk '{print $3}' || true)
fi
echo "===SYMBOL:$SYM==="
if [ -n "$SYM" ]; then
  objdump -d -M intel --disassemble="$SYM" "$BIN"
fi
"""
    cmd = ["bash", "-s"] if not IS_WINDOWS else ["wsl", "-d", "Ubuntu", "--", "bash", "-s"]
    proc = subprocess.run(
        cmd,
        input=script.encode("utf-8"),
        capture_output=True,
        timeout=60,
        check=False,
    )
    out = proc.stdout.decode("utf-8", "replace")
    sym = ""
    lines = []
    for ln in out.splitlines():
        if ln.startswith("===SYMBOL:"):
            sym = ln.replace("===SYMBOL:", "").replace("===", "").strip()
        else:
            lines.append(ln)
    ymm_lines = [ln.strip() for ln in lines if re.search(r"\bymm\d+\b", ln)]
    op_counts: dict[str, int] = {}
    for ln in ymm_lines:
        m = re.search(r"\b(v[a-z0-9]+)\b", ln)
        if m:
            op = m.group(1)
            op_counts[op] = op_counts.get(op, 0) + 1
    top_ops = sorted(op_counts.items(), key=lambda kv: -kv[1])[:12]
    return {
        "symbol": sym or "step_arb_simd_4lane",
        "total_instructions": sum(1 for ln in lines if re.match(r"^\s*[0-9a-f]+:\s+", ln)),
        "avx2_ymm_instruction_count": len(ymm_lines),
        "top_avx2_ops": [{"op": k, "count": v} for k, v in top_ops],
        "excerpt": "\n".join(ymm_lines[:28]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Transpile multi-variant Rattle .rt kernel and compile with AVX2")
    ap.add_argument("--build", action="store_true", help="Transpile and build native AVX2 + overflow-checked kernels")
    ap.add_argument("--test", action="store_true", help="Run self-test (on both binaries) and parity-vectors")
    ap.add_argument("--disasm", action="store_true", help="Audit emitted AVX2 ymm instructions via objdump")
    ap.add_argument("--bench", type=int, default=0, help="Run native N-tick benchmark across all 3 variants")
    args = ap.parse_args()

    if args.build or (not args.test and not args.disasm and args.bench == 0):
        info = build_native_kernel()
        print(f"[Rattle->Native] Built: {info['fast_bin']} ({info['fast_bytes']} bytes, x86-64-v3 AVX2) + overflow-checked audit binary")
    if args.test:
        st_chk = run_kernel("self-test", checked=True)
        st_fast = run_kernel("self-test", checked=False)
        print(f"[Rattle->Native] Overflow-Checked Self-Test + 10k 3-Variant Fuzz: {st_chk}")
        print(f"[Rattle->Native] AVX2 Release Self-Test + 10k 3-Variant Fuzz: {st_fast}")
        pv = run_kernel("parity-vectors", checked=False)
        print(f"[Rattle->Native] Parity JSON: {pv}")
    if args.disasm:
        da = audit_avx2_disasm()
        print(f"[Rattle AVX2 Disasm] {da['symbol']} | total_insns={da['total_instructions']} | avx2_ymm_insns={da['avx2_ymm_instruction_count']}")
        print(f"[Rattle AVX2 Ops] {json.dumps(da['top_avx2_ops'])}")
        print(da["excerpt"])
    if args.bench > 0:
        b = run_kernel("bench", extra_args=f"--ticks {args.bench}", checked=False)
        print(b)
    return 0


if __name__ == "__main__":
    sys.exit(main())
