"""6-Engine Bit-Exact Differential Parity Verification:
  1. Anthropic AnTT Dual-Kernel (`antt check` + `antt-core --kernel both` fast & Aeneas-proved + `antt nf`)
  2. Rattle Variant 0 (Plain Spec-Twin `.rt` compiled with x86-64-v3 AVX2 + overflow-checked audit)
  3. Rattle Variant 1 (Zero-Alloc Branchless SoA `.rt`)
  4. Rattle Variant 2 (4-Lane AVX2 SIMD `.rt`, 80+ ymm instructions audited via objdump)
  5. Python Fixed-Point Reference (`near_rattle.kernel_py`)
  6. Browser / Node.js V8 BigInt ES-Module (`web/engine.js`)

Runs live `antt` + `antt-core --kernel both` whenever the compiled Anthropic AnTT toolchain is
available locally, and falls back to the machine-generated `reports/antt_dual_kernel_golden.json`
on lightweight CI runners while STILL compiling & verifying live AVX2 Rattle (`rustc`), Python,
and Node.js V8 across all 22 vectors, batch traces, 20k-tick checksums, and AVX2 disassembly.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from near_rattle import kernel_py

ROOT = Path(__file__).resolve().parent.parent
NODE_EXE = Path(shutil.which("node") or (Path.home() / "node-install" / "extracted" / "node-v26.13.1-win-x64" / "node.exe"))
GOLDEN_ANTT = ROOT / "reports" / "antt_dual_kernel_golden.json"


def _get_antt_check_dual_and_vectors() -> tuple[dict, dict, dict]:
    sys.path.insert(0, str(ROOT / "tools"))
    import run_antt

    if run_antt.has_antt_toolchain():
        proc = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "run_antt.py"), "--check", "--dual-kernel", "--vectors", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=240,
            check=True,
        )
        payload = json.loads(proc.stdout)
        return payload["check"], payload["dual_kernel"], payload["vectors"]

    assert GOLDEN_ANTT.exists(), f"Missing golden AnTT artifact: {GOLDEN_ANTT}"
    payload = json.loads(GOLDEN_ANTT.read_text(encoding="utf-8"))
    return payload["check"], payload["dual_kernel"], payload["vectors"]


def _get_rattle_native_vectors() -> dict:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "rattle_transpile.py"), "--build", "--test"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=True,
    )
    for line in proc.stdout.splitlines():
        if "Parity JSON:" in line:
            return json.loads(line.split("Parity JSON:", 1)[1].strip())
    raise AssertionError(f"Parity JSON missing from rattle_kernel output:\n{proc.stdout}")


def _get_js_vectors() -> dict:
    engine_url = (ROOT / "web" / "engine.js").resolve().as_uri()
    script = f'import {{ computeParityVectors }} from "{engine_url}"; console.log(JSON.stringify(computeParityVectors()));'
    proc = subprocess.run(
        [str(NODE_EXE), "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_six_engine_bit_exact_parity_and_dual_kernel():
    chk, dual, antt_vecs = _get_antt_check_dual_and_vectors()
    assert chk["ok"] is True, f"AnTT check failed: {chk}"
    assert chk["holes"] == 0
    assert chk["axioms"] == 0
    assert chk["theorem_count"] == 88
    assert dual["ok"] is True, f"antt-core --kernel both failed: {dual}"
    assert dual["oantt_modules"] >= 115

    rattle_vecs = _get_rattle_native_vectors()
    py_vecs = kernel_py.compute_parity_vectors()
    js_vecs = _get_js_vectors()

    assert len(antt_vecs) == 34
    assert antt_vecs == rattle_vecs, f"AnTT != Rattle Native:\n{antt_vecs}\nvs\n{rattle_vecs}"
    assert py_vecs == rattle_vecs, f"Python != Rattle Native:\n{py_vecs}\nvs\n{rattle_vecs}"
    assert js_vecs == py_vecs, f"Browser JS != Python:\n{js_vecs}\nvs\n{py_vecs}"


def test_native_rattle_batch_csv_matches_python():
    ocfg = kernel_py.OverlayCfg()
    ecfg = kernel_py.ExecCfg()
    bars = [
        kernel_py.SimBar(1, 5500, 350, 3200, 8, 17, 10090, 9999, True),
        kernel_py.SimBar(1, 5800, 400, 4100, 8, 17, 9920, 10000, True),
        kernel_py.SimBar(2, 9000, 300, 8200, 9, 21, 9000, 10000, True),
        kernel_py.SimBar(2, 4000, 300, 2000, 8, 16, 10150, 10002, True),
    ]
    st0 = kernel_py.SimState(
        equity=kernel_py.EQ_SCALE,
        weight_bps=0,
        overlay=kernel_py.OverlaySt(mode=kernel_py.Mode.ARMED, hwm=kernel_py.EQ_SCALE, day_id=1, day_start_eq=kernel_py.EQ_SCALE),
        overlay_enabled=True,
    )
    assert kernel_py.run_native_rattle_batch(ocfg, ecfg, True, bars) == kernel_py.run_trace(ocfg, ecfg, st0, bars)


def test_native_rattle_arb_batch_and_5runtime_checksum_parity():
    acfg = kernel_py.ArbCfg()
    arb_bars = [
        kernel_py.ArbBar(36, 8, 4, 12, 3, 8, 4000, 10008, 10000, 10004, 10150),
        kernel_py.ArbBar(28, 8, 4, 12, 3, 8, 3000, 10005, 10002, 10003, 10080),
        kernel_py.ArbBar(12, 8, 4, 12, 3, 8, 7800, 9992, 10000, 9965, 10220),
        kernel_py.ArbBar(45, 8, 4, 12, 3, 8, 3500, 10004, 10001, 10005, 18600),
    ]
    ast0 = kernel_py.ArbState(equity=kernel_py.EQ_SCALE, weight_bps=0, perp_margin_bps=5000)
    assert kernel_py.run_native_rattle_arb_batch(acfg, 5000, arb_bars) == kernel_py.run_arb_trace(acfg, ast0, arb_bars)

    sys.path.insert(0, str(ROOT / "tools"))
    import rattle_transpile

    native = json.loads(rattle_transpile.run_kernel("bench", extra_args="--ticks 20000", checked=False))
    py_res = kernel_py.bench_arb_ticks(20_000)
    engine_url = (ROOT / "web" / "engine.js").resolve().as_uri()
    js_proc = subprocess.run(
        [str(NODE_EXE), "--input-type=module", "-e", f'import {{ benchArbTicks }} from "{engine_url}"; console.log(JSON.stringify(benchArbTicks(20000)));'],
        capture_output=True, text=True, encoding="utf-8", timeout=30, check=True,
    )
    js_res = json.loads(js_proc.stdout.strip())
    assert native["avx2_enabled"] is True
    assert len(native["variants"]) == 4
    assert py_res["checksum"] == native["checksum"] == js_res["checksum"]

    dis = rattle_transpile.audit_avx2_disasm()
    assert dis["avx2_ymm_instruction_count"] >= 120


def test_crate_specs_bridge_and_rattle_formal_grammar():
    sys.path.insert(0, str(ROOT / "tools"))
    import run_antt

    # Pure-Python contract symbol coverage check runs on EVERY OS / CI runner
    static_bridge = run_antt.verify_specs_bridge(run_antt_check=False)
    assert static_bridge["ok"] is True, f"Missing crate/specs/Lib.antt contracts: {static_bridge}"
    assert static_bridge["referenced_count"] >= 61
    assert static_bridge["missing_symbols"] == []

    if run_antt.has_antt_toolchain() and run_antt.has_rattle_reference():
        specs_bridge = run_antt.verify_specs_bridge(run_antt_check=True)
        rattle_syntax = run_antt.run_rattle_syntax_audit()
    else:
        assert GOLDEN_ANTT.exists(), f"Missing golden AnTT artifact: {GOLDEN_ANTT}"
        payload = json.loads(GOLDEN_ANTT.read_text(encoding="utf-8"))
        specs_bridge = payload["specs_bridge"]
        rattle_syntax = payload["rattle_syntax"]

    assert specs_bridge["ok"] is True, f"Crate specs bridge AnTT check failed: {specs_bridge}"
    assert specs_bridge["referenced_count"] >= 61
    assert specs_bridge["missing_symbols"] == []
    assert rattle_syntax["ok"] is True, f"RattleStage0 formal grammar check failed: {rattle_syntax}"
    assert rattle_syntax["files_checked"] == 5
    assert rattle_syntax["total_ast_items"] >= 119
    assert rattle_syntax["negative_control_rejected"] is True
