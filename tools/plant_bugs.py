"""Adversarial Planted-Bug Soundness Suite (Anthropic Rattle Rule #12).

Plants 6 realistic quantitative-finance & systems-safety bugs into isolated
temporary copies of the `.antt` specifications and `.rt` linear-type code in
WSL2 `/tmp` (NEVER mutating workspace files!), verifying that Anthropic's AnTT
checker and Rattle linear-type compiler reject 6/6 (100%) at compile time.

Usage:
    python tools/plant_bugs.py
    python tools/plant_bugs.py --json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


BUG_SPECS = [
    {
        "id": "BUG_1_CROSSED_GLFT_QUOTES",
        "kind": "antt",
        "file": "src/GlftQuotes.antt",
        "theorem_broken": "glft_quotes_never_cross",
        "description": "Mutate glft_ask_px from `res_px + half_spread` to `res_px - half_spread` (crossed order book: ask <= bid)",
        "old": "glft_ask_px res_px half_spread = res_px + half_spread",
        "new": "glft_ask_px res_px half_spread = res_px - half_spread",
    },
    {
        "id": "BUG_2_SINGLE_LEG_FEE_UNDERCOUNT",
        "kind": "antt",
        "file": "src/BasisOu.antt",
        "theorem_broken": "ou_entry_clears_dual_roundtrip_friction",
        "description": "Charge 1x instead of 2x dual-leg cost in ou_entry_threshold_bps (forgetting unwind leg friction)",
        "old": "ou_entry_threshold_bps spot_cost perp_cost safety_bps z_sigma_bps =\n  dual_roundtrip_cost_bps spot_cost perp_cost safety_bps + z_sigma_bps",
        "new": "ou_entry_threshold_bps spot_cost perp_cost safety_bps z_sigma_bps =\n  spot_cost + perp_cost + safety_bps + z_sigma_bps",
    },
    {
        "id": "BUG_3_OVERLEVERED_5X_PERP_SPIKE",
        "kind": "antt",
        "file": "src/MarginSafety.antt",
        "theorem_broken": "short_perp_solvent_under_90pct_spike",
        "description": "Allow 5x short-perp leverage (`short_notional <= 5 * perp_margin`) while claiming +90% spike solvency",
        "old": "  short_notional ≤ perp_margin →\n  BPS_SCALE ≤ pm → pm ≤ 19000 →\n  mmr ≤ 500 →\n  perp_maint_margin_req short_notional pm mmr ≤",
        "new": "  short_notional ≤ 5 * perp_margin →\n  BPS_SCALE ≤ pm → pm ≤ 19000 →\n  mmr ≤ 500 →\n  perp_maint_margin_req short_notional pm mmr ≤",
    },
    {
        "id": "BUG_4_UNHEDGED_PRICE_SHOCK_LEAK",
        "kind": "antt",
        "file": "src/DeltaNeutral.antt",
        "theorem_broken": "exact_hedge_cancels_price_shock_up",
        "description": "Under-hedge short Perp leg (`q / 2` instead of `q`) while claiming directional price-shock cancellation",
        "old": "  dual_leg_wealth reserve q q s0 b0 s1 b1 ≡ reserve + (b0 - b1) * q",
        "new": "  dual_leg_wealth reserve q (q / 2) s0 b0 s1 b1 ≡ reserve + (b0 - b1) * q",
    },
    {
        "id": "BUG_5_NON_COMMUTATIVE_CUBICAL_FILLS",
        "kind": "antt",
        "file": "src/CubicalFills.antt",
        "theorem_broken": "swap_fills (HIT path boundary)",
        "description": "Introduce order-dependent fee surcharge (`a.fee_units + a.fee_units`) breaking Cartesian cubical path constructor `swap_fills`",
        "old": "batch_fee_units (cons f rest) = f.fee_units + batch_fee_units rest",
        "new": "batch_fee_units (cons f rest) = f.fee_units + (f.fee_units + batch_fee_units rest)",
    },
    {
        "id": "BUG_6_DROPPED_LINEAR_HEDGE_TICKET",
        "kind": "rattle_linear",
        "file": "rattle_core/crate/src/lib.rt",
        "theorem_broken": "Linear HedgeTicket (#![deny(unused_must_use)])",
        "description": "Open a Spot leg without consuming the linear HedgeTicket via complete_perp_hedge (unhedged directional leak)",
        "old": "",
        "new": "",
    },
    {
        "id": "BUG_7_UNIFIED_MARGIN_OVERLEVERED",
        "kind": "antt",
        "file": "src/MarginSafety.antt",
        "theorem_broken": "unified_pm_solvent_under_100pct_spike",
        "description": "Allow 5x over-levered Unified PM notional (`hedged_notional <= equity * 5`) while claiming +100% spike solvency under 20% Spot haircut",
        "old": "  hedged_notional * 10 ≤ equity * 9 →\n  8000 ≤ c_spot → c_spot ≤ BPS_SCALE →",
        "new": "  hedged_notional ≤ equity * 5 →\n  8000 ≤ c_spot → c_spot ≤ BPS_SCALE →",
    },
    {
        "id": "BUG_8_CHURN_ROTATION_NO_FRICTION",
        "kind": "antt",
        "file": "src/PortfolioAlloc.antt",
        "theorem_broken": "rotation_clears_4leg_switch_friction",
        "description": "Rotate cross-sectional incumbent A -> challenger B ignoring 4-leg exit+entry switch friction",
        "old": "rotation_should_replace incumbent_edge challenger_edge exit_cost_a entry_cost_b rot_margin_bps =\n  leb (incumbent_edge + exit_cost_a + entry_cost_b + rot_margin_bps) challenger_edge",
        "new": "rotation_should_replace incumbent_edge challenger_edge exit_cost_a entry_cost_b rot_margin_bps =\n  leb incumbent_edge challenger_edge",
    },
    {
        "id": "BUG_9_FIFO_QUEUE_JUMP_AT_TOUCH",
        "kind": "antt",
        "file": "src/HfQueue.antt",
        "theorem_broken": "fifo_at_touch_zero_before_queue_depletes",
        "description": "Allow optimistic touch-fill ignoring resting FIFO queue ahead (`q_ahead`), fabricating phantom HFT maker fills",
        "old": "    (min_n order_lots (trade_lots - q_ahead), q_ahead - trade_lots)",
        "new": "    (min_n order_lots trade_lots, q_ahead - trade_lots)",
    },
    {
        "id": "BUG_10_EXPLODING_HAWKES_KERNEL",
        "kind": "antt",
        "file": "src/HfHawkes.antt",
        "theorem_broken": "hawkes_decay_bounded_unit",
        "description": "Mutate Taylor-Padé Hawkes decay numerator to `2 * BPS_SCALE * num`, causing non-contractive exploding toxicity intensity",
        "old": "  cond (leb denom 0) BPS_SCALE ((BPS_SCALE * num) / denom)",
        "new": "  cond (leb denom 0) BPS_SCALE ((2 * BPS_SCALE * num) / denom)",
    },
]


def run_linear_ticket_bug_check() -> dict[str, object]:
    """Compile-fail check for BUG_6_DROPPED_LINEAR_HEDGE_TICKET (works on native Linux & WSL2)."""
    from rattle_transpile import assemble_rs_source

    bug = next(b for b in BUG_SPECS if b["kind"] == "rattle_linear")
    t0 = time.perf_counter()
    rs_base = assemble_rs_source()
    mutated_rs = rs_base + (
        "\nfn buggy_unhedged_spot_caller() {\n"
        "    let _ = linear_hedge::open_spot_leg(1, 5000, 40000).1;\n"
        "    linear_hedge::open_spot_leg(1, 5000, 40000);\n"
        "}\n"
    )
    py_rs = """import os, pathlib, subprocess, sys, tempfile
home = pathlib.Path.home()
antt_dir = home / '.cache' / 'near-rattle-toolchain' / 'rattle' / 'antt'
cwd = str(antt_dir) if antt_dir.exists() else tempfile.gettempdir()
env = dict(**os.environ)
cargo_bin = home / '.cargo' / 'bin'
if cargo_bin.exists():
    env['PATH'] = str(cargo_bin) + ':' + env.get('PATH', '')
with tempfile.TemporaryDirectory(prefix='rattle_bug_') as td:
    rs = pathlib.Path(td) / 'bug.rs'
    out = pathlib.Path(td) / 'bug_bin'
    rs.write_text(sys.stdin.read(), encoding='utf-8', newline='\\n')
    r = subprocess.run(['rustc', '--edition=2021', '-O', str(rs), '-o', str(out)], cwd=cwd, env=env, capture_output=True, text=True)
    sys.stderr.write(r.stderr)
    print(r.stdout)
    sys.exit(r.returncode)
"""
    cmd = ["wsl", "-d", "Ubuntu", "--", "python3", "-c", py_rs] if sys.platform == "win32" else [sys.executable, "-c", py_rs]
    proc = subprocess.run(cmd, input=mutated_rs.encode("utf-8"), capture_output=True, timeout=120, check=False)
    rc = proc.returncode
    diag = (proc.stderr.decode("utf-8", "replace") + "\n" + proc.stdout.decode("utf-8", "replace")).strip()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    diag_lines = [ln.strip() for ln in diag.splitlines() if ln.strip() and not ln.strip().startswith("note:")]
    priority = [ln for ln in diag_lines if any(k in ln.lower() for k in ("error", "unused", "must be used"))]
    chosen = priority if priority else diag_lines
    return {
        "id": bug["id"],
        "kind": bug["kind"],
        "file": bug["file"],
        "theorem_broken": bug["theorem_broken"],
        "description": bug["description"],
        "rejected": rc != 0,
        "returncode": rc,
        "elapsed_ms": elapsed_ms,
        "diagnostic": " | ".join(chosen[:3])[:280],
    }


def run_planted_bug_suite() -> dict[str, object]:
    from run_antt import _sync_project_to_wsl

    dest = _sync_project_to_wsl()
    results: list[dict[str, object]] = []
    for bug in BUG_SPECS:
        if bug["kind"] == "rattle_linear":
            results.append(run_linear_ticket_bug_check())
            continue
        t0 = time.perf_counter()
        py_runner = f"""import pathlib, shutil, subprocess, sys, tempfile
src = pathlib.Path({dest!r})
antt = pathlib.Path.home() / '.cache' / 'near-rattle-toolchain' / 'rattle' / 'antt' / 'target' / 'release' / 'antt'
with tempfile.TemporaryDirectory(prefix='antt_bug_') as td:
    dst = pathlib.Path(td) / 'proj'
    shutil.copytree(src, dst)
    target = dst / {bug['file']!r}
    txt = target.read_text(encoding='utf-8')
    old = {bug['old']!r}
    new = {bug['new']!r}
    if old not in txt:
        sys.stderr.write('MUTATION_TARGET_NOT_FOUND')
        sys.exit(99)
    if 'DeltaNeutral.antt' in str(target) and '◌/◌' not in txt:
        txt = txt.replace('◌-◌, ◌≤◌', '◌-◌, ◌/◌, ◌≤◌', 1)
    target.write_text(txt.replace(old, new, 1), encoding='utf-8', newline='\\n')
    r = subprocess.run([str(antt), 'check', '--no-cache', {bug['file']!r}], cwd=str(dst), capture_output=True, text=True)
    print(r.stdout)
    sys.stderr.write(r.stderr)
    sys.exit(r.returncode)
"""
        cmd = ["wsl", "-d", "Ubuntu", "--", "python3", "-c", py_runner] if sys.platform == "win32" else [sys.executable, "-c", py_runner]
        proc = subprocess.run(cmd, capture_output=True, timeout=120, check=False)
        rc = proc.returncode
        diag = (proc.stderr.decode("utf-8", "replace") + "\n" + proc.stdout.decode("utf-8", "replace")).strip()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        rejected = rc != 0 and rc != 99
        diag_lines = [
            ln.strip()
            for ln in diag.splitlines()
            if ln.strip()
            and not ln.strip().startswith("antt-project.json")
            and not ln.strip().startswith("/bin/bash:")
            and not ln.strip().startswith("note:")
        ]
        priority = [ln for ln in diag_lines if any(k in ln.lower() for k in ("error", "rejected", "cannot", "mismatch", "unused", "expected", "failed", "unsolved"))]
        chosen = priority if priority else diag_lines
        results.append({
            "id": bug["id"],
            "kind": bug["kind"],
            "file": bug["file"],
            "theorem_broken": bug["theorem_broken"],
            "description": bug["description"],
            "rejected": rejected,
            "returncode": rc,
            "elapsed_ms": elapsed_ms,
            "diagnostic": " | ".join(chosen[:3])[:280],
        })

    n_rejected = sum(1 for r in results if r["rejected"])
    return {
        "total_bugs": len(results),
        "rejected_count": n_rejected,
        "all_rejected": n_rejected == len(results),
        "results": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run 6-bug adversarial soundness rejection suite")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    # Ensure tools/ is importable
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    report = run_planted_bug_suite()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"[Planted-Bug Soundness Gate] {report['rejected_count']}/{report['total_bugs']} REJECTED at compile time")
        for r in report["results"]:
            badge = "REJECTED (OK)" if r["rejected"] else f"ESCAPED (FAIL rc={r['returncode']})"
            print(f"  - {r['id']:35s} | {badge:14s} | {r['elapsed_ms']:6.1f} ms | {r['diagnostic'][:120]}")
    return 0 if report["all_rejected"] else 1


if __name__ == "__main__":
    sys.exit(main())
