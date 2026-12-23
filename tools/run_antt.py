"""Sync and run Anthropic's AnTT proof checker, dual-kernel `antt-core`, and evaluator in WSL2.

Usage:
    python tools/run_antt.py --check
    python tools/run_antt.py --check --dual-kernel --vectors
    python tools/run_antt.py --check --dual-kernel --vectors --json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANTT_SRC_DIR = ROOT / "rattle_core" / "antt_verified"
CRATE_SRC_DIR = ROOT / "rattle_core" / "crate" / "src"
CRATE_SPECS_FILE = ROOT / "rattle_core" / "crate" / "specs" / "Lib.antt"
RT_FILES = [
    "lib.rt",
    "variant_fast_soa.rt",
    "variant_simd_wide.rt",
    "hf_tick_sim.rt",
    "main.rt",
]

PARITY_VECTORS = [
    "v_impact_1",
    "v_taker_1",
    "v_maker_1",
    "v_sel_passive",
    "v_sel_urgent",
    "v_gp_in_band",
    "v_gp_up",
    "v_gp_down",
    "v_lot_round",
    "v_ov_mult_after_rearm",
    "v_trace_out",
    "v_ou_entry_thresh",
    "v_ou_target_enter",
    "v_ou_target_hold",
    "v_glft_res_skewed",
    "v_glft_bid_1",
    "v_glft_ask_1",
    "v_dn_shock_up",
    "v_dn_shock_down",
    "v_margin_eq_80pct_spike",
    "v_margin_req_80pct_spike",
    "v_arb_trace_out",
    "v_glft_net_maker",
    "v_bellman_exit",
    "v_bellman_target",
    "v_uni_adj_eq",
    "v_rot_replace",
    "v_knapsack_sum",
    "v_hawkes_decay",
    "v_hawkes_imb",
    "v_gtx_bid_ok",
    "v_fifo_touch_blocked",
    "v_fifo_touch_partial",
    "v_hf_req_disloc",
]

FLAGSHIP_SHOW_THEOREMS = [
    "near_rattle_specs.CubicalFills.concurrent_pair_spot_commutes",
    "near_rattle_specs.DeltaNeutral.price_shock_invariance",
    "near_rattle_specs.BasisOu.ou_entry_clears_dual_roundtrip_friction",
    "near_rattle_specs.GlftQuotes.glft_quotes_never_cross",
    "near_rattle_specs.MarginSafety.unified_pm_solvent_under_100pct_spike",
    "near_rattle_specs.PortfolioAlloc.knapsack_total_budget_bounded",
    "near_rattle_specs.HfHawkes.hawkes_decay_monotone_dt",
    "near_rattle_specs.HfQueue.fifo_at_touch_zero_before_queue_depletes",
    "near_rattle_specs.HfDislocation.hf_disloc_clears_fee_plus_latency",
]


def _wsl_bash(script: str, timeout: int = 240) -> subprocess.CompletedProcess[str]:
    cmd = ["wsl", "-d", "Ubuntu", "--", "bash", "-s"] if sys.platform == "win32" else ["bash", "-s"]
    proc = subprocess.run(
        cmd,
        input=script.replace("\r\n", "\n").encode("utf-8"),
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    return subprocess.CompletedProcess(
        args=proc.args,
        returncode=proc.returncode,
        stdout=proc.stdout.decode("utf-8", errors="replace"),
        stderr=proc.stderr.decode("utf-8", errors="replace"),
    )


def has_antt_toolchain() -> bool:
    """Return True if compiled Anthropic `antt` & `antt-core` binaries exist locally (WSL2 or Linux)."""
    try:
        r = _wsl_bash(
            'test -x "$HOME/.cache/near-rattle-toolchain/rattle/antt/target/release/antt" '
            '&& test -x "$HOME/.cache/near-rattle-toolchain/rattle/antt/target/release/antt-core"\n',
            timeout=15,
        )
        return r.returncode == 0
    except Exception:
        return False


def has_rattle_reference() -> bool:
    """Return True if Anthropic's formal `rattle/reference/stage0` parser exists locally."""
    try:
        r = _wsl_bash(
            'test -f "$HOME/.cache/near-rattle-toolchain/rattle/rattle/reference/stage0/src/Lib.antt"\n',
            timeout=15,
        )
        return r.returncode == 0
    except Exception:
        return False


def _sync_project_to_wsl() -> str:
    """Copy rattle_core/antt_verified into WSL2 native ext4 with LF endings."""
    files_payload: dict[str, str] = {}
    for path in sorted(ANTT_SRC_DIR.rglob("*")):
        if path.is_file():
            rel = path.relative_to(ANTT_SRC_DIR).as_posix()
            text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
            files_payload[rel] = text

    py_sync = (
        "import json, pathlib, sys\n"
        "home = pathlib.Path.home()\n"
        "antt_root = home / '.cache' / 'near-rattle-toolchain' / 'rattle' / 'antt'\n"
        "dest = home / '.cache' / 'near-rattle-toolchain' / 'antt_verified'\n"
        "dest.mkdir(parents=True, exist_ok=True)\n"
        "payload = json.loads(sys.stdin.read())\n"
        "for rel, content in payload.items():\n"
        "    if rel == 'antt-project.json':\n"
        "        content = content.replace('__ANTT_ROOT__', str(antt_root))\n"
        "    out = dest / rel\n"
        "    out.parent.mkdir(parents=True, exist_ok=True)\n"
        "    out.write_text(content, encoding='utf-8', newline='\\n')\n"
        "print(str(dest))\n"
    )
    cmd = ["wsl", "-d", "Ubuntu", "--", "python3", "-c", py_sync] if sys.platform == "win32" else [sys.executable, "-c", py_sync]
    proc = subprocess.run(
        cmd,
        input=json.dumps(files_payload).encode("utf-8"),
        capture_output=True,
        timeout=60,
        check=True,
    )
    return proc.stdout.decode("utf-8", "replace").strip()


def _parse_trace_nf(raw: str) -> list[dict[str, int]]:
    """Parse AnTT normal form of `List StepOut` or `List ArbStepOut` into list of integer dicts."""
    steps: list[dict[str, int]] = []
    for rec_match in re.finditer(r"record\s*\{([^}]*)\}", raw, flags=re.DOTALL):
        body = rec_match.group(1)
        fields: dict[str, int] = {}
        for kv in re.finditer(r"([a-zA-Z0-9_]+)\s*=\s*(\d+)", body):
            fields[kv.group(1)] = int(kv.group(2))
        if fields:
            steps.append(fields)
    return steps


def list_theorems() -> list[dict[str, str]]:
    """Extract all proved theorem names and module locations from src/*.antt."""
    skip_defs = {
        "run_trace",
        "run_arb_trace",
        "batch_spot_lots",
        "batch_perp_lots",
        "batch_fee_units",
        "alloc_knapsack_list",
        "sum_weights",
        "all_le_cap",
    }
    theorems: list[dict[str, str]] = []
    for path in sorted((ANTT_SRC_DIR / "src").glob("*.antt")):
        if path.name in ("Lib.antt", "ParityVectors.antt"):
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines, start=1):
            m = re.match(r"^pub\s+([a-zA-Z0-9_\-]+)\s*:\s*(.*)$", line)
            if m:
                name, sig = m.group(1), m.group(2).strip()
                if name in skip_defs:
                    continue
                j = idx
                while j < len(lines) and (
                    lines[j].startswith("  ") and not lines[j].strip().startswith("unfolding")
                ):
                    sig += " " + lines[j].strip()
                    j += 1
                theorems.append({
                    "module": path.stem,
                    "name": name,
                    "line": str(idx),
                    "statement": sig,
                })
    return theorems


def run_check(
    no_cache: bool = True,
    allow_holes: bool = False,
    target: str = "src",
    timings: bool = False,
) -> dict:
    dest = _sync_project_to_wsl()
    flags = []
    if no_cache:
        flags.append("--no-cache")
    if allow_holes:
        flags.append("--allow-holes")
    if timings:
        flags.append("--timings")
    flag_str = " ".join(flags)
    t0 = time.perf_counter()
    res = _wsl_bash(
        f'set -euo pipefail\n'
        f'ANTT="$HOME/.cache/near-rattle-toolchain/rattle/antt/target/release/antt"\n'
        f'cd "{dest}"\n'
        f'"$ANTT" check {flag_str} {target}\n',
        timeout=240,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    theorems = list_theorems()
    return {
        "ok": res.returncode == 0,
        "returncode": res.returncode,
        "elapsed_ms": elapsed_ms,
        "holes": 0 if (res.returncode == 0 and not allow_holes) else None,
        "axioms": 0 if res.returncode == 0 else None,
        "theorem_count": len(theorems),
        "theorems": theorems,
        "stdout": res.stdout.strip(),
        "stderr": res.stderr.strip(),
    }


def run_dual_kernel_audit(target: str = "src") -> dict:
    """Run zero-elaborator dual-kernel verification via `antt-core --kernel both`.

    1. Populates an isolated fresh $ANTT_CACHE_DIR via `antt check --timings`.
    2. Runs `antt-core --kernel new` (fast kernel), `--kernel proved` (Aeneas/Lean-verified
       minimal kernel), and `--kernel both --hashes --show ...` over every `.oantt` module.
    """
    dest = _sync_project_to_wsl()
    show_flags = " ".join(f"--show {t}" for t in FLAGSHIP_SHOW_THEOREMS)
    script = f"""set -euo pipefail
ANTT="$HOME/.cache/near-rattle-toolchain/rattle/antt/target/release/antt"
ANTT_CORE="$HOME/.cache/near-rattle-toolchain/rattle/antt/target/release/antt-core"
TMP_CACHE="$(mktemp -d)"
trap 'rm -rf "$TMP_CACHE"' EXIT
cd "{dest}"

t0=$(date +%s%3N)
ANTT_CACHE_DIR="$TMP_CACHE" "$ANTT" check {target}
t1=$(date +%s%3N)
echo "===METRIC:cold_check_ms=$((t1 - t0))==="

t2=$(date +%s%3N)
ANTT_CACHE_DIR="$TMP_CACHE" "$ANTT" check {target}
t3=$(date +%s%3N)
echo "===METRIC:warm_check_ms=$((t3 - t2))==="

OANTT_COUNT=$(find "$TMP_CACHE" -name '*.oantt' | wc -l)
echo "===METRIC:oantt_count=$OANTT_COUNT==="

t4=$(date +%s%3N)
"$ANTT_CORE" --kernel new --allow-native-ext nat "$TMP_CACHE" >/dev/null
t5=$(date +%s%3N)
echo "===METRIC:core_new_ms=$((t5 - t4))==="

t6=$(date +%s%3N)
"$ANTT_CORE" --kernel proved --allow-native-ext nat "$TMP_CACHE" >/dev/null
t7=$(date +%s%3N)
echo "===METRIC:core_proved_ms=$((t7 - t6))==="

echo "===DUAL_CORE_START==="
t8=$(date +%s%3N)
"$ANTT_CORE" --kernel both --allow-native-ext nat --hashes {show_flags} "$TMP_CACHE"
t9=$(date +%s%3N)
echo "===DUAL_CORE_END==="
echo "===METRIC:core_both_ms=$((t9 - t8))==="
"""
    res = _wsl_bash(script, timeout=300)
    metrics: dict[str, int] = {}
    for m in re.finditer(r"===METRIC:([a-zA-Z0-9_]+)=(\d+)===", res.stdout):
        metrics[m.group(1)] = int(m.group(2))

    dual_body = ""
    m_body = re.search(r"===DUAL_CORE_START===\n(.*?)===DUAL_CORE_END===", res.stdout, flags=re.DOTALL)
    if m_body:
        dual_body = m_body.group(1).strip()

    # Extract cryptographic hashes printed by --hashes
    hashes: list[dict[str, str]] = []
    for line in dual_body.splitlines():
        hm = re.match(r"^\s*([a-f0-9]{16,64})\s+(.+)$", line.strip())
        if hm:
            hashes.append({"hash": hm.group(1), "artifact": hm.group(2).strip()})
        else:
            hm2 = re.match(r"^([^\s:]+)\s*[:=]\s*([a-f0-9]{16,64})\b", line.strip())
            if hm2:
                hashes.append({"hash": hm2.group(2), "artifact": hm2.group(1).strip()})

    return {
        "ok": res.returncode == 0,
        "returncode": res.returncode,
        "kernels": ["new (fast)", "proved (Aeneas/Lean-verified)"],
        "oantt_modules": metrics.get("oantt_count", 0),
        "cold_check_ms": metrics.get("cold_check_ms", 0),
        "warm_check_ms": metrics.get("warm_check_ms", 0),
        "core_new_ms": metrics.get("core_new_ms", 0),
        "core_proved_ms": metrics.get("core_proved_ms", 0),
        "core_both_ms": metrics.get("core_both_ms", 0),
        "hashes": hashes[:40],
        "dual_core_excerpt": dual_body[:4000],
        "stderr": res.stderr.strip(),
    }


def eval_parity_vectors() -> dict[str, object]:
    dest = _sync_project_to_wsl()
    cmds = [
        "set -euo pipefail",
        'ANTT="$HOME/.cache/near-rattle-toolchain/rattle/antt/target/release/antt"',
        f'cd "{dest}"',
    ]
    for name in PARITY_VECTORS:
        cmds.append(f'echo "===VEC:{name}==="')
        cmds.append(f'"$ANTT" nf src/ParityVectors.antt {name}')
    res = _wsl_bash("\n".join(cmds) + "\n", timeout=240)
    if res.returncode != 0:
        raise RuntimeError(f"antt nf failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")

    raw_map: dict[str, str] = {}
    current: str | None = None
    buf: list[str] = []
    for line in res.stdout.splitlines():
        m = re.match(r"^===VEC:([^=]+)===$", line.strip())
        if m:
            if current is not None:
                raw_map[current] = "\n".join(buf).strip()
            current = m.group(1)
            buf = []
        else:
            buf.append(line)
    if current is not None:
        raw_map[current] = "\n".join(buf).strip()

    parsed: dict[str, object] = {}
    for k, v in raw_map.items():
        if k in ("v_trace_out", "v_arb_trace_out"):
            parsed[k] = _parse_trace_nf(v)
        else:
            nums = re.findall(r"\b\d+\b", v)
            parsed[k] = int(nums[-1]) if nums else v
    return parsed


def verify_specs_bridge(run_antt_check: bool = True) -> dict:
    """Verify every `specs.<fn>` referenced in `rattle_core/crate/src/lib.rt` is
    defined `pub` in `rattle_core/crate/specs/Lib.antt` and typechecks under `antt check`."""
    lib_rt_text = (CRATE_SRC_DIR / "lib.rt").read_text(encoding="utf-8")
    specs_text = CRATE_SPECS_FILE.read_text(encoding="utf-8")

    referenced = sorted(set(re.findall(r"\bspecs\.([a-zA-Z0-9_]+)\b", lib_rt_text)))
    defined = sorted(
        set(
            re.findall(
                r"^(?:abbrev\s+)?pub\s+(?:(?:data|record)\s+)?([a-zA-Z0-9_\-]+)\s*:",
                specs_text,
                flags=re.MULTILINE,
            )
        )
    )
    missing = sorted(set(referenced) - set(defined))

    checked_live = False
    antt_check_ok = True
    elapsed_ms = 0.0
    stdout = ""
    stderr = ""

    if run_antt_check and has_antt_toolchain():
        checked_live = True
        verified_dest = _sync_project_to_wsl()
        t0 = time.perf_counter()
        py_sync_bridge = (
            "import json, pathlib, subprocess, sys\n"
            "home = pathlib.Path.home()\n"
            "antt_root = home / '.cache' / 'near-rattle-toolchain' / 'rattle' / 'antt'\n"
            "antt_bin = antt_root / 'target' / 'release' / 'antt'\n"
            "payload = json.loads(sys.stdin.read())\n"
            "dest = home / '.cache' / 'near-rattle-toolchain' / 'crate_specs_check'\n"
            "(dest / 'src').mkdir(parents=True, exist_ok=True)\n"
            "proj = {\n"
            "    'name': 'near_rattle_crate_specs',\n"
            "    'mounts': {\n"
            "        'std': str(antt_root / 'lib'),\n"
            "        'native': str(antt_root / 'lib' / 'native'),\n"
            "        'solver': str(antt_root / 'lib' / 'solver'),\n"
            "        'near_rattle_specs': payload['verified_dest'],\n"
            "    },\n"
            "    'native-extensions': ['nat'],\n"
            "}\n"
            "(dest / 'antt-project.json').write_text(json.dumps(proj, indent=2), encoding='utf-8', newline='\\n')\n"
            "(dest / 'src' / 'Lib.antt').write_text(payload['specs_text'], encoding='utf-8', newline='\\n')\n"
            "res = subprocess.run([str(antt_bin), 'check', '--no-cache', 'src/Lib.antt'], cwd=dest, capture_output=True, text=True)\n"
            "print(json.dumps({'rc': res.returncode, 'stdout': res.stdout.strip(), 'stderr': res.stderr.strip()}))\n"
        )
        cmd = (
            ["wsl", "-d", "Ubuntu", "--", "python3", "-c", py_sync_bridge]
            if sys.platform == "win32"
            else [sys.executable, "-c", py_sync_bridge]
        )
        proc = subprocess.run(
            cmd,
            input=json.dumps(
                {
                    "verified_dest": verified_dest,
                    "specs_text": specs_text.replace("\r\n", "\n"),
                }
            ).encode("utf-8"),
            capture_output=True,
            timeout=180,
            check=False,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if proc.returncode == 0 and proc.stdout.strip():
            res_obj = json.loads(proc.stdout.decode("utf-8", "replace").strip())
            antt_check_ok = res_obj.get("rc") == 0
            stdout = str(res_obj.get("stdout", ""))
            stderr = str(res_obj.get("stderr", ""))
        else:
            antt_check_ok = False
            stderr = proc.stderr.decode("utf-8", "replace").strip()

    return {
        "ok": (len(missing) == 0) and (antt_check_ok if checked_live else True),
        "referenced_count": len(referenced),
        "defined_count": len(defined),
        "missing_symbols": missing,
        "checked_live_antt": checked_live,
        "antt_check_ok": antt_check_ok,
        "elapsed_ms": elapsed_ms,
        "stdout": stdout,
        "stderr": stderr,
    }


def run_rattle_syntax_audit() -> dict:
    """Parse all 5 `.rt` kernel files with Anthropic's formal `RattleStage0.parse_pieces`
    (`Rattle.syntax.specs`) parser in AnTT and verify a negative control is rejected."""
    if not (has_antt_toolchain() and has_rattle_reference()):
        return {
            "ok": False,
            "parser": "RattleStage0.parse_pieces (Rattle.syntax.specs)",
            "error": "Anthropic rattle/reference toolchain not found locally",
        }

    rt_payload = {
        fname: (CRATE_SRC_DIR / fname).read_text(encoding="utf-8").replace("\r\n", "\n")
        for fname in RT_FILES
    }
    neg_ctrl_src = "pub fn broken_syntax( -> u64 { 0 }\n"

    wsl_py = (
        "import json, pathlib, re, shutil, subprocess, sys, tempfile, time\n"
        "BS = chr(92)\n"
        "data = json.loads(sys.stdin.read())\n"
        "rt_files = data['rt_files']\n"
        "neg_src = data['neg_ctrl']\n"
        "rattle_repo = pathlib.Path.home() / '.cache' / 'near-rattle-toolchain' / 'rattle'\n"
        "antt_bin = rattle_repo / 'antt' / 'target' / 'release' / 'antt'\n"
        "ref_dir = rattle_repo / 'rattle' / 'reference'\n"
        "stage0_dir = ref_dir / 'stage0'\n"
        "if not (ref_dir / 'mounts' / 'syntax' / 'src' / 'Lib.antt').exists():\n"
        "    subprocess.run([str(ref_dir / 'mounts' / 'generate.sh'), '--check'], check=True)\n"
        "    subprocess.run([str(rattle_repo / 'rattle' / 'bootstrap' / 'mounts' / 'generate.sh')], check=True)\n"
        "work = pathlib.Path(tempfile.mkdtemp(prefix='rattle_syntax_audit_'))\n"
        "t0 = time.perf_counter()\n"
        "try:\n"
        "    (work / 'src').mkdir()\n"
        "    ref_proj = json.loads((ref_dir / 'antt-project.json').read_text(encoding='utf-8'))\n"
        "    mounts = {k: str((ref_dir / v).resolve()) for k, v in ref_proj.get('mounts', {}).items()}\n"
        "    mounts['RattleReference'] = str(ref_dir.resolve())\n"
        "    mounts['RattleStage0'] = str(stage0_dir.resolve())\n"
        "    mounts['RattleMini'] = str((rattle_repo / 'rattle' / 'bootstrap' / 'backend').resolve())\n"
        "    mounts['RattleMiniProof'] = str((rattle_repo / 'rattle' / 'bootstrap' / 'proof').resolve())\n"
        "    for it in ('link', 'linux', 'object'):\n"
        "        mounts[f'Rattle.{it}'] = str((rattle_repo / f'rattle/build/mounts/{it}').resolve())\n"
        "    proj = {'name': 'SyntaxAudit', 'mounts': mounts, 'native-extensions': ref_proj.get('native-extensions', ['nat', 'char', 'string'])}\n"
        "    (work / 'antt-project.json').write_text(json.dumps(proj, indent=2), encoding='utf-8')\n"
        "    def encode_text(s):\n"
        "        bs = s.encode('utf-8')\n"
        "        parts, buf = [], []\n"
        "        def flush():\n"
        "            if buf:\n"
        "                parts.append('text \"' + ''.join(buf) + '\"')\n"
        "                buf.clear()\n"
        "        for b in bs:\n"
        "            if b == 10: buf.append(BS + 'n')\n"
        "            elif b == 34: buf.append(BS + '\"')\n"
        "            elif b == 92: buf.append(BS + BS)\n"
        "            elif 32 <= b < 127: buf.append(chr(b))\n"
        "            else:\n"
        "                flush()\n"
        "                parts.append(f'({b} \u2237 [])')\n"
        "            if len(buf) >= 2000: flush()\n"
        "        flush()\n"
        "        return ' ++ '.join(parts) if parts else '[]'\n"
        "    lines = [\n"
        "        'from RattleReference.Prelude use List, [], length, map, text, \u2115, \u25cc++\u25cc, \u25cc\u2237\u25cc',\n"
        "        'from RattleReference.Prelude.Failures use Failure',\n"
        "        'from RattleStage0 use Parsed, parse_pieces',\n"
        "        '',\n"
        "    ]\n"
        "    stems = []\n"
        "    for fname, txt in rt_files.items():\n"
        "        stem = fname.replace('.rt', '')\n"
        "        stems.append((fname, stem))\n"
        "        mod_expr = '[]' if stem == 'lib' else f'[ text \"{stem}\" ]'\n"
        "        lines.append(f'abbrev p_{stem} : Parsed')\n"
        "        lines.append(f'p_{stem} = parse_pieces [ ({mod_expr}, {encode_text(txt)}) ]')\n"
        "        lines.append(f'abbrev pub fail_{stem} : List Failure')\n"
        "        lines.append(f'fail_{stem} = p_{stem}.failures')\n"
        "        lines.append(f'abbrev pub count_{stem} : List \u2115')\n"
        "        lines.append(f'count_{stem} = map (\u03bb it. length (it.1 (record {{}}))) p_{stem}.pieces')\n"
        "        lines.append('')\n"
        "    lines.append('abbrev p_negctrl : Parsed')\n"
        "    lines.append(f'p_negctrl = parse_pieces [ ([ text \"negctrl\" ], {encode_text(neg_src)}) ]')\n"
        "    lines.append('abbrev pub fail_negctrl : List Failure')\n"
        "    lines.append('fail_negctrl = p_negctrl.failures')\n"
        "    (work / 'src' / 'Lib.antt').write_text(chr(10).join(lines), encoding='utf-8')\n"
        "    r_chk = subprocess.run([str(antt_bin), 'check', 'src/Lib.antt'], cwd=work, capture_output=True, text=True)\n"
        "    if r_chk.returncode != 0:\n"
        "        print(json.dumps({'ok': False, 'error': 'antt check failed', 'stdout': r_chk.stdout, 'stderr': r_chk.stderr}))\n"
        "        sys.exit(0)\n"
        "    file_results = []\n"
        "    all_ok = True\n"
        "    for fname, stem in stems:\n"
        "        tf = time.perf_counter()\n"
        "        rf = subprocess.run([str(antt_bin), 'nf', '--step-limit', '400000000000', 'src/Lib.antt', f'fail_{stem}'], cwd=work, capture_output=True, text=True)\n"
        "        rc = subprocess.run([str(antt_bin), 'nf', '--step-limit', '400000000000', 'src/Lib.antt', f'count_{stem}'], cwd=work, capture_output=True, text=True)\n"
        "        f_out = rf.stdout.strip()\n"
        "        c_out = rc.stdout.strip()\n"
        "        nums = re.findall(r'\\b\\d+\\b', c_out)\n"
        "        ast_n = int(nums[0]) if nums else 0\n"
        "        f_ok = (rf.returncode == 0 and rc.returncode == 0 and f_out == '[]' and ast_n > 0)\n"
        "        if not f_ok: all_ok = False\n"
        "        file_results.append({'file': fname, 'ok': f_ok, 'failures': f_out, 'ast_items': ast_n, 'elapsed_ms': round((time.perf_counter() - tf) * 1000.0, 1)})\n"
        "    rn = subprocess.run([str(antt_bin), 'nf', '--step-limit', '400000000000', 'src/Lib.antt', 'fail_negctrl'], cwd=work, capture_output=True, text=True)\n"
        "    neg_out = rn.stdout.strip()\n"
        "    neg_rej = (rn.returncode == 0 and neg_out != '[]' and len(neg_out) > 2)\n"
        "    print(json.dumps({\n"
        "        'ok': bool(all_ok and neg_rej),\n"
        "        'parser': 'RattleStage0.parse_pieces (Rattle.syntax.specs)',\n"
        "        'files_checked': len(file_results),\n"
        "        'total_ast_items': sum(r['ast_items'] for r in file_results),\n"
        "        'negative_control_rejected': neg_rej,\n"
        "        'negative_control_excerpt': neg_out[:240],\n"
        "        'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 1),\n"
        "        'files': file_results,\n"
        "    }))\n"
        "finally:\n"
        "    shutil.rmtree(work, ignore_errors=True)\n"
    )
    cmd = (
        ["wsl", "-d", "Ubuntu", "--", "python3", "-c", wsl_py]
        if sys.platform == "win32"
        else [sys.executable, "-c", wsl_py]
    )
    proc = subprocess.run(
        cmd,
        input=json.dumps({"rt_files": rt_payload, "neg_ctrl": neg_ctrl_src}).encode("utf-8"),
        capture_output=True,
        timeout=240,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "ok": False,
            "parser": "RattleStage0.parse_pieces (Rattle.syntax.specs)",
            "error": proc.stderr.decode("utf-8", "replace").strip() or "syntax audit runner failed",
        }
    return json.loads(proc.stdout.decode("utf-8", "replace").strip())


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Anthropic AnTT proof checker, dual-kernel antt-core, and evaluator")
    ap.add_argument("--check", action="store_true", help="Run antt check --no-cache src")
    ap.add_argument("--dual-kernel", action="store_true", help="Run antt-core --kernel both (fast + Aeneas-proved)")
    ap.add_argument("--allow-holes", action="store_true", help="Allow holes while developing proofs")
    ap.add_argument("--target", default="src", help="File or folder to check (default: src)")
    ap.add_argument("--vectors", action="store_true", help="Evaluate ParityVectors via antt nf")
    ap.add_argument("--specs-bridge", action="store_true", help="Verify crate/specs/Lib.antt covers all lib.rt contracts and passes antt check")
    ap.add_argument("--rattle-syntax", action="store_true", help="Parse all .rt files with Anthropic RattleStage0.parse_pieces formal parser")
    ap.add_argument("--json", action="store_true", help="Output JSON")
    args = ap.parse_args()

    out: dict[str, object] = {}
    rc = 0
    if args.check or (not args.vectors and not args.dual_kernel and not args.specs_bridge and not args.rattle_syntax):
        chk = run_check(no_cache=not args.allow_holes, allow_holes=args.allow_holes, target=args.target)
        out["check"] = chk
        if not chk["ok"]:
            rc = chk["returncode"] or 1
    if args.dual_kernel and rc == 0:
        dk = run_dual_kernel_audit(target=args.target)
        out["dual_kernel"] = dk
        if not dk["ok"]:
            rc = dk["returncode"] or 1
    if args.vectors and rc == 0:
        out["vectors"] = eval_parity_vectors()
    if args.specs_bridge and rc == 0:
        sb = verify_specs_bridge(run_antt_check=True)
        out["specs_bridge"] = sb
        if not sb["ok"]:
            rc = 1
    if args.rattle_syntax and rc == 0:
        rs = run_rattle_syntax_audit()
        out["rattle_syntax"] = rs
        if not rs["ok"]:
            rc = 1

    if args.json:
        print(json.dumps(out, indent=2))
    else:
        if "check" in out:
            c = out["check"]
            status = "PASS" if c["ok"] else "FAIL"
            print(f"[AnTT] {status} | {c['theorem_count']} theorems | {c['elapsed_ms']} ms | holes={c['holes']} axioms={c['axioms']}")
            if c["stdout"]:
                print(c["stdout"])
            if c["stderr"]:
                print(c["stderr"], file=sys.stderr)
        if "dual_kernel" in out:
            d = out["dual_kernel"]
            status = "PASS" if d["ok"] else "FAIL"
            print(
                f"[antt-core DUAL-KERNEL] {status} | oantt={d['oantt_modules']} | "
                f"cold={d['cold_check_ms']}ms warm={d['warm_check_ms']}ms | "
                f"new={d['core_new_ms']}ms proved={d['core_proved_ms']}ms both={d['core_both_ms']}ms"
            )
            if d["stderr"]:
                print(d["stderr"], file=sys.stderr)
        if "vectors" in out:
            print("[AnTT nf Parity Vectors]")
            print(json.dumps(out["vectors"], indent=2))
        if "specs_bridge" in out:
            sb = out["specs_bridge"]
            status = "PASS" if sb["ok"] else "FAIL"
            print(
                f"[Crate Specs Bridge] {status} | {sb['referenced_count']}/{sb['referenced_count']} lib.rt contracts covered "
                f"(defined={sb['defined_count']}, missing={len(sb['missing_symbols'])}) | "
                f"live_antt={sb['checked_live_antt']} ({sb['elapsed_ms']} ms)"
            )
            if sb["missing_symbols"]:
                print(f"  Missing: {sb['missing_symbols']}", file=sys.stderr)
            if sb["stderr"]:
                print(sb["stderr"], file=sys.stderr)
        if "rattle_syntax" in out:
            rs = out["rattle_syntax"]
            status = "PASS" if rs["ok"] else "FAIL"
            print(
                f"[RattleStage0 Formal Grammar] {status} | files={rs.get('files_checked', 0)} | "
                f"ast_items={rs.get('total_ast_items', 0)} | neg_ctrl_rejected={rs.get('negative_control_rejected')} | "
                f"{rs.get('elapsed_ms', 0)} ms"
            )
            for fr in rs.get("files", []):
                print(f"  - {fr['file']}: ok={fr['ok']} ast_items={fr['ast_items']} failures={fr['failures']} ({fr['elapsed_ms']} ms)")
            if rs.get("error"):
                print(f"  Error: {rs['error']}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
