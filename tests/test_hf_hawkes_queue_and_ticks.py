"""Property, bit-exact parity, causality, and microstructure soundness tests for Layer 1
High-Frequency Millisecond HedgeTicket Engine (`HfHawkes`, `HfQueue`, `HfDislocation`, `hf_tick_sim.rt`).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from near_rattle import hf_engine, kernel_py
from near_rattle.extractor import tick_loader

ROOT = Path(__file__).resolve().parent.parent


@given(
    dt1=st.integers(min_value=0, max_value=5000),
    ddt=st.integers(min_value=0, max_value=5000),
    tau=st.integers(min_value=1, max_value=2000),
)
@settings(max_examples=200)
def test_hawkes_decay_bounded_unit_and_monotone(dt1, ddt, tau):
    dt2 = dt1 + ddt
    d0 = kernel_py.hawkes_decay_bps(0, tau)
    d1 = kernel_py.hawkes_decay_bps(dt1, tau)
    d2 = kernel_py.hawkes_decay_bps(dt2, tau)
    assert d0 == kernel_py.BPS_SCALE
    assert 0 <= d2 <= d1 <= kernel_py.BPS_SCALE


@given(
    lam=st.integers(min_value=0, max_value=10_000_000),
    dt=st.integers(min_value=0, max_value=5000),
    tau=st.integers(min_value=1, max_value=2000),
)
@settings(max_examples=200)
def test_hawkes_no_jump_cools_intensity(lam, dt, tau):
    assert kernel_py.hawkes_step_intensity(lam, dt, tau, 0) <= lam


@given(
    buy_lam=st.integers(min_value=0, max_value=1_000_000),
    sell_lam=st.integers(min_value=0, max_value=1_000_000),
    eps=st.integers(min_value=1, max_value=50_000),
    thresh=st.integers(min_value=100, max_value=9_000),
)
@settings(max_examples=200)
def test_hawkes_imbalance_bounds_and_toxic_shield_mutually_exclusive(buy_lam, sell_lam, eps, thresh):
    imb = kernel_py.hawkes_imbalance_centered(buy_lam, sell_lam, eps)
    assert 0 <= imb <= 2 * kernel_py.BPS_SCALE
    # Cannot simultaneously trigger both upward-ask cancel and downward-bid cancel when thresh > 0
    assert not (
        kernel_py.hawkes_toxic_cancel_ask(imb, thresh)
        and kernel_py.hawkes_toxic_cancel_bid(imb, thresh)
    )


@given(
    px=st.integers(min_value=1, max_value=1_000_000),
    mkt_px=st.integers(min_value=1, max_value=1_000_000),
)
@settings(max_examples=200)
def test_gtx_post_only_strictly_rejects_crossed_quotes(px, mkt_px):
    if px >= mkt_px:
        assert kernel_py.gtx_bid_admitted(px, mkt_px) is False
    else:
        assert kernel_py.gtx_bid_admitted(px, mkt_px) is True
    if px <= mkt_px:
        assert kernel_py.gtx_ask_admitted(px, mkt_px) is False
    else:
        assert kernel_py.gtx_ask_admitted(px, mkt_px) is True


@given(
    ord_l=st.integers(min_value=0, max_value=500_000),
    qa=st.integers(min_value=0, max_value=500_000),
    tr=st.integers(min_value=0, max_value=500_000),
    is_thr=st.integers(min_value=0, max_value=1),
)
@settings(max_examples=200)
def test_fifo_queue_step_conservation_and_touch_blocking(ord_l, qa, tr, is_thr):
    fill, next_q = kernel_py.fifo_queue_step(ord_l, qa, tr, is_thr)
    assert 0 <= fill <= ord_l
    assert fill <= tr
    if is_thr == 0:
        assert next_q == max(0, qa - tr)
        if tr <= qa:
            assert fill == 0


@given(
    dual_fee=st.integers(min_value=0, max_value=200),
    lat_guard=st.integers(min_value=0, max_value=100),
    base=st.integers(min_value=0, max_value=200),
    cur=st.integers(min_value=0, max_value=100_000),
    max_l=st.integers(min_value=0, max_value=100_000),
    af=st.integers(min_value=0, max_value=100_000),
    rf=st.integers(min_value=0, max_value=100_000),
)
@settings(max_examples=200)
def test_hf_dislocation_and_inventory_caps(dual_fee, lat_guard, base, cur, max_l, af, rf):
    req = kernel_py.hf_req_disloc_bps(dual_fee, lat_guard, base)
    assert req >= dual_fee + lat_guard
    assert req >= base
    nxt = kernel_py.hf_apply_fill_lots(cur, max_l, af, rf)
    assert 0 <= nxt <= max_l
    if cur <= max_l:
        assert cur + kernel_py.hf_add_lots_capped(cur, max_l, af) <= max_l
    assert kernel_py.hf_red_lots_capped(cur, rf) <= cur


def _synth_hf_ticks(n: int = 8000, seed: int = 42):
    rng = np.random.default_rng(seed)
    ts = np.cumsum(rng.integers(2, 45, size=n, dtype=np.int64)) + 1_763_200_000_000
    ven = rng.integers(0, 2, size=n, dtype=np.uint64)
    ibm = rng.integers(0, 2, size=n, dtype=np.uint64)
    # Random walk spot + mean-reverting basis dislocation on perp
    spot_mid = 3000 + np.cumsum(rng.choice([-1, 0, 0, 0, 1], size=n))
    basis_t = np.zeros(n, dtype=np.int64)
    b = 0.0
    for i in range(n):
        b = 0.85 * b + float(rng.normal(0.0, 2.2))
        basis_t[i] = int(round(b))
    px = np.maximum(500, spot_mid + (ven.astype(np.int64) * basis_t)).astype(np.uint64)
    qty = rng.integers(10_000, 400_000, size=n, dtype=np.uint64)
    fl = ven | (ibm << np.uint64(1))
    return ts, px, qty, fl


def test_hf_tick_sim_native_vs_python_bit_exact_parity():
    npz = hf_engine.resolve_tick_npz("NEARUSDT", ROOT / "data")
    if npz is not None:
        ticks = tick_loader.load_ticks_npz(npz)
        ts, px, qty, fl = hf_engine.extract_tick_arrays(ticks)
        n = min(25_000, len(ts))
        ts, px, qty, fl = ts[:n], px[:n], qty[:n], fl[:n]
        ref_px = float(np.mean(px[: min(5000, n)]) * ticks["tick_size"])
        cfg = hf_engine.default_hf_cfg_for_symbol("NEARUSDT", ref_px, dual_fee_tenth_bps=0)
    else:
        ts, px, qty, fl = _synth_hf_ticks(6000)
        cfg = hf_engine.default_hf_cfg_for_symbol("NEARUSDT", 3.0, dual_fee_tenth_bps=0)

    r_py = hf_engine.simulate_hf_ticks_py(cfg, ts, px, qty, fl)
    r_rt = hf_engine.simulate_hf_ticks_native(cfg, ts, px, qty, fl, cache_key="pytest_parity")

    for field in (
        "total_ticks",
        "legs_completed",
        "gtx_rejects",
        "hawkes_cancels",
        "net_pnl_t_ml",
        "init_cap_t_ml",
        "final_ret_ppm",
        "max_dd_ppm",
        "mean_gross_edge_tenth_bps",
        "trace_checksum",
        "eq_5m_ppm",
        "spot_5m_ticks",
    ):
        assert getattr(r_py, field) == getattr(r_rt, field), f"HF parity mismatch on {field}"

    # Strict delta neutrality & zero spot short-borrowing after ticket flush
    assert 0 <= r_py.final_q_spot_mlots <= cfg.max_hedged_mlots
    assert r_py.final_q_perp_mlots == -r_py.final_q_spot_mlots


def test_hf_tick_sim_strictly_causal_prefix():
    ts, px, qty, fl = _synth_hf_ticks(4000, seed=99)
    cfg = hf_engine.default_hf_cfg_for_symbol("NEARUSDT", 3.0, snapshot_interval_ms=30_000)
    cut = 2500
    r_full = hf_engine.simulate_hf_ticks_py(cfg, ts, px, qty, fl)
    # Wildly mutate all future ticks strictly after cut
    px_mut = px.copy()
    px_mut[cut + 1 :] += 500
    r_mut = hf_engine.simulate_hf_ticks_py(cfg, ts, px_mut, qty, fl)
    # Every 5m/30s snapshot taken strictly before ts[cut] MUST be bit-identical
    t0 = int(ts[0])
    n_pre = max(0, (int(ts[cut - 1]) - t0) // cfg.snapshot_interval_ms)
    assert n_pre >= 1
    assert r_full.eq_5m_ppm[:n_pre] == r_mut.eq_5m_ppm[:n_pre]


def test_tick_manifest_sha256_and_monotonicity():
    manifests = sorted((ROOT / "data").glob("*_ticks_*.manifest.json"))
    assert len(manifests) >= 1, "Expected at least one tracked tick provenance manifest in data/"
    for mpath in manifests:
        m = json.loads(mpath.read_text(encoding="utf-8"))
        assert m["all_sha256_verified"] is True
        assert m["monotonic_ts"] is True
        assert m["total_ticks"] > 100_000
        assert m["spot_ticks"] > 0 and m["perp_ticks"] > 0


@given(
    a=st.integers(min_value=-10**12, max_value=10**12),
    b=st.integers(min_value=1, max_value=10**6),
)
@settings(max_examples=200)
def test_hf_tdiv_matches_rust_signed_truncation(a, b):
    q = hf_engine._tdiv(a, b)
    q_neg = hf_engine._tdiv(a, -b)
    assert q == -q_neg
    assert abs(q * b) <= abs(a)
    assert abs(a) - abs(q * b) < b
    if a < 0:
        assert q <= 0
    elif a > 0:
        assert q >= 0


def test_hf_fee_tier_monotonic_net_return():
    ts, px, qty, fl = _synth_hf_ticks(5000, seed=11)
    nets = []
    for fee_tbps in (-5, 0, 10, 20, 40):
        cfg = hf_engine.default_hf_cfg_for_symbol("NEARUSDT", 3.0, dual_fee_tenth_bps=fee_tbps)
        res = hf_engine.simulate_hf_ticks_py(cfg, ts, px, qty, fl)
        nets.append(res.net_return)
    # Higher exchange fees strictly cannot increase net return on identical quote stream (note req_disloc also widens!)
    assert nets[0] >= nets[1] >= nets[-1]


def test_hf_queue_ahead_monotone_fill_count():
    ts, px, qty, fl = _synth_hf_ticks(5000, seed=13)
    c_small = hf_engine.default_hf_cfg_for_symbol("NEARUSDT", 3.0, q_ahead_usd=200.0)
    c_mid = hf_engine.default_hf_cfg_for_symbol("NEARUSDT", 3.0, q_ahead_usd=1500.0)
    c_deep = hf_engine.default_hf_cfg_for_symbol("NEARUSDT", 3.0, q_ahead_usd=8000.0)
    r_small = hf_engine.simulate_hf_ticks_py(c_small, ts, px, qty, fl)
    r_mid = hf_engine.simulate_hf_ticks_py(c_mid, ts, px, qty, fl)
    r_deep = hf_engine.simulate_hf_ticks_py(c_deep, ts, px, qty, fl)
    assert r_small.legs_completed >= r_mid.legs_completed >= r_deep.legs_completed


def test_hf_hawkes_shield_cancels_during_bursts():
    ts, px, qty, fl = _synth_hf_ticks(4000, seed=19)
    c_on = hf_engine.default_hf_cfg_for_symbol("NEARUSDT", 3.0, hawkes_tox_thresh_bps=2000)
    c_off = hf_engine.default_hf_cfg_for_symbol("NEARUSDT", 3.0, hawkes_tox_thresh_bps=20_000)
    r_on = hf_engine.simulate_hf_ticks_py(c_on, ts, px, qty, fl)
    r_off = hf_engine.simulate_hf_ticks_py(c_off, ts, px, qty, fl)
    assert r_on.hawkes_cancels > 0
    assert r_off.hawkes_cancels == 0


def test_hf_latency_sweep_on_real_slice():
    npz = hf_engine.resolve_tick_npz("NEARUSDT", ROOT / "data")
    if npz is None:
        return
    ticks = tick_loader.load_ticks_npz(npz)
    sub = {k: (v[:40_000] if hasattr(v, "__len__") else v) for k, v in ticks.items()}
    rows = hf_engine.run_hf_latency_sweep(sub, "NEARUSDT", latencies_ms=(1, 15, 150), cache_key="pytest_lat_40k")
    assert len(rows) == 3
    assert rows[0]["mean_gross_edge_bps"] >= rows[-1]["mean_gross_edge_bps"]


def test_u64_max_boundary_invariants_across_python_and_js():
    u64_max = (1 << 64) - 1
    py_res = {
        "gtx_bid_same_max": kernel_py.gtx_bid_admitted(u64_max, u64_max),
        "gtx_bid_max_10": kernel_py.gtx_bid_admitted(u64_max, 10),
        "gtx_bid_prev_max": kernel_py.gtx_bid_admitted(u64_max - 1, u64_max),
        "gtx_ask_same_max": kernel_py.gtx_ask_admitted(u64_max, u64_max),
        "gtx_ask_10_max": kernel_py.gtx_ask_admitted(10, u64_max),
        "gtx_ask_max_prev": kernel_py.gtx_ask_admitted(u64_max, u64_max - 1),
        "rot_overflow_false": kernel_py.rotation_should_replace(u64_max, u64_max, 1, 0, 0),
        "rot_exact_true": kernel_py.rotation_should_replace(u64_max - 10, u64_max, 3, 3, 4),
        "hawkes_ask_overflow_false": kernel_py.hawkes_toxic_cancel_ask(u64_max, u64_max),
        "hawkes_ask_exact_true": kernel_py.hawkes_toxic_cancel_ask(u64_max, u64_max - 10_000),
        "fill_lots_sat_cap": kernel_py.hf_apply_fill_lots(u64_max, 5000, u64_max, 0),
        "fill_lots_sat_red": kernel_py.hf_apply_fill_lots(4000, 5000, u64_max, 1500),
    }
    assert py_res == {
        "gtx_bid_same_max": False,
        "gtx_bid_max_10": False,
        "gtx_bid_prev_max": True,
        "gtx_ask_same_max": False,
        "gtx_ask_10_max": False,
        "gtx_ask_max_prev": True,
        "rot_overflow_false": False,
        "rot_exact_true": True,
        "hawkes_ask_overflow_false": False,
        "hawkes_ask_exact_true": True,
        "fill_lots_sat_cap": 5000,
        "fill_lots_sat_red": 3500,
    }

    node_exe = Path(
        shutil.which("node")
        or (Path.home() / "node-install" / "extracted" / "node-v26.13.1-win-x64" / "node.exe")
    )
    engine_url = (ROOT / "web" / "engine.js").resolve().as_uri()
    js_code = (
        f'import {{ gtxBidAdmitted, gtxAskAdmitted, rotationShouldReplace, hawkesToxicCancelAsk, hfApplyFillLots }} from "{engine_url}";'
        'const M = (1n << 64n) - 1n;'
        'console.log(JSON.stringify({'
        '  gtx_bid_same_max: gtxBidAdmitted(M, M),'
        '  gtx_bid_max_10: gtxBidAdmitted(M, 10n),'
        '  gtx_bid_prev_max: gtxBidAdmitted(M - 1n, M),'
        '  gtx_ask_same_max: gtxAskAdmitted(M, M),'
        '  gtx_ask_10_max: gtxAskAdmitted(10n, M),'
        '  gtx_ask_max_prev: gtxAskAdmitted(M, M - 1n),'
        '  rot_overflow_false: rotationShouldReplace(M, M, 1n, 0n, 0n),'
        '  rot_exact_true: rotationShouldReplace(M - 10n, M, 3n, 3n, 4n),'
        '  hawkes_ask_overflow_false: hawkesToxicCancelAsk(M, M),'
        '  hawkes_ask_exact_true: hawkesToxicCancelAsk(M, M - 10000n),'
        '  fill_lots_sat_cap: hfApplyFillLots(M, 5000n, M, 0n),'
        '  fill_lots_sat_red: hfApplyFillLots(4000n, 5000n, M, 1500n),'
        '}));'
    )
    proc = subprocess.run(
        [str(node_exe), "--input-type=module", "-e", js_code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=True,
    )
    js_res = json.loads(proc.stdout.strip())
    assert js_res == py_res
