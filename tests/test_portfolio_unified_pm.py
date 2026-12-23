"""Property, solvency, anti-churn, precision, and causality tests for Layer 2
10-Asset Dynamic Cross-Sectional Unified Portfolio Margin & Knapsack Engine.
"""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from near_rattle import backtest as bt
from near_rattle import config as cfg_mod, kernel_py


@given(
    equity=st.integers(min_value=10_000, max_value=10_000_000),
    w_frac=st.floats(min_value=0.05, max_value=0.90),
    pm=st.integers(min_value=10_000, max_value=20_000),
    c_spot=st.integers(min_value=8000, max_value=10_000),
    mmr=st.integers(min_value=50, max_value=500),
)
@settings(max_examples=200)
def test_unified_pm_strictly_solvent_under_100pct_spike(equity, w_frac, pm, c_spot, mmr):
    hedged = int(equity * w_frac)
    adj_eq = kernel_py.uni_adj_equity_after_spike(equity, hedged, pm, c_spot)
    mreq = kernel_py.perp_maint_margin_req(hedged, pm, mmr)
    assert mreq < adj_eq


@given(
    ea=st.integers(min_value=0, max_value=200),
    eb=st.integers(min_value=0, max_value=200),
    ca=st.integers(min_value=1, max_value=40),
    cb=st.integers(min_value=1, max_value=40),
    rm=st.integers(min_value=1, max_value=40),
)
@settings(max_examples=200)
def test_rotation_gate_clears_4leg_friction(ea, eb, ca, cb, rm):
    ok = kernel_py.rotation_should_replace(ea, eb, ca, cb, rm)
    if ok:
        assert eb >= ea + ca + cb + rm
    else:
        assert eb < ea + ca + cb + rm


@given(
    budget=st.integers(min_value=0, max_value=10_000),
    cap=st.integers(min_value=0, max_value=5_000),
    desired=st.lists(st.integers(min_value=0, max_value=6_000), min_size=1, max_size=12),
)
@settings(max_examples=200)
def test_knapsack_allocation_bounds(budget, cap, desired):
    alloc = kernel_py.alloc_knapsack_list(budget, cap, desired)
    assert len(alloc) == len(desired)
    assert sum(alloc) <= budget
    assert all(0 <= w <= cap for w in alloc)


@given(
    eq=st.integers(min_value=100_000_000, max_value=5_000_000_000),
    c1=st.integers(min_value=0, max_value=50),
    dc=st.integers(min_value=0, max_value=50),
    ret_off=st.integers(min_value=9950, max_value=10050),
    fund_off=st.integers(min_value=9990, max_value=10010),
)
@settings(max_examples=200)
def test_nano_eq_scale_conservation_and_cost_monotonicity(eq, c1, dc, ret_off, fund_off):
    assert kernel_py.apply_bar_mtm_exact(eq, 0, 0, c1, ret_off, fund_off) == eq
    e1 = kernel_py.apply_bar_mtm_exact(eq, 3000, 1000, c1, ret_off, fund_off)
    e2 = kernel_py.apply_bar_mtm_exact(eq, 3000, 1000, c1 + dc, ret_off, fund_off)
    assert e2 <= e1


def _synth_multi_asset_map(n: int = 800, seed: int = 17) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    ts = np.arange(n, dtype=np.int64) * 3_600_000 + 1_748_736_000_000
    fe = ((ts % 28_800_000) == 0).astype(np.int64)
    btc_r = rng.normal(0.0, 0.008, size=n)
    out: dict[str, dict[str, np.ndarray]] = {}
    for idx, sym in enumerate(("NEARUSDT", "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT")):
        r = 0.8 * btc_r + rng.normal(0.0, 0.006, size=n)
        close = 10.0 * np.exp(np.cumsum(r))
        o = np.concatenate([[close[0]], close[:-1]])
        h = np.maximum(o, close) * (1.0 + rng.uniform(0.001, 0.008, size=n))
        lo = np.minimum(o, close) * (1.0 - rng.uniform(0.001, 0.008, size=n))
        vol = rng.uniform(50_000, 200_000, size=n)
        tb = vol * rng.uniform(0.42, 0.58, size=n)
        basis_bps = 4.0 + 1.5 * idx + rng.normal(0.0, 3.0, size=n)
        p_close = close * (1.0 + basis_bps / 10_000.0)
        fr = np.full(n, (1.2 + 0.3 * idx) / 10_000.0, dtype=np.float64)
        out[sym] = {
            "timestamp": ts,
            "open": o,
            "high": h,
            "low": lo,
            "close": close,
            "perp_close": p_close,
            "perp_high": h * (1.0 + basis_bps / 10_000.0),
            "perp_low": lo * (1.0 + basis_bps / 10_000.0),
            "volume": vol,
            "taker_buy_volume": tb,
            "basis_bps": basis_bps,
            "funding_rate": fr,
            "funding_event": fe,
        }
    return out


def test_dynamic_portfolio_causal_prefix_and_market_neutrality():
    bars_map = _synth_multi_asset_map(900)
    cfg = cfg_mod.SystemConfig()
    res_full = bt.run_dynamic_cross_sectional_arb(bars_map, cfg, margin_mode="unified_pm", exec_assumption="dual_maker")
    assert abs(res_full.metrics["btc_beta"]) < 0.02
    assert res_full.metrics["min_margin_buffer_pct"] > 10.0
    assert float(res_full.weights.max()) <= 0.900001

    cut = 620
    trunc_map = {s: {k: v[:cut].copy() for k, v in d.items()} for s, d in bars_map.items()}
    res_trunc = bt.run_dynamic_cross_sectional_arb(trunc_map, cfg, margin_mode="unified_pm", exec_assumption="dual_maker")
    np.testing.assert_allclose(res_full.equity[:cut], res_trunc.equity, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(res_full.weights[:cut], res_trunc.weights, rtol=0.0, atol=1e-12)


def test_dynamic_portfolio_bellman_and_anti_churn_beats_naive_churn():
    bars_map = _synth_multi_asset_map(900, seed=23)
    cfg = cfg_mod.SystemConfig()
    r_guard = bt.run_dynamic_cross_sectional_arb(bars_map, cfg, margin_mode="unified_pm", exec_assumption="dual_maker")
    r_churn = bt.run_dynamic_cross_sectional_arb(
        bars_map, cfg, margin_mode="unified_pm", exec_assumption="dual_maker", disable_anti_churn=True
    )
    assert r_guard.metrics["turnover"] <= r_churn.metrics["turnover"]
    assert r_guard.metrics["total_return"] >= r_churn.metrics["total_return"]


@given(
    edge=st.integers(min_value=0, max_value=200),
    exit_f=st.integers(min_value=0, max_value=30),
    fund=st.integers(min_value=9900, max_value=10100),
    unw_f=st.integers(min_value=9950, max_value=10000),
    lock=st.integers(min_value=0, max_value=1),
)
@settings(max_examples=200)
def test_bellman_hostile_funding_overrides_pre_settle_lock(edge, exit_f, fund, unw_f, lock):
    if fund <= unw_f:
        assert kernel_py.bellman_should_exit(edge, exit_f, fund, unw_f, lock) is True


@given(
    edge=st.integers(min_value=0, max_value=200),
    exit_f=st.integers(min_value=0, max_value=30),
    fund=st.integers(min_value=10001, max_value=10100),
    unw_f=st.integers(min_value=9950, max_value=10000),
)
@settings(max_examples=200)
def test_bellman_settle_lock_protects_calm_position(edge, exit_f, fund, unw_f):
    assert kernel_py.bellman_should_exit(edge, exit_f, fund, unw_f, 1) is False


@given(
    mf=st.integers(min_value=0, max_value=20),
    adv=st.integers(min_value=0, max_value=20),
    mp=st.integers(min_value=0, max_value=20),
    scap=st.integers(min_value=0, max_value=30),
)
@settings(max_examples=200)
def test_glft_net_maker_friction_bounds(mf, adv, mp, scap):
    net = kernel_py.glft_net_maker_friction_bps(mf, adv, mp, scap)
    raw = kernel_py.maker_expected_friction_bps(mf, adv, mp)
    assert mf <= net <= raw


@given(
    sm=st.integers(min_value=0, max_value=20),
    ds=st.integers(min_value=0, max_value=20),
    pm=st.integers(min_value=0, max_value=20),
    dp=st.integers(min_value=0, max_value=20),
)
@settings(max_examples=200)
def test_asymmetric_legged_cost_bounds(sm, ds, pm, dp):
    st_c = sm + ds
    pt_c = pm + dp
    c = kernel_py.asymmetric_legged_cost_bps(sm, pt_c)
    assert sm + pm <= c <= st_c + pt_c


def test_dynamic_portfolio_segregated_and_legged_ioc_bounds():
    bars_map = _synth_multi_asset_map(900, seed=29)
    cfg = cfg_mod.SystemConfig()
    r_seg = bt.run_dynamic_cross_sectional_arb(bars_map, cfg, margin_mode="segregated_50_50", exec_assumption="dual_maker")
    r_ioc = bt.run_dynamic_cross_sectional_arb(bars_map, cfg, margin_mode="unified_pm", exec_assumption="legged_ioc")
    assert float(r_seg.weights.max()) <= 0.500001
    assert abs(r_seg.metrics["btc_beta"]) < 0.02
    assert abs(r_ioc.metrics["btc_beta"]) < 0.02
    assert r_ioc.metrics["min_margin_buffer_pct"] > 10.0
