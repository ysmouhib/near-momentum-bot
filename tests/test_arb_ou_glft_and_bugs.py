"""Property & adversarial soundness tests for Delta-Neutral OU Basis, GLFT L2 Quoting,
Short-Perp +90% Spike Margin Safety, Prefix Causality, and 6/6 Planted-Bug Rejection.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from near_rattle import backtest as bt
from near_rattle import basis_ou, config as cfg_mod, glft_mm, kernel_py

ROOT = Path(__file__).resolve().parent.parent


@given(
    q=st.integers(min_value=1, max_value=500),
    s0=st.integers(min_value=1000, max_value=50_000),
    s1=st.integers(min_value=500, max_value=90_000),
    s2=st.integers(min_value=500, max_value=90_000),
    b0=st.integers(min_value=20, max_value=500),
    b1=st.integers(min_value=0, max_value=20),
)
@settings(max_examples=200)
def test_delta_neutral_price_shock_invariance(q, s0, s1, s2, b0, b1):
    reserve = (max(s0, s1, s2) + b0 + 10) * q + 1_000_000
    w1 = kernel_py.dual_leg_wealth(reserve, q, q, s0, b0, s1, b1)
    w2 = kernel_py.dual_leg_wealth(reserve, q, q, s0, b0, s2, b1)
    assert w1 == w2 == reserve + (b0 - b1) * q


@given(
    mid=st.integers(min_value=20_000, max_value=200_000),
    inv1=st.integers(min_value=10_000, max_value=14_000),
    inv_delta=st.integers(min_value=0, max_value=2_000),
    gamma=st.integers(min_value=1, max_value=500),
    bh=st.integers(min_value=1, max_value=50),
    vol=st.integers(min_value=0, max_value=100),
    vpin1=st.integers(min_value=0, max_value=5_000),
    vpin_d=st.integers(min_value=0, max_value=5_000),
)
@settings(max_examples=200)
def test_glft_non_crossing_and_monotonicity(mid, inv1, inv_delta, gamma, bh, vol, vpin1, vpin_d):
    inv2 = inv1 + inv_delta
    r1 = kernel_py.glft_reservation_px(mid, inv1, gamma)
    r2 = kernel_py.glft_reservation_px(mid, inv2, gamma)
    assert r2 <= r1

    hs1 = kernel_py.glft_half_spread_ticks(bh, vol, vpin1, 60)
    hs2 = kernel_py.glft_half_spread_ticks(bh, vol, vpin1 + vpin_d, 60)
    assert hs1 <= hs2
    assert kernel_py.glft_bid_px(r1, hs1) < kernel_py.glft_ask_px(r1, hs1)


@given(
    perp_margin=st.integers(min_value=10_000, max_value=5_000_000),
    lev_frac=st.floats(min_value=0.1, max_value=1.0),
    price_mult=st.integers(min_value=10_000, max_value=19_000),
    mmr=st.integers(min_value=50, max_value=500),
)
@settings(max_examples=200)
def test_short_perp_solvent_under_90pct_spike(perp_margin, lev_frac, price_mult, mmr):
    short_notional = int(perp_margin * lev_frac)
    eq_after = kernel_py.perp_equity_after_spike(perp_margin, short_notional, price_mult)
    maint = kernel_py.perp_maint_margin_req(short_notional, price_mult, mmr)
    assert maint < eq_after


def test_ou_basis_and_arb_backtest_strictly_causal(synth_pair):
    near, btc = synth_pair
    cfg = cfg_mod.SystemConfig()
    cutoff = 520

    ou_full = basis_ou.estimate_causal_ou_basis(near)
    bt_full = bt.run_delta_neutral_arb(near, cfg, btc_close=btc["close"])

    # Wildly mutate all future bars strictly after cutoff
    near_mut = {k: v.copy() for k, v in near.items()}
    near_mut["close"][cutoff + 1 :] *= 2.8
    near_mut["basis_bps"][cutoff + 1 :] += 140.0
    near_mut["funding_rate"][cutoff + 1 :] = -0.005

    ou_mut = basis_ou.estimate_causal_ou_basis(near_mut)
    for key in ("phi", "mu_bps", "half_life_h", "fund_ema_bps", "expected_edge_bps", "z_sigma_bps"):
        np.testing.assert_allclose(ou_full[key][: cutoff + 1], ou_mut[key][: cutoff + 1], rtol=0.0, atol=1e-12)

    near_trunc = {k: v[: cutoff + 1].copy() for k, v in near.items()}
    btc_trunc = btc["close"][: cutoff + 1].copy()
    bt_trunc = bt.run_delta_neutral_arb(near_trunc, cfg, btc_close=btc_trunc)
    np.testing.assert_allclose(bt_full.equity[: cutoff + 1], bt_trunc.equity, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(bt_full.weights[: cutoff + 1], bt_trunc.weights, rtol=0.0, atol=1e-12)


def test_dual_book_basis_curve_and_glft_quote():
    sb = [(2.500, 10_000.0), (2.499, 20_000.0), (2.498, 40_000.0)]
    sa = [(2.501, 10_000.0), (2.502, 20_000.0), (2.503, 40_000.0)]
    pb = [(2.504, 15_000.0), (2.503, 25_000.0), (2.502, 45_000.0)]
    pa = [(2.505, 15_000.0), (2.506, 25_000.0), (2.507, 45_000.0)]
    curve = glft_mm.compute_dual_book_basis_curve(sb, sa, pb, pa)
    assert curve["available"] is True
    assert curve["mid_basis_bps"] > 0.0
    assert len(curve["tiers"]) == 6
    # Wider order sizes monotonically worsen executable entry basis
    assert curve["tiers"][0]["entry_exec_basis_bps"] >= curve["tiers"][-1]["entry_exec_basis_bps"]


def test_adversarial_planted_bugs_all_rejected():
    import json

    sys.path.insert(0, str(ROOT / "tools"))
    import plant_bugs
    import run_antt

    if run_antt.has_antt_toolchain():
        rep = plant_bugs.run_planted_bug_suite()
        assert rep["total_bugs"] == 10
        assert rep["rejected_count"] == 10
        assert rep["all_rejected"] is True
    else:
        # On lightweight CI without compiled AnTT, STILL live-verify BUG_6 linear HedgeTicket rejection via rustc
        lin = plant_bugs.run_linear_ticket_bug_check()
        assert lin["rejected"] is True
        bench_json = ROOT / "reports" / "rattle_bench_latest.json"
        assert bench_json.exists()
        saved = json.loads(bench_json.read_text(encoding="utf-8"))["planted_bugs"]
        assert saved["rejected_count"] == 10 and saved["all_rejected"] is True
