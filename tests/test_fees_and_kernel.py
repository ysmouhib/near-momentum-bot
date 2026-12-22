"""Property-based (Hypothesis) & unit tests for fixed-point fee and GP execution kernel."""

from __future__ import annotations

from hypothesis import given, strategies as st

from near_rattle import fees as fees_mod
from near_rattle import kernel_py


@given(
    f1=st.integers(0, 500),
    df=st.integers(0, 500),
    s=st.integers(0, 500),
    imp=st.integers(0, 500),
)
def test_taker_cost_monotone_in_fee(f1: int, df: int, s: int, imp: int):
    assert kernel_py.taker_friction_bps(f1, s, imp) <= kernel_py.taker_friction_bps(f1 + df, s, imp)


@given(
    w_cur=st.integers(0, 12000),
    w_aim=st.integers(0, 12000),
    band=st.integers(0, 5000),
    rate=st.integers(0, 12000),
    max_w=st.integers(100, 10000),
)
def test_gp_next_weight_always_bounded_no_leverage(w_cur: int, w_aim: int, band: int, rate: int, max_w: int):
    w_next = kernel_py.gp_next_weight_bps(w_cur, w_aim, band, rate, max_w)
    assert 0 <= w_next <= max_w


@given(
    w_cur=st.integers(0, 10000),
    delta=st.integers(0, 2000),
    band=st.integers(0, 3000),
    rate=st.integers(0, 10000),
)
def test_gp_zero_churn_inside_band(w_cur: int, delta: int, band: int, rate: int):
    w_aim = min(10000, w_cur + min(delta, band))
    if abs(w_aim - w_cur) <= band:
        w_next = kernel_py.gp_next_weight_bps(w_cur, w_aim, band, rate, 10000)
        assert w_next == w_cur
        assert kernel_py.turnover_bps(w_cur, w_next) == 0


@given(
    qty=st.integers(0, 10**12),
    step=st.integers(1, 10**6),
)
def test_round_qty_floor_exact(qty: int, step: int):
    r = kernel_py.round_qty_floor(qty, step)
    assert r % step == 0
    assert r <= qty < r + step


def test_empirical_book_walk_metrics():
    bids = [(2.000, 1000.0), (1.998, 5000.0), (1.995, 10000.0)]
    asks = [(2.002, 1000.0), (2.004, 5000.0), (2.008, 10000.0)]
    res = fees_mod.compute_empirical_book_walk(bids, asks, [1000.0, 5000.0, 15000.0])
    assert abs(res["mid"] - 2.001) < 1e-9
    assert res["spread_bps"] > 0
    # Larger order sizes must walk deeper -> monotonically higher slippage
    slips = [t["avg_slip_bps"] for t in res["tiers"]]
    assert slips[0] <= slips[1] <= slips[2]
