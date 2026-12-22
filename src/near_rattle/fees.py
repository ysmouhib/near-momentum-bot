"""Microstructure fee, spread, Cont-Kukanov-Stoikov adverse selection, and
Almgren-Chriss square-root market-impact modeling.

Delegates all discrete integer friction arithmetic to the formally verified
fixed-point kernel (`kernel_py` / Rattle `.rt` / AnTT `Fees.antt`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import kernel_py


@dataclass(frozen=True)
class BarFeeQuote:
    maker_bps: int
    taker_bps: int
    half_spread_bps: int
    impact_bps: int
    adverse_sel_bps: int
    selected_mode: int       # 0 = MAKER_POST_ONLY, 1 = TAKER_MARKET
    selected_cost_bps: int


def quote_bar_friction(
    order_notional_usd: float,
    bar_dollar_vol_usd: float,
    vol_bar: float,
    half_spread_bps_float: float,
    toxicity_frac: float,
    urgency_bps: int,
    fee_p,
    max_passive_urgency_bps: int,
) -> BarFeeQuote:
    """Compute exact integer microstructure friction quote for one bar/rebalance."""
    vol_bps = int(min(100_000, max(1, round(vol_bar * 10_000.0))))
    half_spread = int(min(10_000, max(fee_p.min_half_spread_bps, round(half_spread_bps_float))))
    part_ppm = int(min(1_000_000, max(0, round((order_notional_usd * 1_000_000.0) / max(1.0, bar_dollar_vol_usd)))))
    sqrt_part = kernel_py.isqrt_u64(part_ppm)
    impact = kernel_py.sqrt_impact_bps(fee_p.impact_eta_bps, vol_bps, sqrt_part)
    taker = kernel_py.taker_friction_bps(fee_p.taker_fee_bps, half_spread, impact)

    tox_bps = int(min(10_000, max(0, round(toxicity_frac * 10_000.0))))
    adv = kernel_py.adverse_selection_bps(fee_p.adverse_sel_coeff_bps, tox_bps)
    maker = kernel_py.maker_expected_friction_bps(fee_p.maker_fee_bps, adv, fee_p.miss_penalty_bps)

    mode = kernel_py.choose_exec_mode(urgency_bps, max_passive_urgency_bps, maker, taker)
    sel = kernel_py.select_exec_cost_bps(urgency_bps, max_passive_urgency_bps, maker, taker)
    return BarFeeQuote(
        maker_bps=maker,
        taker_bps=taker,
        half_spread_bps=half_spread,
        impact_bps=impact,
        adverse_sel_bps=adv,
        selected_mode=mode,
        selected_cost_bps=sel,
    )


def compute_impact_curve(
    notional_tiers_usd: list[float],
    adv_usd: float,
    vol_bar: float,
    half_spread_bps_float: float,
    toxicity_frac: float,
    fee_p,
) -> list[dict[str, float | int]]:
    """Generate theoretical Maker vs Taker + Almgren-Chriss impact curve across order sizes."""
    rows = []
    for q in notional_tiers_usd:
        quote = quote_bar_friction(
            order_notional_usd=q,
            bar_dollar_vol_usd=adv_usd,
            vol_bar=vol_bar,
            half_spread_bps_float=half_spread_bps_float,
            toxicity_frac=toxicity_frac,
            urgency_bps=3000,
            fee_p=fee_p,
            max_passive_urgency_bps=6500,
        )
        rows.append({
            "notional_usd": q,
            "participation_pct": round(100.0 * q / max(1.0, adv_usd), 4),
            "half_spread_bps": quote.half_spread_bps,
            "sqrt_impact_bps": quote.impact_bps,
            "taker_total_bps": quote.taker_bps,
            "maker_expected_bps": quote.maker_bps,
            "adverse_sel_bps": quote.adverse_sel_bps,
            "maker_savings_bps": quote.taker_bps - quote.maker_bps,
        })
    return rows


def compute_empirical_book_walk(
    bids: list[tuple[float, float]],
    asks: list[tuple[float, float]],
    notional_tiers_usd: list[float],
) -> dict[str, object]:
    """Walk real L2 order book levels to compute exact empirical slippage & OBI/VAMP."""
    if not bids or not asks:
        return {"mid": 0.0, "spread_bps": 0.0, "obi_l5": 0.0, "obi_l20": 0.0, "vamp_skew_bps": 0.0, "tiers": []}

    best_bid = bids[0][0]
    best_ask = asks[0][0]
    mid = 0.5 * (best_bid + best_ask)
    spread_bps = ((best_ask - best_bid) / mid) * 10_000.0 if mid > 0 else 0.0

    def _obi(k: int) -> float:
        bv = sum(p * q for p, q in bids[:k])
        av = sum(p * q for p, q in asks[:k])
        tot = bv + av
        return (bv - av) / tot if tot > 0 else 0.0

    obi_l5 = _obi(5)
    obi_l20 = _obi(20)
    # Volume-Adjusted Mid-Price (VAMP) at top 5 levels
    bid_qty5 = sum(q for _, q in bids[:5])
    ask_qty5 = sum(q for _, q in asks[:5])
    if bid_qty5 + ask_qty5 > 0:
        vamp = (best_bid * ask_qty5 + best_ask * bid_qty5) / (bid_qty5 + ask_qty5)
    else:
        vamp = mid
    vamp_skew_bps = ((vamp - mid) / mid) * 10_000.0 if mid > 0 else 0.0

    def _walk_side(levels: list[tuple[float, float]], target_usd: float) -> tuple[float, bool]:
        rem = target_usd
        cost_usd = 0.0
        qty_filled = 0.0
        for px, qty in levels:
            lvl_usd = px * qty
            take_usd = min(rem, lvl_usd)
            take_qty = take_usd / px if px > 0 else 0.0
            cost_usd += take_usd
            qty_filled += take_qty
            rem -= take_usd
            if rem <= 1e-9:
                break
        if qty_filled <= 0:
            return 0.0, False
        vwap = cost_usd / qty_filled
        return vwap, rem <= 1e-6

    tiers = []
    for notional in notional_tiers_usd:
        buy_vwap, buy_ok = _walk_side(asks, notional)
        sell_vwap, sell_ok = _walk_side(bids, notional)
        buy_slip = ((buy_vwap - mid) / mid) * 10_000.0 if (mid > 0 and buy_vwap > 0) else 0.0
        sell_slip = ((mid - sell_vwap) / mid) * 10_000.0 if (mid > 0 and sell_vwap > 0) else 0.0
        tiers.append({
            "notional_usd": notional,
            "buy_slip_bps": round(buy_slip, 3),
            "sell_slip_bps": round(sell_slip, 3),
            "avg_slip_bps": round(0.5 * (buy_slip + sell_slip), 3),
            "depth_sufficient": bool(buy_ok and sell_ok),
        })

    return {
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid": mid,
        "spread_bps": round(spread_bps, 3),
        "half_spread_bps": round(0.5 * spread_bps, 3),
        "obi_l5": round(obi_l5, 4),
        "obi_l20": round(obi_l20, 4),
        "vamp": vamp,
        "vamp_skew_bps": round(vamp_skew_bps, 3),
        "bid_depth_20_usd": round(sum(p * q for p, q in bids[:20]), 2),
        "ask_depth_20_usd": round(sum(p * q for p, q in asks[:20]), 2),
        "tiers": tiers,
    }


def vector_bar_fee_quotes(
    features: dict[str, np.ndarray],
    urgency_bps: np.ndarray,
    fee_p,
    max_passive_urgency_bps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized per-bar fixed-point fee quote arrays (maker, taker, half_spread, impact, adv_sel)."""
    vol = features["vol_bar"]
    spread = features["half_spread_bps"]
    vpin = np.where(np.isfinite(features["vpin"]), features["vpin"], 0.3)
    adv_usd = features["adv_usd"]
    n = len(vol)

    maker_arr = np.empty(n, dtype=np.int64)
    taker_arr = np.empty(n, dtype=np.int64)
    hs_arr = np.empty(n, dtype=np.int64)
    imp_arr = np.empty(n, dtype=np.int64)
    adv_arr = np.empty(n, dtype=np.int64)

    # Representative rebalance slice (25% of account notional) for impact budgeting
    est_slice_usd = max(100.0, 0.25 * float(fee_p.account_notional_usd))
    for i in range(n):
        vb = float(vol[i]) if np.isfinite(vol[i]) else 0.01
        q = quote_bar_friction(
            order_notional_usd=est_slice_usd,
            bar_dollar_vol_usd=float(adv_usd[i]),
            vol_bar=vb,
            half_spread_bps_float=float(spread[i]),
            toxicity_frac=float(vpin[i]),
            urgency_bps=int(urgency_bps[i]),
            fee_p=fee_p,
            max_passive_urgency_bps=max_passive_urgency_bps,
        )
        maker_arr[i] = q.maker_bps
        taker_arr[i] = q.taker_bps
        hs_arr[i] = q.half_spread_bps
        imp_arr[i] = q.impact_bps
        adv_arr[i] = q.adverse_sel_bps
    return maker_arr, taker_arr, hs_arr, imp_arr, adv_arr
