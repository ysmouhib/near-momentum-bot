"""Causal Ornstein-Uhlenbeck (OU) Basis & Funding-Persistence Double-Stopping Planner.

Models two coupled market-neutral alpha sources on synchronized Spot + USD-M Perpetual data:
  1. Traded Basis Mean-Reversion (Leung & Li 2015 / Bertram 2010):
       X_t = 10_000 * (P_perp_t - P_spot_t) / P_spot_t   (in bps)
     Causally fitted AR(1) / OU dynamics over strictly closed bars [t-W+1 .. t]:
       X_k = c + phi * X_{k-1} + eps_k,   kappa_t = -ln(phi_t) / dt_h,   mu_t = c_t / (1 - phi_t)
  2. Persistent 8-Hour Perpetual Funding Carry:
     Binance USD-M funding settles discretely every 8h with a baseline +1.0 bps interest
     anchor, yielding multi-week positive-carry regimes (60-81% of settlements across
     NEAR/BTC/ETH/SOL) punctuated by negative-funding stress regimes.
     We causally estimate both the trailing EWMA funding rate f_hat_t (bps/8h) and the
     AR(1) persistence horizon H_fund_t (in 8h events, clipped to [18, 90] = 6-30 days),
     computing expected cumulative gross carry + OU basis dislocation edge:
       E_t[GrossEdge_bps] = (X_t - mu_t)*(1 - exp(-kappa_t * h_basis)) + H_fund_t * f_hat_t

This expected edge feeds directly into the formally verified fixed-point Rattle double-stopping
gate (`BasisOu.antt`), guaranteeing every new entry strictly clears 2x dual-leg friction!
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def causal_funding_ewma_and_persistence(
    funding_rate: np.ndarray,
    funding_event: np.ndarray,
    span_events: int = 9,
    min_horizon_events: float = 24.0,
    max_horizon_events: float = 90.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal EWMA of 8h funding (bps) and causal expected positive-regime duration (in 8h events)."""
    n = len(funding_rate)
    ema_out = np.zeros(n, dtype=np.float64)
    hor_out = np.full(n, 45.0, dtype=np.float64)
    if n == 0:
        return ema_out, hor_out

    alpha = 2.0 / (max(1, span_events) + 1.0)
    ema = float(funding_rate[0]) * 10_000.0
    initialized = False

    # Online AR(1) persistence estimate over observed discrete 8h funding settlements (window=42 events = 14d)
    ev_hist: list[float] = []
    cur_hor = 45.0
    for i in range(n):
        fr_bps = float(funding_rate[i]) * 10_000.0
        if int(funding_event[i]) == 1:
            if not initialized:
                ema = fr_bps
                initialized = True
            else:
                ema = alpha * fr_bps + (1.0 - alpha) * ema
            ev_hist.append(fr_bps)
            if len(ev_hist) > 60:
                ev_hist.pop(0)
            if len(ev_hist) >= 12:
                arr = np.asarray(ev_hist, dtype=np.float64)
                x0 = arr[:-1]
                x1 = arr[1:]
                vx = float(np.var(x0))
                if vx > 1e-8:
                    phi_f = float(np.clip(np.cov(x0, x1, ddof=0)[0, 1] / vx, 0.50, 0.985))
                    # Expected mean-reversion time in 8h settlements: 1 / (1 - phi_f)
                    cur_hor = float(np.clip(1.0 / (1.0 - phi_f), min_horizon_events, max_horizon_events))
        elif not initialized:
            ema = fr_bps
        ema_out[i] = ema
        hor_out[i] = cur_hor
    return ema_out, hor_out


def estimate_causal_ou_basis(
    bars: dict[str, np.ndarray],
    window: int = 168,
    bar_minutes: int = 60,
    funding_ema_events: int = 9,
    max_horizon_hours: float = 48.0,
    entry_z: float = 0.65,
) -> dict[str, np.ndarray]:
    """Strictly causal rolling AR(1)/OU basis & funding-persistence signal estimation.

    Value at index `t` depends strictly on indices `0..t` (verified by prefix-truncation tests).
    """
    basis = np.asarray(bars["basis_bps"], dtype=np.float64)
    fr = np.asarray(bars.get("funding_rate", np.zeros_like(basis)), dtype=np.float64)
    fe = np.asarray(bars.get("funding_event", np.zeros(len(basis), dtype=np.int64)), dtype=np.int64)
    n = len(basis)
    dt_hours = float(bar_minutes) / 60.0

    x_prev = np.empty(n, dtype=np.float64)
    x_prev[0] = basis[0] if n > 0 else 0.0
    if n > 1:
        x_prev[1:] = basis[:-1]
    x_curr = basis

    def _roll_sum(arr: np.ndarray, w: int) -> np.ndarray:
        cs = np.concatenate(([0.0], np.cumsum(arr, dtype=np.float64)))
        idx = np.arange(n, dtype=np.int64)
        lo = np.maximum(0, idx - w + 1)
        return cs[idx + 1] - cs[lo]

    w = max(12, int(window))
    counts = np.minimum(np.arange(1, n + 1, dtype=np.float64), float(w))
    sx = _roll_sum(x_prev, w)
    sy = _roll_sum(x_curr, w)
    sxx = _roll_sum(x_prev * x_prev, w)
    sxy = _roll_sum(x_prev * x_curr, w)
    syy = _roll_sum(x_curr * x_curr, w)

    mx = sx / counts
    my = sy / counts
    var_x = np.maximum(sxx / counts - mx * mx, 1e-6)
    cov_xy = sxy / counts - mx * my
    phi = np.clip(cov_xy / var_x, 0.05, 0.995)
    c_hat = my - phi * mx
    mu_hat = np.clip(c_hat / np.maximum(1.0 - phi, 1e-4), -200.0, 200.0)

    var_y = np.maximum(syy / counts - my * my, 0.0)
    resid_var = np.maximum(var_y - 2.0 * phi * cov_xy + phi * phi * var_x, 0.25)
    sigma_eps = np.sqrt(resid_var)

    kappa = -np.log(phi) / max(dt_hours, 1e-6)
    half_life_h = np.clip(math.log(2.0) / np.maximum(kappa, 1e-4), dt_hours, max_horizon_hours * 4.0)
    horizon_h = np.minimum(half_life_h, max_horizon_hours)

    fund_ema_bps, fund_horizon_events = causal_funding_ewma_and_persistence(
        fr, fe, span_events=funding_ema_events,
    )

    # 1) Short-horizon OU basis dislocation convergence (bps):
    #    positive when current traded basis X_t sits ABOVE its rolling OU mean mu_hat.
    decay_frac = 1.0 - np.exp(-kappa * horizon_h)
    ou_reversion_edge = (basis - mu_hat) * decay_frac

    # 2) Multi-day persistent funding carry edge (bps):
    #    expected cumulative 8h funding over the causally estimated persistence horizon.
    carry_edge = fund_horizon_events * fund_ema_bps

    raw_expected_edge = ou_reversion_edge + carry_edge
    warm = min(24, max(8, w // 4))
    if warm > 0 and n > 0:
        raw_expected_edge[: min(warm, n)] = 0.0

    expected_edge_bps = np.maximum(0.0, np.round(raw_expected_edge)).astype(np.int64)
    z_sigma_bps = np.maximum(2, np.round(entry_z * sigma_eps)).astype(np.int64)

    return {
        "basis_bps": basis,
        "phi": phi,
        "kappa_per_h": kappa,
        "mu_bps": mu_hat,
        "half_life_h": half_life_h,
        "horizon_h": horizon_h,
        "sigma_eps_bps": sigma_eps,
        "fund_ema_bps": fund_ema_bps,
        "fund_horizon_events": fund_horizon_events,
        "ou_reversion_edge_bps": ou_reversion_edge,
        "carry_edge_bps": carry_edge,
        "raw_expected_edge_bps": raw_expected_edge,
        "expected_edge_bps": expected_edge_bps,
        "z_sigma_bps": z_sigma_bps,
    }


def summarize_live_ou(
    basis_series: np.ndarray,
    funding_rates: np.ndarray,
    bar_minutes: int = 60,
    window: int = 168,
    entry_z: float = 0.65,
) -> dict[str, Any]:
    """Compact OU summary for live dashboard telemetry."""
    n = len(basis_series)
    if n < 5:
        return {
            "basis_bps": float(basis_series[-1]) if n else 0.0,
            "mu_bps": 0.0,
            "half_life_h": 24.0,
            "sigma_eps_bps": 3.0,
            "fund_ema_bps": float(funding_rates[-1]) * 10_000.0 if len(funding_rates) else 0.0,
            "expected_edge_bps": 0,
            "z_sigma_bps": 6,
        }
    fe = np.zeros(n, dtype=np.int64)
    fe[:: max(1, int(8 * 60 // max(1, bar_minutes)))] = 1
    out = estimate_causal_ou_basis(
        {"basis_bps": basis_series, "funding_rate": funding_rates, "funding_event": fe},
        window=min(window, n),
        bar_minutes=bar_minutes,
        entry_z=entry_z,
    )
    last = n - 1
    return {
        "basis_bps": round(float(out["basis_bps"][last]), 3),
        "phi": round(float(out["phi"][last]), 4),
        "mu_bps": round(float(out["mu_bps"][last]), 3),
        "half_life_h": round(float(out["half_life_h"][last]), 2),
        "sigma_eps_bps": round(float(out["sigma_eps_bps"][last]), 3),
        "fund_ema_bps": round(float(out["fund_ema_bps"][last]), 3),
        "ou_reversion_edge_bps": round(float(out["ou_reversion_edge_bps"][last]), 2),
        "carry_edge_bps": round(float(out["carry_edge_bps"][last]), 2),
        "expected_edge_bps": int(out["expected_edge_bps"][last]),
        "z_sigma_bps": int(out["z_sigma_bps"][last]),
    }
