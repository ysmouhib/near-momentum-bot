"""Causal Two-Scale Ornstein-Uhlenbeck (OU) Basis & Bayesian Funding-Hazard Planner.

Models two coupled market-neutral alpha sources on synchronized Spot + USD-M Perpetual data:
  1. Two-Scale Physical-Hour Traded Basis Mean-Reversion (Leung & Li 2015 / Bertram 2010):
       X_t = 10_000 * (P_perp_t - P_spot_t) / P_spot_t   (in bps)
     On sub-hourly data (`bar_minutes < 60`), causally de-noises microstructure bid-ask bounce
     via an exponential filter with physical half-life `fast_basis_halflife_hours` before fitting
     AR(1)/OU dynamics strictly over closed bars `[t-W+1 .. t]`:
       X_k = c + phi * X_{k-1} + eps_k,   kappa_t = -ln(phi_t) / dt_h,   mu_t = c_t / (1 - phi_t)
  2. Bayesian Beta-Geometric 8-Hour Perpetual Funding Persistence & Pre-Settlement Lock:
     Binance USD-M funding settles discretely every 8h (00:00, 08:00, 16:00 UTC).
     We causally track fast (`span=6`) and slow (`span=27`) settlement EWMAs plus a rolling
     Beta(alpha, beta) survival hazard of consecutive positive settlements over `hazard_window_events`,
     yielding a strictly causal expected survival horizon `H_fund_t` (in 8h events) and a
     pre-settlement lock flag (`1` within 2h of an 8h settlement when expected carry is positive).

Every output index `t` depends strictly on indices `0..t` (verified by prefix-truncation tests).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def causal_funding_ewma_and_persistence(
    funding_rate: np.ndarray,
    funding_event: np.ndarray,
    span_events: int = 6,
    slow_span_events: int = 27,
    hazard_window_events: int = 45,
    min_horizon_events: float = 18.0,
    max_horizon_events: float = 90.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal blended fast/slow 8h funding EWMA (bps) and Bayesian Beta-Geometric survival horizon."""
    n = len(funding_rate)
    ema_out = np.zeros(n, dtype=np.float64)
    hor_out = np.full(n, 42.0, dtype=np.float64)
    if n == 0:
        return ema_out, hor_out

    alpha_f = 2.0 / (max(1, span_events) + 1.0)
    alpha_s = 2.0 / (max(1, slow_span_events) + 1.0)
    ema_f = float(funding_rate[0]) * 10_000.0
    ema_s = ema_f
    initialized = False

    ev_hist: list[float] = []
    pos_hist: list[int] = []
    cur_hor = 42.0
    hw = max(12, int(hazard_window_events))

    for i in range(n):
        fr_bps = float(funding_rate[i]) * 10_000.0
        if int(funding_event[i]) == 1:
            if not initialized:
                ema_f = fr_bps
                ema_s = fr_bps
                initialized = True
            else:
                ema_f = alpha_f * fr_bps + (1.0 - alpha_f) * ema_f
                ema_s = alpha_s * fr_bps + (1.0 - alpha_s) * ema_s

            ev_hist.append(fr_bps)
            pos_hist.append(1 if fr_bps > 0.0 else 0)
            if len(ev_hist) > max(60, hw):
                ev_hist.pop(0)
                pos_hist.pop(0)

            # Combine AR(1) persistence with Beta-Geometric survival hazard
            ar_hor = cur_hor
            if len(ev_hist) >= 12:
                arr = np.asarray(ev_hist, dtype=np.float64)
                x0 = arr[:-1]
                x1 = arr[1:]
                vx = float(np.var(x0))
                if vx > 1e-8:
                    phi_f = float(np.clip(np.cov(x0, x1, ddof=0)[0, 1] / vx, 0.50, 0.985))
                    ar_hor = 1.0 / (1.0 - phi_f)

            tail_p = pos_hist[-hw:]
            # Beta(3, 1) weak prior on positive settlement probability -> hazard h = 1 - p_hat
            p_pos = (3.0 + float(sum(tail_p))) / (4.0 + float(len(tail_p)))
            bayes_hor = 1.0 / max(1.0 - min(p_pos, 0.985), 0.015)
            cur_hor = float(np.clip(0.55 * ar_hor + 0.45 * bayes_hor, min_horizon_events, max_horizon_events))
        elif not initialized:
            ema_f = fr_bps
            ema_s = fr_bps

        # Conservative blend: fast EWMA reacts swiftly to negative flips while slow EWMA dampens single-print noise
        ema_blend = min(ema_f, 0.70 * ema_f + 0.30 * ema_s) if ema_f < 0.0 else (0.75 * ema_f + 0.25 * ema_s)
        ema_out[i] = ema_blend
        hor_out[i] = cur_hor
    return ema_out, hor_out


def _causal_ewma(arr: np.ndarray, alpha: float) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    a = float(min(1.0, max(1e-5, alpha)))
    one_m = 1.0 - a
    cur = float(arr[0])
    out[0] = cur
    for i in range(1, n):
        cur = a * float(arr[i]) + one_m * cur
        out[i] = cur
    return out


def estimate_causal_ou_basis(
    bars: dict[str, np.ndarray],
    window: int = 168,
    bar_minutes: int = 60,
    funding_ema_events: int = 6,
    funding_slow_events: int = 27,
    hazard_window_events: int = 45,
    fast_basis_halflife_hours: float = 3.0,
    max_horizon_hours: float = 48.0,
    entry_z: float = 0.65,
) -> dict[str, np.ndarray]:
    """Strictly causal rolling two-scale AR(1)/OU basis & Bayesian funding-persistence estimation.

    Value at index `t` depends strictly on indices `0..t` (verified by prefix-truncation tests).
    """
    basis_raw = np.asarray(bars["basis_bps"], dtype=np.float64)
    fr = np.asarray(bars.get("funding_rate", np.zeros_like(basis_raw)), dtype=np.float64)
    ts = np.asarray(bars.get("timestamp", np.arange(len(basis_raw), dtype=np.int64) * int(bar_minutes * 60_000)), dtype=np.int64)
    fe = np.asarray(bars.get("funding_event", np.zeros(len(basis_raw), dtype=np.int64)), dtype=np.int64)
    n = len(basis_raw)
    dt_hours = float(bar_minutes) / 60.0

    # On sub-hourly bars (e.g. 1m), causally de-noise asynchronous bid-ask bounce before AR(1) fit
    if bar_minutes < 60 and fast_basis_halflife_hours > 0.0 and n > 0:
        alpha_denoise = 1.0 - math.exp(-math.log(2.0) * dt_hours / max(fast_basis_halflife_hours * 0.25, dt_hours))
        basis = _causal_ewma(basis_raw, alpha_denoise)
    else:
        basis = basis_raw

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
        fr,
        fe,
        span_events=funding_ema_events,
        slow_span_events=funding_slow_events,
        hazard_window_events=hazard_window_events,
    )

    # 1) Short-horizon OU basis dislocation convergence (bps)
    decay_frac = 1.0 - np.exp(-kappa * horizon_h)
    ou_reversion_edge = (basis - mu_hat) * decay_frac

    # 2) Multi-day persistent funding carry edge (bps)
    carry_edge = fund_horizon_events * fund_ema_bps

    raw_expected_edge = ou_reversion_edge + carry_edge
    warm = min(24, max(8, w // 4))
    if warm > 0 and n > 0:
        raw_expected_edge[: min(warm, n)] = 0.0

    # Pre-settlement lock (1 if within 2 hours of next 8h funding settlement AND positive expected carry)
    period_ms = 28_800_000
    rem_ms = (period_ms - (ts % period_ms)) % period_ms
    hours_to_settle = rem_ms.astype(np.float64) / 3_600_000.0
    pre_settle_lock = ((hours_to_settle <= 2.0) & (fund_ema_bps > 0.15)).astype(np.int64)

    expected_edge_bps = np.maximum(0.0, np.round(raw_expected_edge)).astype(np.int64)
    z_sigma_bps = np.maximum(2, np.round(entry_z * sigma_eps)).astype(np.int64)
    # Cross-sectional risk-adjusted carry score in integer bps (penalizing extreme basis vol)
    carry_score_bps = np.maximum(0.0, np.round(raw_expected_edge - 0.25 * sigma_eps)).astype(np.int64)

    return {
        "basis_bps": basis_raw,
        "basis_denoised_bps": basis,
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
        "pre_settle_lock": pre_settle_lock,
        "carry_score_bps": carry_score_bps,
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
            "pre_settle_lock": 0,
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
        "pre_settle_lock": int(out["pre_settle_lock"][last]),
    }
