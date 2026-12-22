"""Horizon-decomposed 4-pillar alpha & Garleanu-Pedersen aim-portfolio builder.

Maps causal indicator features into:
  - `aim_weight_bps`: Garleanu-Pedersen (2013) decay-weighted optimal target weight
  - `band_bps`: volatility-and-cost-adaptive no-trade half-band
  - `urgency_bps`: signal urgency governing passive Maker vs aggressive Taker choice
"""

from __future__ import annotations

import math

import numpy as np

from . import indicators, kernel_py


def compute_gp_plan(
    features: dict[str, np.ndarray],
    alpha_p,
    gp_p,
    fee_p,
    bar_minutes: int = 60,
    enable_tsmom: bool = True,
    enable_resid: bool = True,
    enable_ofi: bool = True,
    enable_funding: bool = True,
    enable_soft_gate: bool = True,
) -> dict[str, np.ndarray]:
    """Compute causal per-bar GP aim weights, dynamic no-trade bands, and urgency."""
    vol = features["vol_bar"]
    n = len(vol)
    bpy = indicators.bars_per_year(bar_minutes)
    sqrt_bpy = math.sqrt(bpy)

    # Volatility-targeted risk budget per bar in [0, 1]
    ann_vol = vol * sqrt_bpy
    valid_vol = np.isfinite(ann_vol) & (ann_vol > 1e-6)
    vol_budget = np.where(valid_vol, np.minimum(1.0, gp_p.target_ann_vol / np.where(valid_vol, ann_vol, 1.0)), 0.0)

    # Garleanu-Pedersen horizon decay shrinkage factors: 1 / (1 + lambda * phi_k)
    lam = float(gp_p.cost_aversion_lambda)
    s_fast = 1.0 / (1.0 + lam * float(alpha_p.phi_fast))
    s_med = 1.0 / (1.0 + lam * float(alpha_p.phi_med))
    s_slow = 1.0 / (1.0 + lam * float(alpha_p.phi_slow))

    # Extract pillars (zero out disabled pillars cleanly for ablation studies)
    f_ofi = np.where(np.isfinite(features["ofi_z"]), features["ofi_z"] / 3.0, 0.0) if enable_ofi else np.zeros(n)
    f_fast_mom = np.where(np.isfinite(features["mom_fast"]), features["mom_fast"], 0.0) if enable_tsmom else np.zeros(n)
    f_med_mom = np.where(np.isfinite(features["mom_med"]), features["mom_med"], 0.0) if enable_tsmom else np.zeros(n)
    f_slow_mom = np.where(np.isfinite(features["mom_slow"]), features["mom_slow"], 0.0) if enable_tsmom else np.zeros(n)
    f_bo = np.where(np.isfinite(features["breakout"]), features["breakout"], 0.0) if enable_tsmom else np.zeros(n)
    f_resid = np.where(np.isfinite(features["resid_mom"]), features["resid_mom"], 0.0) if enable_resid else np.zeros(n)
    f_fund = np.where(np.isfinite(features["funding_tilt"]), features["funding_tilt"], 0.0) if enable_funding else np.zeros(n)

    # Group by alpha-decay horizon
    fast_comp = alpha_p.w_ofi * f_ofi + 0.15 * alpha_p.w_tsmom * f_fast_mom
    med_comp = 0.45 * alpha_p.w_tsmom * (0.65 * f_med_mom + 0.35 * f_bo) + alpha_p.w_resid * f_resid
    slow_comp = 0.40 * alpha_p.w_tsmom * f_slow_mom + alpha_p.w_funding * f_fund

    # Normalize by active shrinkage weight sum so ablations stay comparable in scale
    norm = (
        (alpha_p.w_ofi * s_fast if enable_ofi else 0.0)
        + (alpha_p.w_tsmom * (0.15 * s_fast + 0.45 * s_med + 0.40 * s_slow) if enable_tsmom else 0.0)
        + (alpha_p.w_resid * s_med if enable_resid else 0.0)
        + (alpha_p.w_funding * s_slow if enable_funding else 0.0)
    )
    norm = max(norm, 1e-6)

    raw_conviction = np.clip((s_fast * fast_comp + s_med * med_comp + s_slow * slow_comp) / norm, -1.0, 1.0)
    gate = features["regime_gate"] if enable_soft_gate else np.where(np.isfinite(features["trend_ma"]), 1.0, np.nan)
    warm = np.isfinite(gate) & valid_vol
    conviction = np.where(warm, raw_conviction * np.where(warm, gate, 0.0), 0.0)

    # Long-only spot maps positive conviction [0, 1] * vol_budget -> [0, max_weight_bps]
    # (conviction <= 0 targets 0 weight; symmetric perp uses signed conviction in backtest.py)
    aim_frac = np.clip(conviction, 0.0, 1.0) * vol_budget
    aim_weight_bps = np.clip(
        np.rint(aim_frac * kernel_py.BPS_SCALE).astype(np.int64),
        0,
        int(gp_p.max_weight_bps),
    )

    # Dynamic L1/L2 no-trade half-band: widens with execution cost, narrows with vol^2
    # Scaled cleanly into [min_band_bps, max_band_bps]
    spread_bps = features["half_spread_bps"]
    c1_bps = fee_p.maker_fee_bps + spread_bps + fee_p.miss_penalty_bps
    vol_bps = np.where(valid_vol, np.clip(vol * 10_000.0, 15.0, 800.0), 100.0)
    # Dimensionless band ratio: kappa * c1_bps / (vol_bps / 50)
    band_raw = gp_p.band_kappa * c1_bps * (65.0 / np.maximum(vol_bps, 20.0)) * 25.0
    band_bps = np.clip(
        np.rint(band_raw).astype(np.int64),
        int(gp_p.min_band_bps),
        int(gp_p.max_band_bps),
    )

    # Signal urgency in [0, 10000]: driven by fast-horizon shock + VPIN toxicity
    vpin = np.where(np.isfinite(features["vpin"]), features["vpin"], 0.3)
    fast_mag = np.abs(f_ofi) * 0.5 + np.abs(f_fast_mom) * 0.5
    urgency_frac = np.clip(0.35 * fast_mag + 0.65 * vpin, 0.0, 1.0)
    urgency_bps = np.clip(np.rint(urgency_frac * kernel_py.BPS_SCALE).astype(np.int64), 0, kernel_py.BPS_SCALE)

    return {
        "conviction": conviction,
        "vol_budget": vol_budget,
        "aim_weight_bps": aim_weight_bps,
        "band_bps": band_bps,
        "urgency_bps": urgency_bps,
        "warm": warm,
    }
