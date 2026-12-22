"""Strict causality (zero look-ahead) & fee-monotonicity honesty invariant tests."""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np

from near_rattle import alpha as alpha_mod
from near_rattle import backtest as bt
from near_rattle import config as cfg_mod
from near_rattle import indicators
from near_rattle.extractor import archive_loader


def test_indicators_and_alpha_strictly_causal(synth_pair):
    near, btc = synth_pair
    cfg = cfg_mod.SystemConfig()
    cutoff = 520

    feats_full = indicators.compute_all_features(near, cfg.alpha, btc_close=btc["close"])
    plan_full = alpha_mod.compute_gp_plan(feats_full, cfg.alpha, cfg.gp_execution, cfg.fees)

    # Wildly mutate ALL future bars strictly after `cutoff`
    near_mut = {k: v.copy() for k, v in near.items()}
    btc_mut = {k: v.copy() for k, v in btc.items()}
    near_mut["close"][cutoff + 1 :] *= 3.7
    near_mut["high"][cutoff + 1 :] *= 4.2
    near_mut["low"][cutoff + 1 :] *= 0.25
    near_mut["volume"][cutoff + 1 :] *= 15.0
    near_mut["funding_rate"][cutoff + 1 :] = 0.01
    btc_mut["close"][cutoff + 1 :] *= 0.3

    feats_mut = indicators.compute_all_features(near_mut, cfg.alpha, btc_close=btc_mut["close"])
    plan_mut = alpha_mod.compute_gp_plan(feats_mut, cfg.alpha, cfg.gp_execution, cfg.fees)

    for key in ("vol_bar", "mom_fast", "mom_slow", "resid_mom", "btc_beta", "ofi_z", "vpin", "er", "half_spread_bps", "funding_tilt", "regime_gate"):
        np.testing.assert_allclose(
            feats_full[key][: cutoff + 1],
            feats_mut[key][: cutoff + 1],
            rtol=0.0,
            atol=1e-12,
            equal_nan=True,
            err_msg=f"Look-ahead leak detected in indicator '{key}'",
        )
    np.testing.assert_array_equal(plan_full["aim_weight_bps"][: cutoff + 1], plan_mut["aim_weight_bps"][: cutoff + 1])
    np.testing.assert_array_equal(plan_full["band_bps"][: cutoff + 1], plan_mut["band_bps"][: cutoff + 1])


def test_backtest_prefix_causality(synth_pair):
    near, btc = synth_pair
    cfg = cfg_mod.SystemConfig()
    cutoff = 600

    res_full = bt.run_v3(near, cfg, btc_close=btc["close"])
    near_trunc = {k: v[: cutoff + 1].copy() for k, v in near.items()}
    btc_trunc = {k: v[: cutoff + 1].copy() for k, v in btc.items()}
    res_trunc = bt.run_v3(near_trunc, cfg, btc_close=btc_trunc["close"])

    np.testing.assert_allclose(res_full.equity[: cutoff + 1], res_trunc.equity, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(res_full.weights[: cutoff + 1], res_trunc.weights, rtol=0.0, atol=1e-12)


def test_higher_costs_never_help_fixed_signals(synth_pair):
    near, btc = synth_pair
    cfg_lo = cfg_mod.SystemConfig()
    cfg_hi = copy.deepcopy(cfg_lo)
    cfg_hi.fees = replace(cfg_lo.fees, maker_fee_bps=12, taker_fee_bps=30, impact_eta_bps=120)
    # Disable band dependence on fee so both runs hold the exact same weight trajectory
    r_lo = bt.run_v3(near, cfg_lo, btc_close=btc["close"], disable_gp_band=True)
    r_hi = bt.run_v3(near, cfg_hi, btc_close=btc["close"], disable_gp_band=True)
    assert r_hi.equity[-1] <= r_lo.equity[-1] + 1e-12


def test_aggregate_drops_incomplete_trailing_bar(synth_pair):
    near, _ = synth_pair
    sub = {k: v[:27].copy() for k, v in near.items()}  # 27 bars / factor 4 => 6 full bars, 3 trailing dropped
    agg = archive_loader.aggregate_bars(sub, factor=4, drop_incomplete=True)
    assert len(agg["close"]) == 6
    assert agg["open"][0] == sub["open"][0]
    assert agg["close"][-1] == sub["close"][23]
