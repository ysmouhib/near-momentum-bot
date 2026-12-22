"""Unit tests for CPCV, PBO, Deflated Sharpe, Wilson CIs, E-Value monitor, and v2 Ablation."""

from __future__ import annotations

import numpy as np

from near_rattle import config as cfg_mod
from near_rattle import stats, validation


def test_pbo_and_dsr_and_evalue():
    rng = np.random.default_rng(123)
    is_m = rng.standard_normal((15, 12))
    oos_m = rng.standard_normal((15, 12))
    pbo = stats.compute_pbo(is_m, oos_m)
    assert 0.0 <= pbo["pbo"] <= 1.0
    assert pbo["n_splits"] == 15

    d_small = stats.deflated_sharpe(0.03, 2000, [0.01, 0.02, 0.03, 0.00], n_trials=4)
    d_large = stats.deflated_sharpe(0.03, 2000, [0.01, 0.02, 0.03, 0.00], n_trials=257)
    assert d_large["sr_star"] > d_small["sr_star"]
    assert d_large["dsr"] <= d_small["dsr"]

    pos = np.full(100, 0.01)
    ev_pos = stats.evalue_monitor(pos)
    assert ev_pos["e_value"] > 2.0


def test_cpcv_and_ablation_end_to_end(synth_pair):
    near, btc = synth_pair
    cfg = cfg_mod.SystemConfig()
    cfg.validation.bootstrap_n = 200
    cfg.validation.purge_bars = 24
    cfg.validation.embargo_bars = 12

    # 1. Default v2 Market-Neutral OU Basis + GLFT CPCV grid
    cpcv_arb = validation.cpcv_evaluate(
        near,
        cfg,
        btc_close=btc["close"],
        grid={"entry_z": [0.35, 0.75], "hysteresis_bps": [4, 8]},
    )
    assert cpcv_arb["strategy"] == "delta_neutral_ou_glft"
    assert cpcv_arb["n_splits"] == 15  # C(6, 2)
    assert cpcv_arb["n_paths"] == 5    # 15 * 2 / 6
    assert len(cpcv_arb["path_sharpes"]) == 5
    assert cpcv_arb["verdict"] in (validation.NOISE_VERDICT, validation.ESTABLISHED_VERDICT)

    # 2. Legacy GP grid auto-detection backward compatibility
    cpcv_legacy = validation.cpcv_evaluate(
        near,
        cfg,
        btc_close=btc["close"],
        grid={"cost_aversion_lambda": [2.0, 4.0], "band_kappa": [1.0, 1.8]},
    )
    assert cpcv_legacy["strategy"] == "legacy_trend_v3"

    # 3. 6-row Delta-Neutral vs Legacy Trend ablation suite
    ab = validation.run_ablation_suite(near, cfg, btc_close=btc["close"])
    assert len(ab) == 6
    assert "Legacy Directional Trend" in ab[0]["variant"]
    assert "OU Basis" in ab[4]["variant"]
