"""Combinatorially Purged Cross-Validation (CPCV), PBO, DSR, BTC-Regime Neutrality
Attribution, and Head-to-Head Delta-Neutral vs Legacy Trend Ablation Suite.
"""

from __future__ import annotations

import copy
import itertools
import math
from dataclasses import replace
from typing import Any

import numpy as np

from . import backtest as bt
from . import indicators, stats

NOISE_VERDICT = "NOT DISTINGUISHABLE FROM NOISE"
ESTABLISHED_VERDICT = "STATISTICALLY DISTINGUISHABLE FROM NOISE (PROVISIONAL)"

# Compact pre-registered 12-cell CPCV grid for Market-Neutral OU Basis + GLFT (3 x 2 x 2)
CPCV_ARB_GRID: dict[str, list[Any]] = {
    "entry_z": [0.35, 0.65, 1.0],
    "hysteresis_bps": [18, 24],
    "safety_margin_bps": [2, 6],
}

# Retained legacy directional grid
CPCV_GRID: dict[str, list[Any]] = {
    "cost_aversion_lambda": [2.0, 3.5, 5.0],
    "band_kappa": [1.0, 1.8],
    "trade_rate_bps": [4000, 7000],
}


def _grid_combos(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(grid.keys())
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def _with_arb(cfg, combo: dict[str, Any]):
    out = copy.copy(cfg)
    out.basis_arb = replace(cfg.basis_arb, **combo)
    return out


def _with_gp(cfg, combo: dict[str, Any]):
    out = copy.copy(cfg)
    out.gp_execution = replace(cfg.gp_execution, **combo)
    return out


def btc_regime_labels(btc_bars: dict[str, np.ndarray] | None, er_window: int = 48, trend_window: int = 200) -> np.ndarray | None:
    """Causal BTC regime labels ('up', 'chop', 'down', 'unlabelled'), lagged 1 bar for attribution."""
    if btc_bars is None:
        return None
    c = np.asarray(btc_bars["close"], dtype=np.float64)
    er = indicators.efficiency_ratio(c, er_window)
    ma = indicators.sma(c, trend_window)
    n = len(c)
    raw = np.full(n, "unlabelled", dtype=object)
    for i in range(n):
        if math.isfinite(er[i]) and math.isfinite(ma[i]):
            if er[i] < 0.20:
                raw[i] = "chop"
            elif c[i] > ma[i]:
                raw[i] = "up"
            else:
                raw[i] = "down"
    lagged = np.full(n, "unlabelled", dtype=object)
    if n > 1:
        lagged[1:] = raw[:-1]
    return lagged


def attribute_by_btc_regime(bar_returns: np.ndarray, regime_lagged: np.ndarray | None, bar_minutes: int) -> dict[str, dict[str, float | int]]:
    if regime_lagged is None or len(regime_lagged) != len(bar_returns):
        return {}
    sh_fn = stats.sharpe_stat(bar_minutes)
    out: dict[str, dict[str, float | int]] = {}
    n = len(bar_returns)
    for label in ("up", "chop", "down"):
        mask = regime_lagged == label
        sub = bar_returns[mask]
        tot = float(np.prod(1.0 + sub) - 1.0) if len(sub) else 0.0
        out[label] = {
            "n_bars": int(len(sub)),
            "share": round(len(sub) / max(1, n), 4),
            "total_return": round(tot, 6),
            "sharpe": round(sh_fn(sub), 3) if len(sub) > 1 else 0.0,
        }
    return out


def cpcv_evaluate(
    bars: dict[str, np.ndarray],
    cfg,
    btc_close: np.ndarray | None = None,
    grid: dict[str, list[Any]] | None = None,
    strategy: str | None = None,
) -> dict[str, Any]:
    """Combinatorially Purged Cross-Validation (Lopez de Prado 2018) + PBO + DSR."""
    use_arb = (strategy == "delta_neutral_ou_glft") or (strategy is None and cfg.mode == "delta_neutral_ou_glft")
    if grid is not None and strategy is None:
        gp_fields = set(cfg.gp_execution.__dataclass_fields__)
        if grid and set(grid.keys()).issubset(gp_fields):
            use_arb = False
    grid = grid or (CPCV_ARB_GRID if use_arb else CPCV_GRID)
    combos = _grid_combos(grid)
    n_cfg = len(combos)
    n_bars = len(bars["close"])
    warm = min(max(48, int(cfg.basis_arb.ou_window_bars // 2)) if use_arb else indicators.warmup_bars(cfg.alpha), max(0, n_bars // 4))
    usable = n_bars - warm
    n_groups = int(cfg.validation.n_groups)
    k_test = int(cfg.validation.k_test_groups)
    purge = int(cfg.validation.purge_bars)
    embargo = int(cfg.validation.embargo_bars)

    if usable < n_groups * 40:
        raise ValueError(f"Insufficient usable bars ({usable}) for CPCV with N={n_groups} groups")

    combo_rets = np.zeros((n_cfg, n_bars), dtype=np.float64)
    for c_idx, combo in enumerate(combos):
        if use_arb:
            res = bt.run_delta_neutral_arb(bars, _with_arb(cfg, combo), btc_close=btc_close)
        else:
            res = bt.run_v3(bars, _with_gp(cfg, combo), btc_close=btc_close)
        combo_rets[c_idx] = res.bar_returns

    edges = np.linspace(warm, n_bars, n_groups + 1, dtype=int)
    groups = [(int(edges[g]), int(edges[g + 1])) for g in range(n_groups)]
    splits = list(itertools.combinations(range(n_groups), k_test))
    n_splits = len(splits)
    sh_fn = stats.sharpe_stat(cfg.bar_minutes)
    bpy = indicators.bars_per_year(cfg.bar_minutes)

    is_scores = np.zeros((n_splits, n_cfg), dtype=np.float64)
    oos_scores = np.zeros((n_splits, n_cfg), dtype=np.float64)
    n_paths = (n_splits * k_test) // n_groups
    group_path_cursor = [0] * n_groups
    path_returns = [np.zeros(usable, dtype=np.float64) for _ in range(n_paths)]

    for s_idx, test_groups in enumerate(splits):
        test_mask = np.zeros(n_bars, dtype=bool)
        train_mask = np.zeros(n_bars, dtype=bool)
        train_mask[warm:] = True

        for g in test_groups:
            a, b = groups[g]
            test_mask[a:b] = True
            train_mask[max(warm, a - purge) : min(n_bars, b + embargo)] = False

        for c_idx in range(n_cfg):
            tr_r = combo_rets[c_idx, train_mask]
            te_r = combo_rets[c_idx, test_mask]
            is_scores[s_idx, c_idx] = sh_fn(tr_r) if len(tr_r) > 5 else 0.0
            oos_scores[s_idx, c_idx] = sh_fn(te_r) if len(te_r) > 5 else 0.0

        top_k = min(3, n_cfg)
        top_idx = np.argsort(-is_scores[s_idx])[:top_k]
        ens_ret = combo_rets[top_idx].mean(axis=0)
        for g in test_groups:
            a, b = groups[g]
            p_id = group_path_cursor[g]
            if p_id < n_paths:
                path_returns[p_id][a - warm : b - warm] = ens_ret[a:b]
                group_path_cursor[g] += 1

    path_sharpes = [sh_fn(p) for p in path_returns]
    path_totals = [float(np.prod(1.0 + p) - 1.0) for p in path_returns]
    path_mdds = [stats.max_drawdown_stat(p) for p in path_returns]
    pbo_info = stats.compute_pbo(is_scores, oos_scores)

    med_path_idx = int(np.argsort(path_sharpes)[len(path_sharpes) // 2])
    rep_oos = path_returns[med_path_idx]
    sh_pt, sh_lo, sh_hi = stats.bootstrap_ci(
        rep_oos, sh_fn, n_boot=cfg.validation.bootstrap_n, block=cfg.validation.bootstrap_block, seed=cfg.validation.bootstrap_seed
    )
    ann_pt, ann_lo, ann_hi = stats.bootstrap_ci(
        rep_oos, stats.ann_return_stat(cfg.bar_minutes), n_boot=cfg.validation.bootstrap_n, block=cfg.validation.bootstrap_block, seed=cfg.validation.bootstrap_seed
    )
    dd_pt, dd_lo, dd_hi = stats.bootstrap_ci(
        rep_oos, stats.max_drawdown_stat, n_boot=cfg.validation.bootstrap_n, block=cfg.validation.bootstrap_block, seed=cfg.validation.bootstrap_seed
    )

    per_bar_sr = sh_pt / math.sqrt(bpy)
    trial_per_bar_srs = [sh_fn(combo_rets[c, warm:]) / math.sqrt(bpy) for c in range(n_cfg)]
    dsr_info = stats.deflated_sharpe(
        sr=per_bar_sr,
        n_obs=len(rep_oos),
        trial_sharpes=trial_per_bar_srs,
        skew=stats.skewness(rep_oos),
        kurt=stats.kurtosis(rep_oos),
        n_trials=stats.TRIALS_TRIED,
    )
    dsr_info["sr_star_ann"] = round(dsr_info["sr_star"] * math.sqrt(bpy), 3)

    base_res = bt.run_delta_neutral_arb(bars, cfg, btc_close=btc_close) if use_arb else bt.run_v3(bars, cfg, btc_close=btc_close)
    n_eff = stats.decision_clusters(base_res.trades).n_eff
    e_mon = stats.evalue_monitor(rep_oos)

    reasons = []
    if sh_lo <= 0.0:
        reasons.append("Sharpe 95% bootstrap CI includes zero")
    if ann_lo <= 0.0:
        reasons.append("Annualized return 95% CI includes zero")
    if dsr_info["dsr"] < 0.95:
        reasons.append(f"DSR P(SR > SR*) = {dsr_info['dsr']:.3f} < 0.95 after charging {dsr_info['n_trials']} trials")
    if pbo_info["pbo"] > 0.25:
        reasons.append(f"CPCV PBO = {pbo_info['pbo']:.1%} > 25% overfitting threshold")
    if n_eff < 15:
        reasons.append(f"Independent decision clusters N_eff = {n_eff} is thin")

    verdict = ESTABLISHED_VERDICT if not reasons else NOISE_VERDICT

    return {
        "strategy": "delta_neutral_ou_glft" if use_arb else "legacy_trend_v3",
        "n_groups": n_groups,
        "k_test_groups": k_test,
        "n_splits": n_splits,
        "n_paths": n_paths,
        "purge_bars": purge,
        "embargo_bars": embargo,
        "n_configs": n_cfg,
        "n_obs_oos": len(rep_oos),
        "n_eff": n_eff,
        "btc_beta": float(base_res.metrics.get("btc_beta", 0.0)),
        "path_sharpes": [round(x, 3) for x in path_sharpes],
        "path_totals": [round(x, 4) for x in path_totals],
        "path_mdds": [round(x, 4) for x in path_mdds],
        "sharpe_ci": [round(sh_pt, 3), round(sh_lo, 3), round(sh_hi, 3)],
        "ann_return_ci": [round(ann_pt, 4), round(ann_lo, 4), round(ann_hi, 4)],
        "max_dd_ci": [round(dd_pt, 4), round(dd_lo, 4), round(dd_hi, 4)],
        "dsr": dsr_info,
        "pbo": pbo_info,
        "e_value": e_mon,
        "verdict": verdict,
        "verdict_reasons": reasons,
    }


def run_ablation_suite(
    bars: dict[str, np.ndarray],
    cfg,
    btc_close: np.ndarray | None = None,
    context_bars_map: dict[str, dict[str, np.ndarray]] | None = None,
) -> list[dict[str, Any]]:
    """Head-to-head ablation proving why Market-Neutral OU Basis + GLFT beats Directional Trend."""
    variants: list[tuple[str, Any]] = [
        ("1. Legacy Directional Trend (v2 Donchian/EMA)", lambda: bt.run_v2_baseline(bars, bar_minutes=cfg.bar_minutes, btc_close=btc_close)),
        ("2. v1 Multi-Horizon Directional GP Trend", lambda: bt.run_v3(bars, cfg, btc_close=btc_close)),
        ("3. Naive Static Cash-and-Carry (Always-On Taker 1x)", lambda: bt.run_delta_neutral_arb(bars, cfg, btc_close=btc_close, force_taker_only=True, static_always_on=True)),
        ("4. OU Basis Double-Stopping (Dual-Taker Execution)", lambda: bt.run_delta_neutral_arb(bars, cfg, btc_close=btc_close, force_taker_only=True)),
        ("5. OU Basis + GLFT Passive L2 Quoting (Single-Asset)", lambda: bt.run_delta_neutral_arb(bars, cfg, btc_close=btc_close)),
    ]
    if context_bars_map and len(context_bars_map) >= 2:
        variants.append(
            ("6. Full 4-Asset Cross-Sectional OU Basis + GLFT + Margin Guard", lambda: bt.run_multi_asset_arb(context_bars_map, cfg))
        )
    else:
        variants.append(
            ("6. OU Basis + GLFT + Risk Overlay Guard (Single-Asset)", lambda: bt.run_delta_neutral_arb(bars, cfg, btc_close=btc_close, overlay_enabled=True))
        )

    rows = []
    for name, fn in variants:
        res = fn()
        m = res.metrics
        wf = res.waterfall
        total_drag = (
            (wf.exchange_fee_drag + wf.spread_drag + wf.sqrt_impact_drag + wf.adverse_sel_drag)
            if wf
            else 0.0
        )
        rows.append({
            "variant": name,
            "total_return": round(float(m.get("total_return", 0.0)), 4),
            "ann_return": round(float(m.get("ann_return", 0.0)), 4),
            "gross_return": round(float(m.get("gross_return", 0.0)), 4),
            "funding_carry_net": round(float(m.get("funding_carry_net", 0.0)), 4),
            "basis_convergence_pnl": round(float(m.get("basis_convergence_pnl", 0.0)), 4),
            "total_cost_drag": round(float(total_drag), 4),
            "sharpe": round(float(m.get("sharpe", 0.0)), 3),
            "max_drawdown": round(float(m.get("max_drawdown", 0.0)), 4),
            "btc_beta": round(float(m.get("btc_beta", 0.0)), 4),
            "exposure": round(float(m.get("exposure", 0.0)), 4),
            "turnover": round(float(m.get("turnover", 0.0)), 2),
            "maker_share": round(float(m.get("maker_fill_share", 0.0)), 3),
            "band_saves": int(m.get("no_trade_band_saves", 0)),
            "n_eff": stats.decision_clusters(res.trades).n_eff,
            "corr_bh": round(float(m.get("corr_buy_hold", 0.0)), 3),
        })
    return rows
