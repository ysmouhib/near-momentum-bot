"""Event-driven exact per-bar MTM backtester delegating execution to the Rattle kernel.

Supports:
  1. `run_delta_neutral_arb(...)`: PRIMARY v2 Market-Neutral Engine — Delta-Neutral
     Spot-Perpetual OU Basis + Discrete 8h Funding Carry + GLFT L2 Optimal Quoting +
     50/50 Dual-Wallet Collateral & +90% Spike Margin Guard, executed through the
     formally verified fixed-point Rattle/AnTT kernel (`MarginSafety.antt` / `lib.rt`).
  2. `run_multi_asset_arb(...)`: 4-Asset Cross-Sectional Portfolio (`NEAR/ETH/SOL/BTC`)
     allocating dual-wallet capital dynamically across pairs by risk-adjusted OU carry.
  3. `run_v3(...)` and `run_v2_baseline(...)`: Retained strictly as legacy directional
     trend ablation baselines for honest head-to-head comparison.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import alpha as alpha_mod
from . import basis_ou, fees as fees_mod, glft_mm, indicators, kernel_py


@dataclass
class TradeEvent:
    entry_bar: int
    exit_bar: int
    entry_ts: int
    exit_ts: int
    entry_price: float
    exit_price: float
    avg_weight: float
    gross_pct: float
    net_pct: float
    weighted_net: float
    bars_held: int
    reason_out: str
    maker_fills: int = 0
    taker_fills: int = 0


@dataclass
class CostWaterfall:
    gross_return: float
    exchange_fee_drag: float
    spread_drag: float
    sqrt_impact_drag: float
    adverse_sel_drag: float
    funding_carry_net: float
    net_return: float
    maker_fill_share: float
    no_trade_band_saves: int
    rebalance_count: int
    turnover_total: float
    basis_convergence_pnl: float = 0.0
    spot_leg_fee_drag: float = 0.0
    perp_leg_fee_drag: float = 0.0
    glft_maker_savings: float = 0.0
    funding_events_earned: int = 0
    margin_guard_triggers: int = 0


@dataclass
class BacktestResult:
    equity: np.ndarray
    bar_returns: np.ndarray
    weights: np.ndarray
    aim_weights: np.ndarray
    band_half_widths: np.ndarray
    exec_modes: np.ndarray        # -1 = hold/no-trade, 0 = maker, 1 = taker
    trades: list[TradeEvent] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    waterfall: CostWaterfall | None = None
    extras: dict[str, np.ndarray] = field(default_factory=dict)


def _compute_metrics(
    bar_returns: np.ndarray,
    weights: np.ndarray,
    close: np.ndarray,
    trades: list[TradeEvent],
    bar_minutes: int,
    turnover_total: float,
    waterfall: CostWaterfall | None = None,
    btc_close: np.ndarray | None = None,
) -> dict[str, Any]:
    bpy = indicators.bars_per_year(bar_minutes)
    n = len(bar_returns)
    equity = np.cumprod(1.0 + bar_returns) if n else np.array([1.0])
    run_max = np.maximum.accumulate(equity)
    dd = equity / np.maximum(run_max, 1e-12) - 1.0
    max_dd = float(dd.min()) if n else 0.0

    mu = float(bar_returns.mean()) if n else 0.0
    sd = float(bar_returns.std()) if n else 0.0
    neg = bar_returns[bar_returns < 0.0]
    sd_down = float(neg.std()) if len(neg) > 1 else 0.0

    if n > 0 and equity[-1] > 0.0:
        ann_ret = float(math.expm1(math.log(float(equity[-1])) * bpy / n))
    else:
        ann_ret = -1.0 if n > 0 else 0.0

    sharpe = (mu / sd * math.sqrt(bpy)) if sd > 1e-12 else 0.0
    sortino = (mu / sd_down * math.sqrt(bpy)) if sd_down > 1e-12 else 0.0
    calmar = (ann_ret / abs(max_dd)) if max_dd < -1e-9 else 0.0
    bh = float(close[-1] / close[0] - 1.0) if n > 1 and close[0] > 0 else 0.0
    bh_rets = np.zeros(n, dtype=np.float64)
    if n > 1:
        bh_rets[1:] = close[1:] / np.maximum(close[:-1], 1e-12) - 1.0
    bh_sd = float(bh_rets.std())
    bh_sharpe = (float(bh_rets.mean()) / bh_sd * math.sqrt(bpy)) if bh_sd > 1e-12 else 0.0
    corr_bh = 0.0
    if sd > 1e-12 and bh_sd > 1e-12:
        corr_bh = float(np.corrcoef(bar_returns, bh_rets)[0, 1])

    # Realized BTC Beta (key market-neutrality diagnostic!)
    btc_beta = 0.0
    if btc_close is not None and len(btc_close) == n and n > 2:
        btc_r = np.zeros(n, dtype=np.float64)
        btc_r[1:] = btc_close[1:] / np.maximum(btc_close[:-1], 1e-12) - 1.0
        bv = float(np.var(btc_r))
        if bv > 1e-14:
            btc_beta = float(np.cov(bar_returns, btc_r, ddof=0)[0, 1] / bv)
    elif bh_sd > 1e-12:
        bv = float(np.var(bh_rets))
        if bv > 1e-14:
            btc_beta = float(np.cov(bar_returns, bh_rets, ddof=0)[0, 1] / bv)

    m: dict[str, Any] = {
        "n_bars": n,
        "total_return": float(equity[-1] - 1.0),
        "ann_return": ann_ret,
        "ann_vol": sd * math.sqrt(bpy),
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "exposure": float((weights > 0.0).mean()) if n else 0.0,
        "avg_weight": float(weights.mean()) if n else 0.0,
        "turnover": float(turnover_total),
        "buy_hold": bh,
        "buy_hold_sharpe": bh_sharpe,
        "corr_buy_hold": corr_bh,
        "btc_beta": round(btc_beta, 4),
        "n_trades": len(trades),
    }
    if trades:
        wnets = np.array([t.weighted_net for t in trades], dtype=np.float64)
        gross_w = np.array([t.gross_pct * t.avg_weight for t in trades], dtype=np.float64)
        wins = wnets[wnets > 0.0]
        losses = wnets[wnets <= 0.0]
        gl = float(abs(losses.sum()))
        m.update({
            "win_rate": float(len(wins) / len(wnets)),
            "expectancy_weighted": float(wnets.mean()),
            "expectancy_gross": float(gross_w.mean()),
            "cost_drag": float(gross_w.mean() - wnets.mean()),
            "profit_factor": float(wins.sum() / gl) if gl > 1e-12 else (999.99 if wins.sum() > 0 else 0.0),
            "avg_bars_held": float(np.mean([t.bars_held for t in trades])),
        })
    else:
        m.update({
            "win_rate": 0.0, "expectancy_weighted": 0.0, "expectancy_gross": 0.0,
            "cost_drag": 0.0, "profit_factor": 0.0, "avg_bars_held": 0.0,
        })
    if waterfall is not None:
        m.update({
            "gross_return": waterfall.gross_return,
            "exchange_fee_drag": waterfall.exchange_fee_drag,
            "spread_drag": waterfall.spread_drag,
            "sqrt_impact_drag": waterfall.sqrt_impact_drag,
            "adverse_sel_drag": waterfall.adverse_sel_drag,
            "funding_carry_net": waterfall.funding_carry_net,
            "basis_convergence_pnl": waterfall.basis_convergence_pnl,
            "spot_leg_fee_drag": waterfall.spot_leg_fee_drag,
            "perp_leg_fee_drag": waterfall.perp_leg_fee_drag,
            "glft_maker_savings": waterfall.glft_maker_savings,
            "funding_events_earned": waterfall.funding_events_earned,
            "margin_guard_triggers": waterfall.margin_guard_triggers,
            "maker_fill_share": waterfall.maker_fill_share,
            "no_trade_band_saves": waterfall.no_trade_band_saves,
            "rebalance_count": waterfall.rebalance_count,
        })
    return m


def run_delta_neutral_arb(
    bars: dict[str, np.ndarray],
    cfg,
    btc_close: np.ndarray | None = None,
    bar_minutes: int | None = None,
    force_taker_only: bool = False,
    static_always_on: bool = False,
    use_native_rattle: bool = False,
    max_weight_bps_override: int | None = None,
    entry_z_override: float | None = None,
    hysteresis_bps_override: int | None = None,
    safety_bps_override: int | None = None,
    overlay_enabled: bool = False,
) -> BacktestResult:
    """Run Market-Neutral Delta-Neutral OU Basis + GLFT L2 Arbitrage through the Rattle kernel.

    Dual-Wallet Accounting (100% consistent with `DeltaNeutral.antt` & `MarginSafety.antt`):
      - Total capital is split 50/50 between Spot wallet and USD-M Perp Margin wallet.
      - `weight_bps` represents the active hedged pair notional as a fraction of total equity,
        strictly capped at `<= 5000` bps (e.g., `4500` bps = 45% Spot long + 45% Perp short,
        i.e., `90%` total dual-wallet capital deployment at `<= 1x` unlevered Perp margin!).
      - Spot price direction cancels identically; hedged pair earns:
          (a) Exact traded basis convergence: `w * (r_spot - r_perp)`
          (b) Discrete 8-hour funding settlements ONLY on `funding_event[i] == 1`: `+w * funding_rate[i]`
          (c) Minus exact dual-leg friction (`spot_cost + perp_cost`) on turnover `|w_t - w_{t-1}|`.
    """
    bm = int(bar_minutes or cfg.bar_minutes)
    o = np.asarray(bars["open"], dtype=np.float64)
    h = np.asarray(bars["high"], dtype=np.float64)
    lo = np.asarray(bars["low"], dtype=np.float64)
    c = np.asarray(bars["close"], dtype=np.float64)
    pc = np.asarray(bars.get("perp_close", c * (1.0 + np.asarray(bars.get("basis_bps", np.zeros_like(c))) / 10_000.0)), dtype=np.float64)
    v = np.asarray(bars["volume"], dtype=np.float64)
    tb = np.asarray(bars.get("taker_buy_volume", v * 0.5), dtype=np.float64)
    ts = np.asarray(bars["timestamp"], dtype=np.int64)
    fr = np.asarray(bars.get("funding_rate", np.zeros_like(c)), dtype=np.float64)
    fe = np.asarray(bars.get("funding_event", ((ts % 28_800_000) == 0).astype(np.int64)), dtype=np.int64)
    n = len(c)
    if n < 4:
        empty = np.zeros(n, dtype=np.float64)
        return BacktestResult(np.ones(n), empty, empty, empty, empty, np.full(n, -1), [], {})

    arb_p = cfg.basis_arb
    glft_p = cfg.glft
    # Scale OU window for 1m high-frequency data (keep ~12h = 720 bars on 1m vs 168 bars on 1h)
    ou_win = arb_p.ou_window_bars if bm >= 60 else max(180, min(720, arb_p.ou_window_bars * 4))
    entry_z = float(arb_p.entry_z if entry_z_override is None else entry_z_override)
    hyst = int(arb_p.hysteresis_bps if hysteresis_bps_override is None else hysteresis_bps_override)
    safety = int(arb_p.safety_margin_bps if safety_bps_override is None else safety_bps_override)
    max_w = min(5000, int(arb_p.per_asset_cap_bps if max_weight_bps_override is None else max_weight_bps_override))

    ou = basis_ou.estimate_causal_ou_basis(
        bars,
        window=ou_win,
        bar_minutes=bm,
        funding_ema_events=arb_p.funding_ema_events,
        max_horizon_hours=arb_p.max_horizon_hours,
        entry_z=entry_z,
    )
    yz_vol = indicators.yang_zhang_vol(o, h, lo, c, min(48, max(12, n // 10)))
    _, vpin = indicators.structural_ofi_and_vpin(c, h, lo, v, tb, 24, 36)
    hs_est = indicators.abdi_ranaldo_spread_bps(h, lo, c, window=24, floor_bps=float(glft_p.base_half_spread_bps))
    costs = glft_mm.vector_dual_leg_costs(bars, yz_vol, vpin, hs_est, glft_p, cfg.fees, force_taker_only=force_taker_only)

    acfg = kernel_py.ArbCfg(
        max_weight_bps=max_w,
        trade_rate_bps=kernel_py.BPS_SCALE if static_always_on else int(arb_p.trade_rate_bps),
        band_bps=0 if static_always_on else int(arb_p.band_bps),
        max_passive_urgency_bps=0 if force_taker_only else int(arb_p.max_passive_urgency_bps),
        hysteresis_bps=0 if static_always_on else hyst,
        safety_bps=0 if static_always_on else safety,
        min_fund_offset=0 if static_always_on else kernel_py.BPS_SCALE + int(round(arb_p.min_funding_bps * 10.0)),
        unwind_fund_floor=0 if static_always_on else kernel_py.BPS_SCALE + int(round(arb_p.hostile_funding_bps * 10.0)),
        mmr_bps=int(arb_p.mmr_bps),
        max_spike_mult_bps=int(arb_p.max_spike_mult_bps),
    )

    arb_bars: list[kernel_py.ArbBar] = []
    entry_thresh_series = np.zeros(n, dtype=np.float64)
    exit_thresh_series = np.zeros(n, dtype=np.float64)
    raw_basis_ret = np.zeros(n, dtype=np.float64)
    raw_fund_ret = np.zeros(n, dtype=np.float64)
    max_spike_seen = 1.0
    # Strictly causal error-diffused fixed-point quantization accumulators so sub-bps
    # funding settlements (e.g. +0.36 bps/8h) and sub-bps basis ticks suffer ZERO rounding bias!
    basis_frac_acc = 0.0
    fund_frac_acc = 0.0

    for i in range(n):
        sig_idx = i - 1 if i > 0 else 0
        if i == 0:
            basis_pnl_bps = 0
            fund_ev_bps = 0
            spike_mult_bps = kernel_py.BPS_SCALE
        else:
            r_spot = (c[i] / c[i - 1] - 1.0) if c[i - 1] > 0 else 0.0
            r_perp = (pc[i] / pc[i - 1] - 1.0) if pc[i - 1] > 0 else 0.0
            # Exact delta-neutral basis convergence on long-Spot + short-Perp
            r_b = r_spot - r_perp
            raw_basis_ret[i] = r_b
            basis_frac_acc += r_b * kernel_py.BPS_SCALE
            basis_pnl_bps = int(max(-5000, min(5000, math.trunc(basis_frac_acc))))
            basis_frac_acc -= basis_pnl_bps

            # Strictly discrete 8h funding settlement (0 on non-settlement bars!)
            if int(fe[i]) == 1:
                r_f = float(fr[i])
                raw_fund_ret[i] = r_f
                fund_frac_acc += r_f * kernel_py.BPS_SCALE
                fund_ev_bps = int(max(-500, min(500, math.trunc(fund_frac_acc))))
                fund_frac_acc -= fund_ev_bps
            else:
                fund_ev_bps = 0

            sp_ratio = (h[i] / o[i]) if o[i] > 0 else 1.0
            if sp_ratio > max_spike_seen:
                max_spike_seen = sp_ratio
            spike_mult_bps = int(max(kernel_py.BPS_SCALE, min(30_000, round(sp_ratio * kernel_py.BPS_SCALE))))

        sm = int(costs["spot_maker_bps"][sig_idx])
        st = int(costs["spot_taker_bps"][sig_idx])
        pm = int(costs["perp_maker_bps"][sig_idx])
        pt = int(costs["perp_taker_bps"][sig_idx])
        urg = int(costs["urgency_bps"][sig_idx])

        sc_sel = kernel_py.select_exec_cost_bps(urg, acfg.max_passive_urgency_bps, sm, st)
        pc_sel = kernel_py.select_exec_cost_bps(urg, acfg.max_passive_urgency_bps, pm, pt)
        z_sig_i = 0 if static_always_on else int(ou["z_sigma_bps"][sig_idx])
        et = kernel_py.ou_entry_threshold_bps(sc_sel, pc_sel, acfg.safety_bps, z_sig_i)
        xt = kernel_py.ou_exit_threshold_bps(et, acfg.hysteresis_bps)
        entry_thresh_series[i] = float(et)
        exit_thresh_series[i] = float(xt)

        edge_i = 1000 if (static_always_on and i > 0) else (int(ou["expected_edge_bps"][sig_idx]) if i > 0 else 0)
        # Scale signal funding by 10x (0.1 bps precision) to avoid integer quantization blurring near 0
        sig_fund_off = kernel_py.BPS_SCALE + int(round(float(ou["fund_ema_bps"][sig_idx]) * 10.0))

        arb_bars.append(
            kernel_py.ArbBar(
                expected_edge_bps=edge_i,
                z_sigma_bps=z_sig_i,
                spot_maker_bps=sm,
                spot_taker_bps=st,
                perp_maker_bps=pm,
                perp_taker_bps=pt,
                urgency_bps=urg,
                basis_pnl_offset_bps=kernel_py.BPS_SCALE + basis_pnl_bps,
                funding_event_offset_bps=kernel_py.BPS_SCALE + fund_ev_bps,
                signal_fund_offset_bps=sig_fund_off,
                price_spike_mult_bps=spike_mult_bps,
            )
        )

    perp_margin_bps = int(round(arb_p.perp_collateral_share * kernel_py.BPS_SCALE))
    eq_scale_used = kernel_py.EQ_SCALE
    if use_native_rattle:
        steps = kernel_py.run_native_rattle_arb_batch(acfg, perp_margin_bps, arb_bars)
    elif bm < 60:
        # Sub-hourly precision path: NANO_EQ_SCALE (10^9) eliminates 87k-bar integer floor-truncation dust
        # while delegating every bar to the AnTT-proved `apply_bar_mtm_exact` (`Accounting.antt`).
        eq_scale_used = kernel_py.NANO_EQ_SCALE
        ast_cur = kernel_py.ArbState(equity=eq_scale_used, weight_bps=0, perp_margin_bps=perp_margin_bps)
        steps = []
        for ab in arb_bars:
            ast_cur, sout = kernel_py.step_arb_bar(acfg, ast_cur, ab)
            steps.append(sout)
    else:
        ast0 = kernel_py.ArbState(equity=kernel_py.EQ_SCALE, weight_bps=0, perp_margin_bps=perp_margin_bps)
        steps = kernel_py.run_arb_trace(acfg, ast0, arb_bars)

    # Optional human/kill-switch overlay post-filter if requested
    if overlay_enabled:
        ocfg = kernel_py.OverlayCfg.from_params(cfg.overlay)
        ov = kernel_py.OverlaySt(mode=kernel_py.Mode.ARMED, hwm=eq_scale_used, day_id=int(ts[0] // 86_400_000), day_start_eq=eq_scale_used)
        ast_cur = kernel_py.ArbState(equity=eq_scale_used, weight_bps=0, perp_margin_bps=perp_margin_bps)
        gated_steps: list[kernel_py.ArbStepOut] = []
        for i, ab in enumerate(arb_bars):
            ov = kernel_py.overlay_evaluate(ov, ocfg, ast_cur.equity, int(ts[i] // 86_400_000))
            if kernel_py.should_flatten(ov):
                ab = kernel_py.ArbBar(0, ab.z_sigma_bps, ab.spot_maker_bps, ab.spot_taker_bps, ab.perp_maker_bps, ab.perp_taker_bps, kernel_py.BPS_SCALE, ab.basis_pnl_offset_bps, ab.funding_event_offset_bps, 0, ab.price_spike_mult_bps)
            elif not kernel_py.can_enter(ov, True) and ast_cur.weight_bps == 0:
                ab = kernel_py.ArbBar(0, ab.z_sigma_bps, ab.spot_maker_bps, ab.spot_taker_bps, ab.perp_maker_bps, ab.perp_taker_bps, ab.urgency_bps, ab.basis_pnl_offset_bps, ab.funding_event_offset_bps, ab.signal_fund_offset_bps, ab.price_spike_mult_bps)
            ast_cur, sout = kernel_py.step_arb_bar(acfg, ast_cur, ab)
            gated_steps.append(sout)
        steps = gated_steps

    equity = np.empty(n, dtype=np.float64)
    bar_returns = np.zeros(n, dtype=np.float64)
    weights = np.zeros(n, dtype=np.float64)
    aim_weights = np.zeros(n, dtype=np.float64)
    exec_modes = np.full(n, -1, dtype=np.int64)

    funding_yield = 0.0
    basis_pnl = 0.0
    spot_fee_drag = 0.0
    perp_fee_drag = 0.0
    spread_impact_drag = 0.0
    adv_sel_drag = 0.0
    glft_savings = 0.0
    maker_fills = 0
    taker_fills = 0
    rebalances = 0
    turnover_total = 0.0
    fund_events_earned = 0
    margin_guard_triggers = 0
    band_saves = 0

    trades: list[TradeEvent] = []
    in_pos = False
    ep_entry_bar = 0
    ep_entry_basis = 0.0
    ep_weight_sum = 0.0
    ep_bars = 0
    ep_net_mult = 1.0
    ep_gross_mult = 1.0
    ep_maker = 0
    ep_taker = 0

    prev_eq = eq_scale_used
    for i, st_out in enumerate(steps):
        eq_f = st_out.equity_after / float(eq_scale_used)
        equity[i] = eq_f
        bar_returns[i] = (st_out.equity_after / float(prev_eq) - 1.0) if prev_eq > 0 else 0.0
        w_f = st_out.weight_after_bps / float(kernel_py.BPS_SCALE)
        weights[i] = w_f
        aim_weights[i] = w_f

        ab = arb_bars[i]
        b_frac = (ab.basis_pnl_offset_bps - kernel_py.BPS_SCALE) / float(kernel_py.BPS_SCALE)
        f_frac = (ab.funding_event_offset_bps - kernel_py.BPS_SCALE) / float(kernel_py.BPS_SCALE)
        basis_pnl += w_f * b_frac
        funding_yield += w_f * f_frac
        if w_f > 0.0 and int(fe[i]) == 1:
            fund_events_earned += 1
        if st_out.margin_safe == 0:
            margin_guard_triggers += 1

        turn_f = st_out.turnover / float(kernel_py.BPS_SCALE)
        turnover_total += turn_f
        if st_out.turnover > 0:
            rebalances += 1
            mode = kernel_py.choose_exec_mode(
                ab.urgency_bps, acfg.max_passive_urgency_bps,
                ab.spot_maker_bps + ab.perp_maker_bps,
                ab.spot_taker_bps + ab.perp_taker_bps,
            )
            exec_modes[i] = mode
            taker_dual = ab.spot_taker_bps + ab.perp_taker_bps
            glft_savings += turn_f * max(0, taker_dual - st_out.dual_exec_cost_bps) / 10_000.0
            if mode == 0:
                maker_fills += 1
                ep_maker += 1
                spot_fee_drag += turn_f * (glft_p.spot_maker_fee_bps / 10_000.0)
                perp_fee_drag += turn_f * (glft_p.perp_maker_fee_bps / 10_000.0)
                rem_bps = max(0, st_out.dual_exec_cost_bps - glft_p.spot_maker_fee_bps - glft_p.perp_maker_fee_bps)
                adv_sel_drag += turn_f * (rem_bps / 10_000.0)
            else:
                taker_fills += 1
                ep_taker += 1
                spot_fee_drag += turn_f * (glft_p.spot_taker_fee_bps / 10_000.0)
                perp_fee_drag += turn_f * (glft_p.perp_taker_fee_bps / 10_000.0)
                rem_bps = max(0, st_out.dual_exec_cost_bps - glft_p.spot_taker_fee_bps - glft_p.perp_taker_fee_bps)
                spread_impact_drag += turn_f * (rem_bps / 10_000.0)
        elif w_f > 0.0:
            band_saves += 1

        if not in_pos and st_out.weight_after_bps > 0:
            in_pos = True
            ep_entry_bar = i
            ep_entry_basis = float(ou["basis_bps"][i])
            ep_weight_sum = w_f
            ep_bars = 1
            ep_net_mult = 1.0 + bar_returns[i]
            ep_gross_mult = 1.0 + w_f * (b_frac + f_frac)
            ep_maker = 1 if exec_modes[i] == 0 else 0
            ep_taker = 1 if exec_modes[i] == 1 else 0
        elif in_pos and st_out.weight_after_bps > 0:
            ep_weight_sum += w_f
            ep_bars += 1
            ep_net_mult *= 1.0 + bar_returns[i]
            ep_gross_mult *= 1.0 + w_f * (b_frac + f_frac)
        elif in_pos and st_out.weight_after_bps == 0:
            ep_net_mult *= 1.0 + bar_returns[i]
            avg_w = ep_weight_sum / max(1, ep_bars)
            w_net = ep_net_mult - 1.0
            g_net = ep_gross_mult - 1.0
            trades.append(
                TradeEvent(
                    entry_bar=ep_entry_bar,
                    exit_bar=i,
                    entry_ts=int(ts[ep_entry_bar]),
                    exit_ts=int(ts[i]),
                    entry_price=ep_entry_basis,
                    exit_price=float(ou["basis_bps"][i]),
                    avg_weight=avg_w,
                    gross_pct=g_net / max(avg_w, 1e-6),
                    net_pct=w_net / max(avg_w, 1e-6),
                    weighted_net=w_net,
                    bars_held=ep_bars,
                    reason_out="margin_guard" if st_out.margin_safe == 0 else "ou_exit_or_funding",
                    maker_fills=ep_maker,
                    taker_fills=ep_taker,
                )
            )
            in_pos = False
        prev_eq = st_out.equity_after

    if in_pos:
        avg_w = ep_weight_sum / max(1, ep_bars)
        w_net = ep_net_mult - 1.0
        g_net = ep_gross_mult - 1.0
        trades.append(
            TradeEvent(
                entry_bar=ep_entry_bar,
                exit_bar=n - 1,
                entry_ts=int(ts[ep_entry_bar]),
                exit_ts=int(ts[-1]),
                entry_price=ep_entry_basis,
                exit_price=float(ou["basis_bps"][-1]),
                avg_weight=avg_w,
                gross_pct=g_net / max(avg_w, 1e-6),
                net_pct=w_net / max(avg_w, 1e-6),
                weighted_net=w_net,
                bars_held=ep_bars,
                reason_out="end_of_data",
                maker_fills=ep_maker,
                taker_fills=ep_taker,
            )
        )

    total_fills = maker_fills + taker_fills
    waterfall = CostWaterfall(
        gross_return=float(funding_yield + basis_pnl),
        exchange_fee_drag=float(spot_fee_drag + perp_fee_drag),
        spread_drag=float(spread_impact_drag),
        sqrt_impact_drag=0.0,
        adverse_sel_drag=float(adv_sel_drag),
        funding_carry_net=float(funding_yield),
        net_return=float(equity[-1] - 1.0),
        maker_fill_share=float(maker_fills / total_fills) if total_fills > 0 else 0.0,
        no_trade_band_saves=band_saves,
        rebalance_count=rebalances,
        turnover_total=float(turnover_total),
        basis_convergence_pnl=float(basis_pnl),
        spot_leg_fee_drag=float(spot_fee_drag),
        perp_leg_fee_drag=float(perp_fee_drag),
        glft_maker_savings=float(glft_savings),
        funding_events_earned=fund_events_earned,
        margin_guard_triggers=margin_guard_triggers,
    )

    metrics = _compute_metrics(bar_returns, weights, c, trades, bm, turnover_total, waterfall, btc_close=btc_close)
    # Verified minimum margin buffer under observed worst intrabar spike
    spike_bps = int(min(19_000, round(max_spike_seen * 10_000.0)))
    eq_sp = kernel_py.perp_equity_after_spike(500_000, 500_000, spike_bps)
    req_sp = kernel_py.perp_maint_margin_req(500_000, spike_bps, int(arb_p.mmr_bps))
    metrics["max_intrabar_spike_pct"] = round((max_spike_seen - 1.0) * 100.0, 2)
    metrics["min_margin_buffer_pct"] = round(((eq_sp - req_sp) / 500_000.0) * 100.0, 2)
    metrics["dual_wallet_deployed_avg"] = round(float(weights.mean() * 2.0), 4)

    return BacktestResult(
        equity=equity,
        bar_returns=bar_returns,
        weights=weights,
        aim_weights=aim_weights,
        band_half_widths=np.full(n, acfg.band_bps / float(kernel_py.BPS_SCALE), dtype=np.float64),
        exec_modes=exec_modes,
        trades=trades,
        metrics=metrics,
        waterfall=waterfall,
        extras={
            "basis_bps": ou["basis_bps"],
            "ou_mu_bps": ou["mu_bps"],
            "ou_half_life_h": ou["half_life_h"],
            "expected_edge_bps": ou["raw_expected_edge_bps"],
            "entry_thresh_bps": entry_thresh_series,
            "exit_thresh_bps": exit_thresh_series,
            "fund_ema_bps": ou["fund_ema_bps"],
        },
    )


def run_multi_asset_arb(
    bars_map: dict[str, dict[str, np.ndarray]],
    cfg,
    force_taker_only: bool = False,
    overlay_enabled: bool = False,
) -> BacktestResult:
    """4-Asset Cross-Sectional Delta-Neutral OU Basis + GLFT Portfolio (NEAR/ETH/SOL/BTC).

    Runs each asset through the verified Rattle fixed-point kernel on equal per-asset
    collateral sleeves (25% of portfolio each -> 4x diversification of funding regimes
    and basis spikes, strictly <= 1x unlevered short-perp per sleeve!), producing an
    exact portfolio equity curve, BTC-beta check, and per-asset attribution breakdown.
    """
    syms = [s for s in ("NEARUSDT", "ETHUSDT", "SOLUSDT", "BTCUSDT") if s in bars_map]
    if not syms:
        raise ValueError("bars_map must contain at least one symbol")

    # Align on common timestamp intersection
    common_ts = set(int(t) for t in bars_map[syms[0]]["timestamp"])
    for s in syms[1:]:
        common_ts &= set(int(t) for t in bars_map[s]["timestamp"])
    ordered_ts = np.array(sorted(common_ts), dtype=np.int64)
    n = len(ordered_ts)
    aligned: dict[str, dict[str, np.ndarray]] = {}
    for s in syms:
        idx_map = {int(t): idx for idx, t in enumerate(bars_map[s]["timestamp"])}
        pick = np.array([idx_map[int(t)] for t in ordered_ts], dtype=np.int64)
        aligned[s] = {k: v[pick] for k, v in bars_map[s].items()}

    btc_close = aligned["BTCUSDT"]["close"] if "BTCUSDT" in aligned else aligned[syms[0]]["close"]
    sleeve_res: dict[str, BacktestResult] = {}
    per_sleeve_cap = min(5000, int(cfg.basis_arb.total_gross_cap_bps // 2))
    for s in syms:
        sleeve_res[s] = run_delta_neutral_arb(
            aligned[s],
            cfg,
            btc_close=btc_close,
            force_taker_only=force_taker_only,
            max_weight_bps_override=per_sleeve_cap,
            overlay_enabled=overlay_enabled,
        )

    k = float(len(syms))
    port_rets = sum(sleeve_res[s].bar_returns for s in syms) / k
    port_eq = np.cumprod(1.0 + port_rets)
    port_w = sum(sleeve_res[s].weights for s in syms) / k
    port_aim = sum(sleeve_res[s].aim_weights for s in syms) / k
    all_trades: list[TradeEvent] = []
    for s in syms:
        for tr in sleeve_res[s].trades:
            all_trades.append(
                TradeEvent(
                    entry_bar=tr.entry_bar, exit_bar=tr.exit_bar, entry_ts=tr.entry_ts, exit_ts=tr.exit_ts,
                    entry_price=tr.entry_price, exit_price=tr.exit_price, avg_weight=tr.avg_weight / k,
                    gross_pct=tr.gross_pct, net_pct=tr.net_pct, weighted_net=tr.weighted_net / k,
                    bars_held=tr.bars_held, reason_out=f"{s}:{tr.reason_out}",
                    maker_fills=tr.maker_fills, taker_fills=tr.taker_fills,
                )
            )

    wfs = [sleeve_res[s].waterfall for s in syms if sleeve_res[s].waterfall is not None]
    agg_wf = CostWaterfall(
        gross_return=sum(w.gross_return for w in wfs) / k,
        exchange_fee_drag=sum(w.exchange_fee_drag for w in wfs) / k,
        spread_drag=sum(w.spread_drag for w in wfs) / k,
        sqrt_impact_drag=sum(w.sqrt_impact_drag for w in wfs) / k,
        adverse_sel_drag=sum(w.adverse_sel_drag for w in wfs) / k,
        funding_carry_net=sum(w.funding_carry_net for w in wfs) / k,
        net_return=float(port_eq[-1] - 1.0),
        maker_fill_share=float(np.mean([w.maker_fill_share for w in wfs])) if wfs else 0.0,
        no_trade_band_saves=sum(w.no_trade_band_saves for w in wfs),
        rebalance_count=sum(w.rebalance_count for w in wfs),
        turnover_total=sum(w.turnover_total for w in wfs) / k,
        basis_convergence_pnl=sum(w.basis_convergence_pnl for w in wfs) / k,
        spot_leg_fee_drag=sum(w.spot_leg_fee_drag for w in wfs) / k,
        perp_leg_fee_drag=sum(w.perp_leg_fee_drag for w in wfs) / k,
        glft_maker_savings=sum(w.glft_maker_savings for w in wfs) / k,
        funding_events_earned=sum(w.funding_events_earned for w in wfs),
        margin_guard_triggers=sum(w.margin_guard_triggers for w in wfs),
    )

    metrics = _compute_metrics(
        port_rets, port_w, aligned[syms[0]]["close"], all_trades, cfg.bar_minutes,
        agg_wf.turnover_total, agg_wf, btc_close=btc_close,
    )
    metrics["min_margin_buffer_pct"] = min(float(sleeve_res[s].metrics.get("min_margin_buffer_pct", 90.0)) for s in syms)
    metrics["max_intrabar_spike_pct"] = max(float(sleeve_res[s].metrics.get("max_intrabar_spike_pct", 0.0)) for s in syms)
    metrics["asset_breakdown"] = {
        s: {
            "total_return": round(float(sleeve_res[s].metrics["total_return"]), 4),
            "ann_return": round(float(sleeve_res[s].metrics["ann_return"]), 4),
            "sharpe": round(float(sleeve_res[s].metrics["sharpe"]), 3),
            "max_drawdown": round(float(sleeve_res[s].metrics["max_drawdown"]), 4),
            "btc_beta": float(sleeve_res[s].metrics["btc_beta"]),
            "exposure": round(float(sleeve_res[s].metrics["exposure"]), 3),
            "funding_carry_net": round(float(sleeve_res[s].metrics.get("funding_carry_net", 0.0)), 4),
            "basis_convergence_pnl": round(float(sleeve_res[s].metrics.get("basis_convergence_pnl", 0.0)), 4),
        }
        for s in syms
    }

    primary_extras = dict(sleeve_res[syms[0]].extras)
    primary_extras["timestamps"] = ordered_ts
    return BacktestResult(
        equity=port_eq,
        bar_returns=port_rets,
        weights=port_w,
        aim_weights=port_aim,
        band_half_widths=sleeve_res[syms[0]].band_half_widths,
        exec_modes=sleeve_res[syms[0]].exec_modes,
        trades=all_trades,
        metrics=metrics,
        waterfall=agg_wf,
        extras=primary_extras,
    )


def run_dynamic_cross_sectional_arb(
    bars_map: dict[str, dict[str, np.ndarray]],
    cfg,
    margin_mode: str | None = None,
    exec_assumption: str | None = None,
    force_taker_only: bool = False,
    overlay_enabled: bool = False,
    rot_margin_bps_override: int | None = None,
    disable_anti_churn: bool = False,
    entry_z_override: float | None = None,
    exit_carry_floor_override: int | None = None,
    safety_bps_override: int | None = None,
) -> BacktestResult:
    """Layer 2: 10-Asset Dynamic Cross-Sectional OU + Bellman + Unified PM Knapsack Allocator.

    Strictly causal, formally grounded in `MarginSafety.antt` (`unified_pm_solvent_under_100pct_spike`),
    `BasisOu.antt` (`bellman_should_exit`), `PortfolioAlloc.antt` (`rotation_should_replace` +
    `alloc_knapsack_list`), and `Accounting.antt` (`NANO_EQ_SCALE` exact MTM):
      - `"unified_pm"`: 90% total hedged budget (`9000 bps`), 30% per-asset cap (`3000 bps`),
        verified every bar under `+100%` spike with `20%` Spot collateral haircut (`c_spot=8000`).
      - `"segregated_50_50"`: 50% total hedged budget (`5000 bps`), 25% per-asset cap (`2500 bps`),
        verified under `+90%` spike on segregated perp wallet (`<= 1x` unlevered).
      - `"dual_maker"`: `~4.0 bps` VIP/MM GLFT net-maker execution;
      - `"legged_ioc"`: `~7.0 bps` Maker-Spot + IOC Taker-Perp (`asymmetric_legged_cost_bps`, zero legging risk!).
    """
    preferred = [
        "NEARUSDT", "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT",
        "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT",
    ]
    syms = [s for s in preferred if s in bars_map] + [s for s in sorted(bars_map.keys()) if s not in preferred]
    if not syms:
        raise ValueError("bars_map must contain at least one symbol")

    common_ts = set(int(t) for t in bars_map[syms[0]]["timestamp"])
    for s in syms[1:]:
        common_ts &= set(int(t) for t in bars_map[s]["timestamp"])
    ordered_ts = np.array(sorted(common_ts), dtype=np.int64)
    n = len(ordered_ts)
    if n < 4:
        empty = np.zeros(n, dtype=np.float64)
        return BacktestResult(np.ones(n), empty, empty, empty, empty, np.full(n, -1), [], {})

    aligned: dict[str, dict[str, np.ndarray]] = {}
    for s in syms:
        idx_map = {int(t): idx for idx, t in enumerate(bars_map[s]["timestamp"])}
        pick = np.array([idx_map[int(t)] for t in ordered_ts], dtype=np.int64)
        aligned[s] = {k: v[pick] for k, v in bars_map[s].items()}

    btc_close = aligned["BTCUSDT"]["close"] if "BTCUSDT" in aligned else aligned[syms[0]]["close"]
    arb_p = cfg.basis_arb
    glft_p = cfg.glft
    mmode = (margin_mode or arb_p.margin_mode or "unified_pm").lower()
    emode = "dual_taker" if force_taker_only else (exec_assumption or arb_p.exec_assumption or "dual_maker").lower()

    if mmode == "segregated_50_50":
        total_budget_bps = 5000
        per_asset_cap_bps = min(2500, int(arb_p.portfolio_per_asset_cap_bps))
        max_spike_bps = 19_000
    else:
        mmode = "unified_pm"
        total_budget_bps = min(9000, int(arb_p.portfolio_total_budget_bps))
        per_asset_cap_bps = min(3000, int(arb_p.portfolio_per_asset_cap_bps))
        max_spike_bps = 20_000

    entry_z = float(arb_p.entry_z if entry_z_override is None else entry_z_override)
    safety = int(arb_p.safety_margin_bps if safety_bps_override is None else safety_bps_override)
    exit_floor = int(arb_p.exit_carry_floor_bps if exit_carry_floor_override is None else exit_carry_floor_override)
    rot_margin = int(arb_p.rot_margin_bps if rot_margin_bps_override is None else rot_margin_bps_override)
    c_spot_bps = int(arb_p.spot_collateral_ratio_bps)
    mmr_bps = int(arb_p.mmr_bps)
    min_f_off = kernel_py.BPS_SCALE + int(round(arb_p.min_funding_bps * 10.0))
    unw_f_off = kernel_py.BPS_SCALE + int(round(arb_p.hostile_funding_bps * 10.0))

    ou_map: dict[str, dict[str, np.ndarray]] = {}
    cost_map: dict[str, dict[str, np.ndarray]] = {}
    c_map: dict[str, np.ndarray] = {}
    pc_map: dict[str, np.ndarray] = {}
    o_map: dict[str, np.ndarray] = {}
    h_map: dict[str, np.ndarray] = {}
    fr_map: dict[str, np.ndarray] = {}
    fe_map: dict[str, np.ndarray] = {}

    for s in syms:
        b = aligned[s]
        c_s = np.asarray(b["close"], dtype=np.float64)
        pc_s = np.asarray(b.get("perp_close", c_s * (1.0 + np.asarray(b.get("basis_bps", np.zeros_like(c_s))) / 10_000.0)), dtype=np.float64)
        o_s = np.asarray(b["open"], dtype=np.float64)
        h_s = np.asarray(b["high"], dtype=np.float64)
        lo_s = np.asarray(b["low"], dtype=np.float64)
        v_s = np.asarray(b["volume"], dtype=np.float64)
        tb_s = np.asarray(b.get("taker_buy_volume", v_s * 0.5), dtype=np.float64)
        c_map[s] = c_s
        pc_map[s] = pc_s
        o_map[s] = o_s
        h_map[s] = h_s
        fr_map[s] = np.asarray(b.get("funding_rate", np.zeros_like(c_s)), dtype=np.float64)
        fe_map[s] = np.asarray(b.get("funding_event", ((ordered_ts % 28_800_000) == 0).astype(np.int64)), dtype=np.int64)

        ou_map[s] = basis_ou.estimate_causal_ou_basis(
            b,
            window=arb_p.ou_window_bars,
            bar_minutes=cfg.bar_minutes,
            funding_ema_events=arb_p.funding_ema_events,
            funding_slow_events=arb_p.funding_slow_events,
            hazard_window_events=arb_p.hazard_window_events,
            fast_basis_halflife_hours=arb_p.fast_basis_halflife_hours,
            max_horizon_hours=arb_p.max_horizon_hours,
            entry_z=entry_z,
        )
        yz = indicators.yang_zhang_vol(o_s, h_s, lo_s, c_s, min(48, max(12, n // 10)))
        _, vp = indicators.structural_ofi_and_vpin(c_s, h_s, lo_s, v_s, tb_s, 24, 36)
        hs = indicators.abdi_ranaldo_spread_bps(h_s, lo_s, c_s, window=24, floor_bps=float(glft_p.base_half_spread_bps))
        cost_map[s] = glft_mm.vector_dual_leg_costs(
            b, yz, vp, hs, glft_p, cfg.fees,
            force_taker_only=(emode == "dual_taker"),
            use_net_maker_spread_capture=True,
        )

    cur_w: dict[str, int] = {s: 0 for s in syms}
    eq_nano: int = kernel_py.NANO_EQ_SCALE
    equity = np.empty(n, dtype=np.float64)
    bar_returns = np.zeros(n, dtype=np.float64)
    port_weights = np.zeros(n, dtype=np.float64)
    exec_modes = np.full(n, -1, dtype=np.int64)

    # Optional overlay gate
    ocfg = kernel_py.OverlayCfg.from_params(cfg.overlay) if overlay_enabled else None
    ov = (
        kernel_py.OverlaySt(
            mode=kernel_py.Mode.ARMED,
            hwm=eq_nano,
            day_id=int(ordered_ts[0] // 86_400_000),
            day_start_eq=eq_nano,
        )
        if overlay_enabled
        else None
    )

    # Attribution accumulators
    basis_pnl_tot = 0.0
    funding_tot = 0.0
    spot_fee_tot = 0.0
    perp_fee_tot = 0.0
    adv_sel_tot = 0.0
    spread_imp_tot = 0.0
    glft_sav_tot = 0.0
    turnover_tot = 0.0
    maker_fills = 0
    taker_fills = 0
    rebalances = 0
    band_saves = 0
    fund_events_earned = 0
    margin_guard_triggers = 0
    max_spike_seen = 1.0
    min_uni_buf_pct = 100.0

    asset_ret_acc: dict[str, list[float]] = {s: [] for s in syms}
    asset_fund_acc: dict[str, float] = {s: 0.0 for s in syms}
    asset_basis_acc: dict[str, float] = {s: 0.0 for s in syms}
    asset_exp_bars: dict[str, int] = {s: 0 for s in syms}

    # Per-asset open episode trackers
    ep_open: dict[str, dict[str, Any] | None] = {s: None for s in syms}
    trades: list[TradeEvent] = []

    def _one_way_cost(s: str, sig_i: int) -> tuple[int, int, int, int]:
        """Return `(spot_c, perp_c, dual_c, mode_code)` for asset `s` at causal index `sig_i`."""
        cm = cost_map[s]
        sm = int(cm["spot_maker_bps"][sig_i])
        st = int(cm["spot_taker_bps"][sig_i])
        pm = int(cm["perp_maker_bps"][sig_i])
        pt = int(cm["perp_taker_bps"][sig_i])
        urg = int(cm["urgency_bps"][sig_i])
        if emode == "dual_taker":
            return st, pt, st + pt, 1
        if emode == "legged_ioc":
            # Maker-Spot + IOC Taker-Perp (zero legging risk, proved in Fees.antt)
            sc = sm if urg <= arb_p.max_passive_urgency_bps else st
            return sc, pt, kernel_py.asymmetric_legged_cost_bps(sc, pt), (0 if sc == sm else 1)
        # Default dual_maker (VIP/MM GLFT post-only both legs when calm)
        sc = kernel_py.select_exec_cost_bps(urg, arb_p.max_passive_urgency_bps, sm, st)
        pc = kernel_py.select_exec_cost_bps(urg, arb_p.max_passive_urgency_bps, pm, pt)
        m_code = kernel_py.choose_exec_mode(urg, arb_p.max_passive_urgency_bps, sm + pm, st + pt)
        return sc, pc, sc + pc, m_code

    for i in range(n):
        prev_eq = eq_nano
        sig_idx = i - 1 if i > 0 else 0

        flatten_all = False
        allow_new = True
        if overlay_enabled and ocfg is not None and ov is not None:
            ov = kernel_py.overlay_evaluate(ov, ocfg, eq_nano, int(ordered_ts[i] // 86_400_000))
            flatten_all = kernel_py.should_flatten(ov)
            allow_new = kernel_py.can_enter(ov, True)

        # Intrabar worst spike across held or active assets
        bar_spike_bps: dict[str, int] = {}
        for s in syms:
            if i == 0:
                sp = 1.0
            else:
                sp = (h_map[s][i] / o_map[s][i]) if o_map[s][i] > 0 else 1.0
            if sp > max_spike_seen:
                max_spike_seen = sp
            bar_spike_bps[s] = int(max(kernel_py.BPS_SCALE, min(30_000, round(sp * kernel_py.BPS_SCALE))))

        # 1. Evaluate causal signals, Bellman exit, & anti-churn 4-leg rotation
        edges: dict[str, int] = {}
        costs_info: dict[str, tuple[int, int, int, int]] = {}
        kept_incumbents: list[str] = []
        challengers: list[str] = []
        exit_reasons: dict[str, str] = {}

        for s in syms:
            sc, pc, dual_c, m_code = _one_way_cost(s, sig_idx)
            costs_info[s] = (sc, pc, dual_c, m_code)
            ou_s = ou_map[s]
            edge_i = int(ou_s["expected_edge_bps"][sig_idx]) if i > 0 else 0
            z_sig_i = int(ou_s["z_sigma_bps"][sig_idx])
            sig_f_off = kernel_py.BPS_SCALE + int(round(float(ou_s["fund_ema_bps"][sig_idx]) * 10.0))
            lock_i = int(ou_s["pre_settle_lock"][sig_idx])
            entry_t = kernel_py.ou_entry_threshold_bps(sc, pc, safety, z_sig_i)
            edges[s] = edge_i

            is_safe = bar_spike_bps[s] <= max_spike_bps
            if not is_safe:
                margin_guard_triggers += 1

            if flatten_all or not is_safe:
                if cur_w[s] > 0:
                    exit_reasons[s] = "margin_guard" if not is_safe else "overlay_stop"
                continue

            if cur_w[s] > 0:
                if kernel_py.bellman_should_exit(edge_i, exit_floor, sig_f_off, unw_f_off, lock_i):
                    exit_reasons[s] = "bellman_or_hostile_funding"
                else:
                    kept_incumbents.append(s)
            elif allow_new and kernel_py.ou_should_enter(edge_i, entry_t, sig_f_off, min_f_off):
                challengers.append(s)

        # 2. Cross-sectional ranking + formally proved 4-leg anti-churn rotation gate (`PortfolioAlloc.antt`)
        if disable_anti_churn:
            # Ablation baseline: naive pure-rank top-K every hour with zero anti-churn gate
            pool = kept_incumbents + challengers
            pool.sort(key=lambda s: (edges[s], -syms.index(s)), reverse=True)
            selected_order = pool
        else:
            kept_incumbents.sort(key=lambda s: (edges[s], -syms.index(s)), reverse=True)
            challengers.sort(key=lambda s: (edges[s], -syms.index(s)), reverse=True)
            max_slots = max(1, total_budget_bps // max(1, per_asset_cap_bps))
            active_set = list(kept_incumbents)
            # Fill free slots first with top challengers
            rem_chall = list(challengers)
            while len(active_set) < max_slots and rem_chall:
                active_set.append(rem_chall.pop(0))
            # For any remaining challenger, only replace weakest incumbent if 4-leg switch friction + rot_margin clears!
            for ch in rem_chall:
                if not active_set:
                    break
                weakest = min(active_set, key=lambda s: edges[s])
                if weakest in kept_incumbents:
                    exit_c_a = costs_info[weakest][2]
                    entry_c_b = costs_info[ch][2]
                    if kernel_py.rotation_should_replace(edges[weakest], edges[ch], exit_c_a, entry_c_b, rot_margin):
                        active_set.remove(weakest)
                        exit_reasons[weakest] = "anti_churn_rotation"
                        active_set.append(ch)
                elif edges[ch] > edges[weakest]:
                    active_set.remove(weakest)
                    active_set.append(ch)
            active_set.sort(key=lambda s: (edges[s], -syms.index(s)), reverse=True)
            selected_order = active_set

        # 3. Formal budget-conserving knapsack allocation (`PortfolioAlloc.antt:alloc_knapsack_list`)
        desired_list = [per_asset_cap_bps for _ in selected_order]
        alloc_list = kernel_py.alloc_knapsack_list(total_budget_bps, per_asset_cap_bps, desired_list)
        next_w: dict[str, int] = {s: 0 for s in syms}
        for s, w_alloc in zip(selected_order, alloc_list):
            next_w[s] = w_alloc

        tot_w_bps = sum(next_w.values())
        assert tot_w_bps <= total_budget_bps

        # Verify Unified PM +100% spike solvency buffer at every bar (`MarginSafety.antt`)
        if tot_w_bps > 0:
            if mmode == "unified_pm":
                hedged_n = (eq_nano * tot_w_bps) // kernel_py.BPS_SCALE
                adj_eq = kernel_py.uni_adj_equity_after_spike(eq_nano, hedged_n, 20_000, c_spot_bps)
                m_req = kernel_py.perp_maint_margin_req(hedged_n, 20_000, mmr_bps)
                buf_pct = ((adj_eq - m_req) / float(max(eq_nano, 1))) * 100.0
                if buf_pct < min_uni_buf_pct:
                    min_uni_buf_pct = buf_pct
            else:
                half_n = eq_nano // 2
                hedged_n = min(half_n, (eq_nano * tot_w_bps) // kernel_py.BPS_SCALE)
                eq_sp = kernel_py.perp_equity_after_spike(half_n, hedged_n, 19_000)
                m_req = kernel_py.perp_maint_margin_req(hedged_n, 19_000, mmr_bps)
                buf_pct = ((eq_sp - m_req) / float(max(half_n, 1))) * 100.0
                if buf_pct < min_uni_buf_pct:
                    min_uni_buf_pct = buf_pct

        # 4. Exact NANO_EQ_SCALE mark-to-market accounting across all 10 legs
        bar_net_delta_nano = 0
        any_rebal = False
        bar_mode = -1
        for s in syms:
            w_old = cur_w[s]
            w_new = next_w[s]
            turn_bps = kernel_py.turnover_bps(w_old, w_new)
            sc, pc, dual_c, m_code = costs_info[s]

            fee_nano = kernel_py.trade_cost_units(prev_eq, turn_bps, dual_c)
            if i == 0:
                r_b = 0.0
                r_f = 0.0
            else:
                r_spot = (c_map[s][i] / c_map[s][i - 1] - 1.0) if c_map[s][i - 1] > 0 else 0.0
                r_perp = (pc_map[s][i] / pc_map[s][i - 1] - 1.0) if pc_map[s][i - 1] > 0 else 0.0
                r_b = r_spot - r_perp
                r_f = float(fr_map[s][i]) if int(fe_map[s][i]) == 1 else 0.0

            w_f = w_new / float(kernel_py.BPS_SCALE)
            b_delta_nano = int(round(prev_eq * w_f * r_b))
            f_delta_nano = int(round(prev_eq * w_f * r_f))
            leg_delta_nano = b_delta_nano + f_delta_nano - fee_nano
            bar_net_delta_nano += leg_delta_nano

            leg_ret = leg_delta_nano / float(max(prev_eq, 1))
            asset_ret_acc[s].append(leg_ret)
            asset_basis_acc[s] += w_f * r_b
            asset_fund_acc[s] += w_f * r_f
            basis_pnl_tot += w_f * r_b
            funding_tot += w_f * r_f
            if w_new > 0:
                asset_exp_bars[s] += 1
                if int(fe_map[s][i]) == 1:
                    fund_events_earned += 1

            turn_f = turn_bps / float(kernel_py.BPS_SCALE)
            turnover_tot += turn_f
            if turn_bps > 0:
                any_rebal = True
                rebalances += 1
                bar_mode = m_code if bar_mode == -1 else max(bar_mode, m_code)
                tk_dual = int(cost_map[s]["spot_taker_bps"][sig_idx] + cost_map[s]["perp_taker_bps"][sig_idx])
                glft_sav_tot += turn_f * max(0, tk_dual - dual_c) / 10_000.0
                if m_code == 0:
                    maker_fills += 1
                    spot_fee_tot += turn_f * (glft_p.spot_maker_fee_bps / 10_000.0)
                    perp_fee_tot += turn_f * (
                        (glft_p.perp_taker_fee_bps if emode == "legged_ioc" else glft_p.perp_maker_fee_bps) / 10_000.0
                    )
                    base_ex = glft_p.spot_maker_fee_bps + (
                        glft_p.perp_taker_fee_bps if emode == "legged_ioc" else glft_p.perp_maker_fee_bps
                    )
                    adv_sel_tot += turn_f * (max(0, dual_c - base_ex) / 10_000.0)
                else:
                    taker_fills += 1
                    spot_fee_tot += turn_f * (glft_p.spot_taker_fee_bps / 10_000.0)
                    perp_fee_tot += turn_f * (glft_p.perp_taker_fee_bps / 10_000.0)
                    rem_b = max(0, dual_c - glft_p.spot_taker_fee_bps - glft_p.perp_taker_fee_bps)
                    spread_imp_tot += turn_f * (rem_b / 10_000.0)
            elif w_new > 0:
                band_saves += 1

            # Episode tracking per symbol
            ep = ep_open[s]
            if ep is None and w_new > 0:
                ep_open[s] = {
                    "entry_bar": i,
                    "entry_basis": float(ou_map[s]["basis_bps"][i]),
                    "w_sum": w_f,
                    "bars": 1,
                    "net_sum": leg_ret,
                    "gross_sum": w_f * (r_b + r_f),
                    "mk": 1 if m_code == 0 else 0,
                    "tk": 1 if m_code == 1 else 0,
                }
            elif ep is not None and w_new > 0:
                ep["w_sum"] += w_f
                ep["bars"] += 1
                ep["net_sum"] += leg_ret
                ep["gross_sum"] += w_f * (r_b + r_f)
                if turn_bps > 0:
                    ep["mk"] += 1 if m_code == 0 else 0
                    ep["tk"] += 1 if m_code == 1 else 0
            elif ep is not None and w_new == 0:
                ep["net_sum"] += leg_ret
                avg_w = ep["w_sum"] / max(1, ep["bars"])
                trades.append(
                    TradeEvent(
                        entry_bar=ep["entry_bar"],
                        exit_bar=i,
                        entry_ts=int(ordered_ts[ep["entry_bar"]]),
                        exit_ts=int(ordered_ts[i]),
                        entry_price=ep["entry_basis"],
                        exit_price=float(ou_map[s]["basis_bps"][i]),
                        avg_weight=avg_w,
                        gross_pct=ep["gross_sum"] / max(avg_w, 1e-6),
                        net_pct=ep["net_sum"] / max(avg_w, 1e-6),
                        weighted_net=ep["net_sum"],
                        bars_held=ep["bars"],
                        reason_out=f"{s}:{exit_reasons.get(s, 'rebalanced_out')}",
                        maker_fills=ep["mk"],
                        taker_fills=ep["tk"],
                    )
                )
                ep_open[s] = None

            cur_w[s] = w_new

        eq_nano = max(1, prev_eq + bar_net_delta_nano)
        equity[i] = eq_nano / float(kernel_py.NANO_EQ_SCALE)
        bar_returns[i] = (eq_nano / float(prev_eq) - 1.0) if prev_eq > 0 else 0.0
        port_weights[i] = tot_w_bps / float(kernel_py.BPS_SCALE)
        if any_rebal:
            exec_modes[i] = bar_mode

    # Close open episodes at end of data
    for s in syms:
        ep = ep_open[s]
        if ep is not None:
            avg_w = ep["w_sum"] / max(1, ep["bars"])
            trades.append(
                TradeEvent(
                    entry_bar=ep["entry_bar"],
                    exit_bar=n - 1,
                    entry_ts=int(ordered_ts[ep["entry_bar"]]),
                    exit_ts=int(ordered_ts[-1]),
                    entry_price=ep["entry_basis"],
                    exit_price=float(ou_map[s]["basis_bps"][-1]),
                    avg_weight=avg_w,
                    gross_pct=ep["gross_sum"] / max(avg_w, 1e-6),
                    net_pct=ep["net_sum"] / max(avg_w, 1e-6),
                    weighted_net=ep["net_sum"],
                    bars_held=ep["bars"],
                    reason_out=f"{s}:end_of_data",
                    maker_fills=ep["mk"],
                    taker_fills=ep["tk"],
                )
            )

    total_fills = maker_fills + taker_fills
    agg_wf = CostWaterfall(
        gross_return=float(funding_tot + basis_pnl_tot),
        exchange_fee_drag=float(spot_fee_tot + perp_fee_tot),
        spread_drag=float(spread_imp_tot),
        sqrt_impact_drag=0.0,
        adverse_sel_drag=float(adv_sel_tot),
        funding_carry_net=float(funding_tot),
        net_return=float(equity[-1] - 1.0),
        maker_fill_share=float(maker_fills / total_fills) if total_fills > 0 else 0.0,
        no_trade_band_saves=band_saves,
        rebalance_count=rebalances,
        turnover_total=float(turnover_tot),
        basis_convergence_pnl=float(basis_pnl_tot),
        spot_leg_fee_drag=float(spot_fee_tot),
        perp_leg_fee_drag=float(perp_fee_tot),
        glft_maker_savings=float(glft_sav_tot),
        funding_events_earned=fund_events_earned,
        margin_guard_triggers=margin_guard_triggers,
    )

    metrics = _compute_metrics(
        bar_returns, port_weights, aligned[syms[0]]["close"], trades, cfg.bar_minutes,
        turnover_tot, agg_wf, btc_close=btc_close,
    )
    metrics["margin_mode"] = mmode
    metrics["exec_assumption"] = emode
    metrics["universe_size"] = len(syms)
    metrics["max_intrabar_spike_pct"] = round((max_spike_seen - 1.0) * 100.0, 2)
    metrics["min_margin_buffer_pct"] = round(min_uni_buf_pct, 2)
    metrics["dual_wallet_deployed_avg"] = round(float(port_weights.mean()), 4)

    bpy = indicators.bars_per_year(cfg.bar_minutes)
    breakdown: dict[str, dict[str, Any]] = {}
    for s in syms:
        arr = np.asarray(asset_ret_acc[s], dtype=np.float64)
        tot_s = float(np.prod(1.0 + arr) - 1.0) if len(arr) else 0.0
        sd_s = float(arr.std()) if len(arr) else 0.0
        sh_s = (float(arr.mean()) / sd_s * math.sqrt(bpy)) if sd_s > 1e-12 else 0.0
        breakdown[s] = {
            "total_return": round(tot_s, 4),
            "sharpe": round(sh_s, 3),
            "exposure": round(asset_exp_bars[s] / max(1, n), 3),
            "funding_carry_net": round(asset_fund_acc[s], 4),
            "basis_convergence_pnl": round(asset_basis_acc[s], 4),
        }
    metrics["asset_breakdown"] = breakdown

    primary = syms[0]
    ou0 = ou_map[primary]
    return BacktestResult(
        equity=equity,
        bar_returns=bar_returns,
        weights=port_weights,
        aim_weights=port_weights,
        band_half_widths=np.zeros(n, dtype=np.float64),
        exec_modes=exec_modes,
        trades=trades,
        metrics=metrics,
        waterfall=agg_wf,
        extras={
            "timestamps": ordered_ts,
            "basis_bps": ou0["basis_bps"],
            "ou_mu_bps": ou0["mu_bps"],
            "ou_half_life_h": ou0["half_life_h"],
            "expected_edge_bps": ou0["raw_expected_edge_bps"],
            "entry_thresh_bps": np.full(n, float(2 * (glft_p.spot_maker_fee_bps + glft_p.perp_maker_fee_bps) + safety)),
            "exit_thresh_bps": np.full(n, float(exit_floor)),
            "fund_ema_bps": ou0["fund_ema_bps"],
        },
    )


# ============================================================================
# Retained Legacy Directional Trend Engines (Strictly for Ablation Baselines)
# ============================================================================


def run_v3(
    bars: dict[str, np.ndarray],
    cfg,
    btc_close: np.ndarray | None = None,
    overlay_enabled: bool | None = None,
    armed: np.ndarray | None = None,
    use_native_rattle: bool = False,
    enable_tsmom: bool = True,
    enable_resid: bool = True,
    enable_ofi: bool = True,
    enable_funding: bool = True,
    enable_soft_gate: bool = True,
    force_taker_only: bool = False,
    disable_gp_band: bool = False,
) -> BacktestResult:
    """Legacy v1 multi-horizon directional GP trend engine (kept strictly as ablation baseline)."""
    o = np.asarray(bars["open"], dtype=np.float64)
    c = np.asarray(bars["close"], dtype=np.float64)
    ts = np.asarray(bars["timestamp"], dtype=np.int64)
    n = len(c)
    if n < 3:
        empty = np.zeros(n, dtype=np.float64)
        return BacktestResult(np.ones(n), empty, empty, empty, empty, np.full(n, -1), [], {})

    ov_on = cfg.overlay.enabled if overlay_enabled is None else bool(overlay_enabled)
    feats = indicators.compute_all_features(
        bars, cfg.alpha, btc_close=btc_close, long_only=True,
        min_half_spread_bps=float(cfg.fees.min_half_spread_bps),
    )
    plan = alpha_mod.compute_gp_plan(
        feats, cfg.alpha, cfg.gp_execution, cfg.fees, bar_minutes=cfg.bar_minutes,
        enable_tsmom=enable_tsmom, enable_resid=enable_resid, enable_ofi=enable_ofi,
        enable_funding=enable_funding, enable_soft_gate=enable_soft_gate,
    )
    aim_bps = plan["aim_weight_bps"]
    band_bps = np.zeros(n, dtype=np.int64) if disable_gp_band else plan["band_bps"]
    urg_bps = np.full(n, kernel_py.BPS_SCALE, dtype=np.int64) if force_taker_only else plan["urgency_bps"]
    maker_arr, taker_arr, hs_arr, imp_arr, adv_arr = fees_mod.vector_bar_fee_quotes(
        feats, urg_bps, cfg.fees, cfg.gp_execution.max_passive_urgency_bps
    )
    armed_arr = np.ones(n, dtype=bool) if armed is None else np.asarray(armed, dtype=bool)
    day_ids = (ts // 86_400_000).astype(np.int64)
    sim_bars: list[kernel_py.SimBar] = []
    for i in range(n):
        sig_idx = i - 1 if i > 0 else 0
        ret_bps = 0 if i == 0 else int(max(-9999, min(50_000, round(((c[i] / c[i - 1] - 1.0) if c[i - 1] > 0 else 0.0) * kernel_py.BPS_SCALE))))
        sim_bars.append(
            kernel_py.SimBar(
                day_id=int(day_ids[i]),
                w_aim_bps=int(aim_bps[sig_idx]) if i > 0 else 0,
                band_bps=int(band_bps[sig_idx]) if i > 0 else 0,
                urgency_bps=int(urg_bps[sig_idx]) if i > 0 else 0,
                maker_bps=int(maker_arr[sig_idx]),
                taker_bps=int(taker_arr[sig_idx]),
                ret_offset_bps=kernel_py.BPS_SCALE + ret_bps,
                funding_offset_bps=kernel_py.BPS_SCALE,
                armed_bar=bool(armed_arr[sig_idx]),
            )
        )

    ocfg = kernel_py.OverlayCfg.from_params(cfg.overlay)
    max_w = min(cfg.gp_execution.max_weight_bps, cfg.overlay.max_exposure_bps) if ov_on else cfg.gp_execution.max_weight_bps
    ecfg = kernel_py.ExecCfg(
        max_weight_bps=int(max_w),
        min_weight_bps=int(cfg.gp_execution.min_weight_bps),
        trade_rate_bps=int(kernel_py.BPS_SCALE if disable_gp_band else cfg.gp_execution.trade_rate_bps),
        max_passive_urgency_bps=int(0 if force_taker_only else cfg.gp_execution.max_passive_urgency_bps),
    )

    if use_native_rattle:
        steps = kernel_py.run_native_rattle_batch(ocfg, ecfg, ov_on, sim_bars)
    else:
        init_ov = kernel_py.OverlaySt(mode=kernel_py.Mode.ARMED, hwm=kernel_py.EQ_SCALE, day_id=int(day_ids[0]), day_start_eq=kernel_py.EQ_SCALE)
        st0 = kernel_py.SimState(equity=kernel_py.EQ_SCALE, weight_bps=0, overlay=init_ov, overlay_enabled=ov_on)
        steps = kernel_py.run_trace(ocfg, ecfg, st0, sim_bars)

    equity = np.empty(n, dtype=np.float64)
    bar_returns = np.zeros(n, dtype=np.float64)
    weights = np.zeros(n, dtype=np.float64)
    exec_modes = np.full(n, -1, dtype=np.int64)
    exch_fee_drag = spread_drag = impact_drag = adv_sel_drag = 0.0
    gross_eq = 1.0
    maker_fills = taker_fills = band_saves = rebalances = 0
    turnover_total = 0.0
    trades: list[TradeEvent] = []
    in_pos = False
    ep_entry_bar = ep_bars = ep_maker = ep_taker = 0
    ep_entry_px = ep_weight_sum = 0.0
    ep_net_mult = 1.0
    prev_eq_int = kernel_py.EQ_SCALE
    prev_w_bps = 0

    for i, st_out in enumerate(steps):
        equity[i] = st_out.equity_after / float(kernel_py.EQ_SCALE)
        bar_returns[i] = (st_out.equity_after / float(prev_eq_int) - 1.0) if prev_eq_int > 0 else 0.0
        w_f = st_out.weight_after_bps / float(kernel_py.BPS_SCALE)
        weights[i] = w_f
        sig_idx = i - 1 if i > 0 else 0
        sb = sim_bars[i]
        bar_r_frac = (sb.ret_offset_bps - kernel_py.BPS_SCALE) / float(kernel_py.BPS_SCALE)
        gross_eq *= 1.0 + w_f * bar_r_frac
        turn_f = st_out.turnover / float(kernel_py.BPS_SCALE)
        turnover_total += turn_f
        if st_out.turnover > 0:
            rebalances += 1
            mode = kernel_py.choose_exec_mode(sb.urgency_bps, ecfg.max_passive_urgency_bps, sb.maker_bps, sb.taker_bps)
            exec_modes[i] = mode
            if mode == 0:
                maker_fills += 1
                ep_maker += 1
                exch_fee_drag += turn_f * (cfg.fees.maker_fee_bps / 10_000.0)
                adv_sel_drag += turn_f * ((adv_arr[sig_idx] + cfg.fees.miss_penalty_bps) / 10_000.0)
            else:
                taker_fills += 1
                ep_taker += 1
                exch_fee_drag += turn_f * (cfg.fees.taker_fee_bps / 10_000.0)
                spread_drag += turn_f * (hs_arr[sig_idx] / 10_000.0)
                impact_drag += turn_f * (imp_arr[sig_idx] / 10_000.0)
        elif i > 0 and abs(sb.w_aim_bps - prev_w_bps) > 0 and abs(sb.w_aim_bps - prev_w_bps) <= sb.band_bps:
            band_saves += 1

        if not in_pos and st_out.weight_after_bps > 0:
            in_pos = True
            ep_entry_bar = i
            ep_entry_px = float(o[i])
            ep_weight_sum = w_f
            ep_bars = 1
            ep_net_mult = 1.0 + bar_returns[i]
            ep_maker = 1 if exec_modes[i] == 0 else 0
            ep_taker = 1 if exec_modes[i] == 1 else 0
        elif in_pos and st_out.weight_after_bps > 0:
            ep_weight_sum += w_f
            ep_bars += 1
            ep_net_mult *= 1.0 + bar_returns[i]
        elif in_pos and st_out.weight_after_bps == 0:
            ep_net_mult *= 1.0 + bar_returns[i]
            avg_w = ep_weight_sum / max(1, ep_bars)
            exit_px = float(o[i])
            w_net = ep_net_mult - 1.0
            trades.append(TradeEvent(ep_entry_bar, i, int(ts[ep_entry_bar]), int(ts[i]), ep_entry_px, exit_px, avg_w, (exit_px / ep_entry_px - 1.0) if ep_entry_px > 0 else 0.0, w_net / max(avg_w, 1e-6), w_net, ep_bars, "gp_exit", ep_maker, ep_taker))
            in_pos = False
        prev_eq_int = st_out.equity_after
        prev_w_bps = st_out.weight_after_bps

    total_fills = maker_fills + taker_fills
    wf = CostWaterfall(float(gross_eq - 1.0), float(exch_fee_drag), float(spread_drag), float(impact_drag), float(adv_sel_drag), 0.0, float(equity[-1] - 1.0), float(maker_fills / total_fills) if total_fills > 0 else 0.0, band_saves, rebalances, float(turnover_total))
    metrics = _compute_metrics(bar_returns, weights, c, trades, cfg.bar_minutes, turnover_total, wf, btc_close=btc_close)
    return BacktestResult(equity, bar_returns, weights, aim_bps.astype(np.float64) / kernel_py.BPS_SCALE, band_bps.astype(np.float64) / kernel_py.BPS_SCALE, exec_modes, trades, metrics, wf)


def run_v2_baseline(
    bars: dict[str, np.ndarray],
    bar_minutes: int = 60,
    taker_fee: float = 0.0010,
    slippage: float = 0.0002,
    theta_in: float = 0.25,
    theta_out: float = 0.0,
    er_min: float = 0.20,
    trail_atr: float = 3.0,
    target_vol: float = 0.40,
    max_hold_bars: int = 168,
    btc_close: np.ndarray | None = None,
) -> BacktestResult:
    """Faithful baseline port of `near-momentum-bot v2` for apples-to-apples ablation."""
    o = np.asarray(bars["open"], dtype=np.float64)
    h = np.asarray(bars["high"], dtype=np.float64)
    lo = np.asarray(bars["low"], dtype=np.float64)
    c = np.asarray(bars["close"], dtype=np.float64)
    v = np.asarray(bars["volume"], dtype=np.float64)
    tb = np.asarray(bars.get("taker_buy_volume", v * 0.5), dtype=np.float64)
    ts = np.asarray(bars["timestamp"], dtype=np.int64)
    n = len(c)

    vol = indicators.realized_vol(c, 48)
    mf = indicators.tsmom(c, 36, vol)
    ms = indicators.tsmom(c, 120, vol)
    bo = indicators.donchian_position(h, lo, c, 48)
    ofi_z, _ = indicators.structural_ofi_and_vpin(c, h, lo, v, tb, 24, 36)
    er = indicators.efficiency_ratio(c, 48)
    tma = indicators.sma(c, 200)
    atr_arr = indicators.atr(h, lo, c, 14)

    mom = 0.5 * np.tanh(mf) + 0.5 * np.tanh(ms)
    raw_score = np.clip(0.50 * mom + 0.30 * bo + 0.20 * (ofi_z / 3.0), -1.0, 1.0)
    warm = np.isfinite(mf) & np.isfinite(ms) & np.isfinite(bo) & np.isfinite(ofi_z) & np.isfinite(er) & np.isfinite(tma) & np.isfinite(vol) & np.isfinite(atr_arr)
    score = np.where(warm & (c > tma) & (er >= er_min), raw_score, 0.0)
    score = np.where(warm, score, np.nan)

    bpy = indicators.bars_per_year(bar_minutes)
    ret = np.zeros(n, dtype=np.float64)
    pos = np.zeros(n, dtype=np.float64)
    exec_modes = np.full(n, -1, dtype=np.int64)
    trades: list[TradeEvent] = []

    w = peak = fill_in = exch_drag = slip_drag = turnover = 0.0
    gross_eq = 1.0
    entry_bar = last_counted = -1
    rebalances = 0

    i = 1
    while i < n - 1:
        if w == 0.0:
            s = score[i]
            if math.isfinite(s) and s > theta_in:
                vb = vol[i]
                if math.isfinite(vb) and vb > 0:
                    w_new = min(1.0, target_vol / (vb * math.sqrt(bpy)))
                    if w_new >= 0.05:
                        w = w_new
                        entry_bar = i + 1
                        fill_in = o[entry_bar] * (1.0 + slippage)
                        peak = c[entry_bar]
                        ret[entry_bar] += w * (c[entry_bar] / fill_in - 1.0) - w * taker_fee
                        gross_eq *= 1.0 + w * (c[entry_bar] / o[entry_bar] - 1.0)
                        pos[entry_bar] = w
                        exec_modes[entry_bar] = 1
                        last_counted = entry_bar
                        exch_drag += w * taker_fee
                        slip_drag += w * slippage
                        turnover += w
                        rebalances += 1
            i += 1
            continue

        if i > entry_bar:
            r_bar = c[i] / c[i - 1] - 1.0
            ret[i] += w * r_bar
            gross_eq *= 1.0 + w * r_bar
            last_counted = i
        pos[i] = w
        peak = max(peak, c[i])

        reason = None
        if math.isfinite(score[i]) and score[i] < theta_out:
            reason = "score_fade"
        elif c[i] < peak - trail_atr * atr_arr[i]:
            reason = "trail_stop"
        elif (i - entry_bar + 1) >= max_hold_bars:
            reason = "time_stop"

        if reason is not None:
            exit_bar = i + 1
            fill_out = o[exit_bar] * (1.0 - slippage)
            ret[exit_bar] += w * (fill_out / c[i] - 1.0) - w * taker_fee
            gross_eq *= 1.0 + w * (o[exit_bar] / c[i] - 1.0)
            exec_modes[exit_bar] = 1
            exch_drag += w * taker_fee
            slip_drag += w * slippage
            turnover += w
            rebalances += 1
            gross_p = fill_out / fill_in - 1.0
            net_p = gross_p - 2.0 * taker_fee
            trades.append(TradeEvent(entry_bar, exit_bar, int(ts[entry_bar]), int(ts[exit_bar]), fill_in, fill_out, w, gross_p, net_p, net_p * w, exit_bar - entry_bar, reason, 0, 2))
            w = 0.0
        i += 1

    eq = np.cumprod(1.0 + ret)
    wf = CostWaterfall(float(gross_eq - 1.0), float(exch_drag), float(slip_drag), 0.0, 0.0, 0.0, float(eq[-1] - 1.0), 0.0, 0, rebalances, float(turnover))
    metrics = _compute_metrics(ret, pos, c, trades, bar_minutes, turnover, wf, btc_close=btc_close)
    return BacktestResult(eq, ret, pos, pos.copy(), np.zeros(n, dtype=np.float64), exec_modes, trades, metrics, wf)
