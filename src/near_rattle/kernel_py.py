"""Bit-exact Python mirror of the Rattle (.rt) & AnTT (.antt) fixed-point kernel.

Every arithmetic expression here matches:
  1. `rattle_core/antt_verified/src/*.antt` (AnTT fast + Aeneas-proved dual kernels),
  2. `rattle_core/crate/src/lib.rt` (Rattle Variant 0 Plain),
  3. `rattle_core/crate/src/variant_fast_soa.rt` (Rattle Variant 1 Branchless SoA),
  4. `rattle_core/crate/src/variant_simd_wide.rt` (Rattle Variant 2 4-Lane AVX2 SIMD),
  5. `web/engine.js` (Browser / Node.js V8 BigInt)
down to the exact integer (`0` ULP difference), enforced by `tests/test_4way_parity.py`.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from enum import IntEnum
from pathlib import Path

BPS_SCALE = 10_000
EQ_SCALE = 1_000_000
NANO_EQ_SCALE = 1_000_000_000
BPS_SQ = 100_000_000
INV_ZERO = 10_000
MASK64 = 0xFFFFFFFFFFFFFFFF


class Mode(IntEnum):
    DISARMED = 0
    ARMED = 1
    STOPPED = 2


@dataclass(frozen=True)
class OverlayCfg:
    daily_halt_keep_bps: int = 9800
    half_on_keep_bps: int = 9500
    half_clear_keep_bps: int = 9700
    full_stop_keep_bps: int = 9000
    cooldown_trades: int = 3
    tier_mult_bps: int = 5000
    transition_mult_bps: int = 5000
    min_mult_bps: int = 2500

    @classmethod
    def from_params(cls, p) -> OverlayCfg:
        return cls(
            daily_halt_keep_bps=BPS_SCALE - int(p.daily_loss_halt_bps),
            half_on_keep_bps=BPS_SCALE - int(p.hwm_half_on_bps),
            half_clear_keep_bps=BPS_SCALE - int(p.hwm_half_clear_bps),
            full_stop_keep_bps=BPS_SCALE - int(p.hwm_full_stop_bps),
            cooldown_trades=int(p.cooldown_trades_after_arm),
            tier_mult_bps=int(p.tier_mult_bps),
            transition_mult_bps=int(p.transition_mult_bps),
            min_mult_bps=int(p.min_mult_bps),
        )


@dataclass(frozen=True)
class OverlaySt:
    mode: Mode = Mode.DISARMED
    hwm: int = EQ_SCALE
    has_rearm_peak: bool = False
    rearm_peak: int = 0
    day_id: int = 0
    day_start_eq: int = EQ_SCALE
    halted_day: bool = False
    half_tier: bool = False
    cooldown_left: int = 0


@dataclass(frozen=True)
class ExecCfg:
    max_weight_bps: int = 10_000
    min_weight_bps: int = 400
    trade_rate_bps: int = 5500
    max_passive_urgency_bps: int = 6500


@dataclass(frozen=True)
class SimBar:
    day_id: int
    w_aim_bps: int
    band_bps: int
    urgency_bps: int
    maker_bps: int
    taker_bps: int
    ret_offset_bps: int
    funding_offset_bps: int
    armed_bar: bool = True


@dataclass(frozen=True)
class SimState:
    equity: int = EQ_SCALE
    weight_bps: int = 0
    overlay: OverlaySt = OverlaySt(mode=Mode.ARMED)
    overlay_enabled: bool = False


@dataclass(frozen=True)
class StepOut:
    equity_after: int
    weight_after_bps: int
    turnover: int
    exec_cost_bps: int
    fee_units: int


@dataclass(frozen=True)
class ArbCfg:
    max_weight_bps: int = 4500
    trade_rate_bps: int = 7500
    band_bps: int = 200
    max_passive_urgency_bps: int = 6500
    hysteresis_bps: int = 6
    safety_bps: int = 4
    min_fund_offset: int = 9995
    unwind_fund_floor: int = 9975
    mmr_bps: int = 500
    max_spike_mult_bps: int = 18_000


@dataclass(frozen=True)
class ArbBar:
    expected_edge_bps: int
    z_sigma_bps: int
    spot_maker_bps: int
    spot_taker_bps: int
    perp_maker_bps: int
    perp_taker_bps: int
    urgency_bps: int
    basis_pnl_offset_bps: int
    funding_event_offset_bps: int
    signal_fund_offset_bps: int
    price_spike_mult_bps: int


@dataclass(frozen=True)
class ArbState:
    equity: int = EQ_SCALE
    weight_bps: int = 0
    perp_margin_bps: int = 5000


@dataclass(frozen=True)
class ArbStepOut:
    equity_after: int
    weight_after_bps: int
    turnover: int
    dual_exec_cost_bps: int
    fee_units: int
    margin_safe: int


def isqrt_u64(n: int) -> int:
    if n < 0:
        raise ValueError("n must be non-negative")
    return math.isqrt(n)


def sqrt_impact_bps(eta_bps: int, vol_bps: int, sqrt_part: int) -> int:
    return (eta_bps * vol_bps * sqrt_part) // 100_000


def taker_friction_bps(taker_fee: int, half_spread: int, impact: int) -> int:
    return taker_fee + half_spread + impact


def adverse_selection_bps(adv_coeff_bps: int, toxicity_bps: int) -> int:
    return (adv_coeff_bps * toxicity_bps) // BPS_SCALE


def maker_expected_friction_bps(maker_fee: int, adv_sel: int, miss_penalty: int) -> int:
    return maker_fee + adv_sel + miss_penalty


def glft_net_maker_friction_bps(maker_fee: int, adv_sel: int, miss_pen: int, spread_cap: int) -> int:
    return maker_fee + max(0, (adv_sel + miss_pen) - spread_cap)


def asymmetric_legged_cost_bps(spot_maker: int, perp_taker: int) -> int:
    return spot_maker + perp_taker


def choose_exec_mode(urgency: int, max_passive: int, maker_bps: int, taker_bps: int) -> int:
    if urgency <= max_passive:
        return 0 if maker_bps <= taker_bps else 1
    return 1


def select_exec_cost_bps(urgency: int, max_passive: int, maker_bps: int, taker_bps: int) -> int:
    if urgency <= max_passive:
        return maker_bps if maker_bps <= taker_bps else taker_bps
    return taker_bps


def trade_cost_units(equity: int, turnover_bps_val: int, friction_bps: int) -> int:
    return (equity * turnover_bps_val * friction_bps) // BPS_SQ


def turnover_bps(w_old: int, w_new: int) -> int:
    return abs(w_old - w_new)


def gp_next_weight_bps(w_cur: int, w_aim: int, band: int, rate_bps: int, max_w: int) -> int:
    cur = min(w_cur, max_w)
    aim = min(w_aim, max_w)
    rate = min(rate_bps, BPS_SCALE)
    if cur <= aim:
        diff = aim - cur
        if diff <= band:
            return cur
        edge = aim - band
        delta = ((edge - cur) * rate) // BPS_SCALE
        return cur + delta
    diff = cur - aim
    if diff <= band:
        return cur
    edge = aim + band
    delta = ((cur - edge) * rate) // BPS_SCALE
    return cur - delta


def round_qty_floor(qty: int, step: int) -> int:
    if step <= 0:
        return 0
    return (qty // step) * step


def overlay_arm(st: OverlaySt, cfg: OverlayCfg) -> OverlaySt:
    if st.mode == Mode.ARMED:
        return st
    if st.mode == Mode.DISARMED:
        return OverlaySt(
            mode=Mode.ARMED, hwm=st.hwm, has_rearm_peak=st.has_rearm_peak, rearm_peak=st.rearm_peak,
            day_id=st.day_id, day_start_eq=st.day_start_eq, halted_day=False,
            half_tier=st.half_tier, cooldown_left=cfg.cooldown_trades,
        )
    return OverlaySt(
        mode=Mode.ARMED, hwm=st.hwm, has_rearm_peak=True, rearm_peak=0,
        day_id=st.day_id, day_start_eq=st.day_start_eq, halted_day=False,
        half_tier=st.half_tier, cooldown_left=cfg.cooldown_trades,
    )


def overlay_disarm(st: OverlaySt) -> OverlaySt:
    if st.mode == Mode.DISARMED:
        return st
    if st.mode == Mode.ARMED:
        return OverlaySt(
            mode=Mode.DISARMED, hwm=st.hwm, has_rearm_peak=st.has_rearm_peak, rearm_peak=st.rearm_peak,
            day_id=st.day_id, day_start_eq=st.day_start_eq, halted_day=st.halted_day,
            half_tier=st.half_tier, cooldown_left=st.cooldown_left,
        )
    return OverlaySt(
        mode=Mode.DISARMED, hwm=st.hwm, has_rearm_peak=True, rearm_peak=0,
        day_id=st.day_id, day_start_eq=st.day_start_eq, halted_day=st.halted_day,
        half_tier=st.half_tier, cooldown_left=st.cooldown_left,
    )


def on_trade_closed(st: OverlaySt) -> OverlaySt:
    return OverlaySt(
        mode=st.mode, hwm=st.hwm, has_rearm_peak=st.has_rearm_peak, rearm_peak=st.rearm_peak,
        day_id=st.day_id, day_start_eq=st.day_start_eq, halted_day=st.halted_day,
        half_tier=st.half_tier, cooldown_left=max(0, st.cooldown_left - 1),
    )


def overlay_evaluate(st: OverlaySt, cfg: OverlayCfg, eq: int, day: int) -> OverlaySt:
    same_day = day == st.day_id
    day_id1 = st.day_id if same_day else day
    day_start1 = st.day_start_eq if same_day else eq
    halted0 = st.halted_day if same_day else False
    hwm1 = max(st.hwm, eq)
    rp_cand = max(st.rearm_peak, eq)
    keep_rp = st.has_rearm_peak and rp_cand < hwm1
    rp1 = rp_cand if keep_rp else 0
    stop_ref = rp1 if keep_rp else hwm1

    if st.mode == Mode.STOPPED:
        return OverlaySt(
            mode=Mode.STOPPED, hwm=hwm1, has_rearm_peak=keep_rp, rearm_peak=rp1,
            day_id=day_id1, day_start_eq=day_start1, halted_day=halted0,
            half_tier=st.half_tier, cooldown_left=st.cooldown_left,
        )

    eq_scaled = eq * BPS_SCALE
    trip_stop = stop_ref > 0 and eq_scaled <= stop_ref * cfg.full_stop_keep_bps
    if trip_stop:
        return OverlaySt(
            mode=Mode.STOPPED, hwm=hwm1, has_rearm_peak=keep_rp, rearm_peak=rp1,
            day_id=day_id1, day_start_eq=day_start1, halted_day=halted0,
            half_tier=False, cooldown_left=st.cooldown_left,
        )

    trip_day = day_start1 > 0 and eq_scaled <= day_start1 * cfg.daily_halt_keep_bps
    halted1 = True if trip_day else halted0
    if st.half_tier:
        half1 = False if hwm1 * cfg.half_clear_keep_bps < eq_scaled else True
    else:
        half1 = True if (hwm1 > 0 and eq_scaled <= hwm1 * cfg.half_on_keep_bps) else False

    return OverlaySt(
        mode=st.mode, hwm=hwm1, has_rearm_peak=keep_rp, rearm_peak=rp1,
        day_id=day_id1, day_start_eq=day_start1, halted_day=halted1,
        half_tier=half1, cooldown_left=st.cooldown_left,
    )


def can_enter(st: OverlaySt, armed_bar: bool = True) -> bool:
    return st.mode == Mode.ARMED and (not st.halted_day) and bool(armed_bar)


def should_flatten(st: OverlaySt) -> bool:
    return st.mode == Mode.STOPPED


def size_mult_bps(st: OverlaySt, cfg: OverlayCfg) -> int:
    m1 = cfg.tier_mult_bps if st.half_tier else BPS_SCALE
    m2 = (m1 * cfg.transition_mult_bps) // BPS_SCALE if st.cooldown_left > 0 else m1
    return min(BPS_SCALE, max(m2, cfg.min_mult_bps))


def apply_bar_mtm(
    eq: int, w_next: int, turn: int, exec_cost_bps: int, ret_offset: int, fund_offset: int
) -> int:
    if BPS_SCALE <= ret_offset:
        gain = (eq * w_next * (ret_offset - BPS_SCALE)) // BPS_SQ
        eq_ret = eq + gain
    else:
        loss = (eq * w_next * (BPS_SCALE - ret_offset)) // BPS_SQ
        eq_ret = eq - loss if eq >= loss else 0

    if BPS_SCALE <= fund_offset:
        fg = (eq * w_next * (fund_offset - BPS_SCALE)) // BPS_SQ
        eq_fund = eq_ret + fg
    else:
        fl = (eq * w_next * (BPS_SCALE - fund_offset)) // BPS_SQ
        eq_fund = eq_ret - fl if eq_ret >= fl else 0

    fee = trade_cost_units(eq, turn, exec_cost_bps)
    return eq_fund - fee if eq_fund >= fee else 0


def step_sim(ocfg: OverlayCfg, ecfg: ExecCfg, st: SimState, bar: SimBar) -> tuple[SimState, StepOut]:
    ov1 = overlay_evaluate(st.overlay, ocfg, st.equity, bar.day_id) if st.overlay_enabled else st.overlay
    flatten = st.overlay_enabled and should_flatten(ov1)
    allow_inc = can_enter(ov1, bar.armed_bar) if st.overlay_enabled else bar.armed_bar
    mult = size_mult_bps(ov1, ocfg) if st.overlay_enabled else BPS_SCALE
    scaled_aim = (bar.w_aim_bps * mult) // BPS_SCALE
    raw_next = gp_next_weight_bps(st.weight_bps, scaled_aim, bar.band_bps, ecfg.trade_rate_bps, ecfg.max_weight_bps)
    if flatten:
        gated_next = 0
    elif allow_inc or raw_next <= st.weight_bps:
        gated_next = raw_next
    else:
        gated_next = st.weight_bps

    w_next = gated_next if ecfg.min_weight_bps <= gated_next else 0
    turn = turnover_bps(st.weight_bps, w_next)
    eff_urgency = BPS_SCALE if flatten else bar.urgency_bps
    exec_cost = select_exec_cost_bps(eff_urgency, ecfg.max_passive_urgency_bps, bar.maker_bps, bar.taker_bps)
    fee = trade_cost_units(st.equity, turn, exec_cost)
    eq_next = apply_bar_mtm(st.equity, w_next, turn, exec_cost, bar.ret_offset_bps, bar.funding_offset_bps)
    st_next = SimState(equity=eq_next, weight_bps=w_next, overlay=ov1, overlay_enabled=st.overlay_enabled)
    out = StepOut(equity_after=eq_next, weight_after_bps=w_next, turnover=turn, exec_cost_bps=exec_cost, fee_units=fee)
    return st_next, out


def run_trace(ocfg: OverlayCfg, ecfg: ExecCfg, st: SimState, bars: list[SimBar]) -> list[StepOut]:
    cur = st
    out: list[StepOut] = []
    for bar in bars:
        cur, step_out = step_sim(ocfg, ecfg, cur, bar)
        out.append(step_out)
    return out


# ============================================================================
# New v2 Delta-Neutral OU Basis, GLFT L2 Quoting & Margin Safety Mirrors
# ============================================================================


def dual_leg_wealth(reserve: int, q_spot: int, q_perp: int, s0: int, b0: int, s1: int, b1: int) -> int:
    a = reserve + s1 * q_spot + (s0 + b0) * q_perp
    d1 = s0 * q_spot
    after1 = a - d1 if a >= d1 else 0
    d2 = (s1 + b1) * q_perp
    return after1 - d2 if after1 >= d2 else 0


def dual_roundtrip_cost_bps(spot_cost: int, perp_cost: int, safety_bps: int) -> int:
    return 2 * (spot_cost + perp_cost) + safety_bps


def ou_entry_threshold_bps(spot_cost: int, perp_cost: int, safety_bps: int, z_sigma_bps: int) -> int:
    return dual_roundtrip_cost_bps(spot_cost, perp_cost, safety_bps) + z_sigma_bps


def ou_exit_threshold_bps(entry_thresh: int, hysteresis_bps: int) -> int:
    return max(0, entry_thresh - hysteresis_bps)


def ou_should_enter(expected_edge_bps: int, entry_thresh: int, fund_offset: int, min_fund_offset: int) -> bool:
    return entry_thresh <= expected_edge_bps and min_fund_offset <= fund_offset


def ou_should_exit(expected_edge_bps: int, exit_thresh: int, fund_offset: int, unwind_fund_floor: int) -> bool:
    return expected_edge_bps <= exit_thresh or fund_offset <= unwind_fund_floor


def ou_next_target_bps(
    cur_w: int,
    max_w: int,
    expected_edge_bps: int,
    entry_t: int,
    exit_t: int,
    fund_offset: int,
    min_fund_offset: int,
    unwind_fund_floor: int,
) -> int:
    cw = min(cur_w, max_w)
    if ou_should_exit(expected_edge_bps, exit_t, fund_offset, unwind_fund_floor):
        return 0
    if ou_should_enter(expected_edge_bps, entry_t, fund_offset, min_fund_offset):
        return max_w
    return cw


def glft_reservation_px(mid_px: int, inv_offset: int, gamma_ticks: int) -> int:
    if INV_ZERO <= inv_offset:
        skew = ((inv_offset - INV_ZERO) * gamma_ticks) // BPS_SCALE
        return max(0, mid_px - skew)
    skew = ((INV_ZERO - inv_offset) * gamma_ticks) // BPS_SCALE
    return mid_px + skew


def glft_half_spread_ticks(base_half_ticks: int, vol_ticks: int, vpin_bps: int, vpin_coeff_ticks: int) -> int:
    return base_half_ticks + vol_ticks + (vpin_bps * vpin_coeff_ticks) // BPS_SCALE


def glft_bid_px(res_px: int, half_spread: int) -> int:
    return max(0, res_px - half_spread)


def glft_ask_px(res_px: int, half_spread: int) -> int:
    return res_px + half_spread


def glft_bid_lots(base_lots: int, inv_offset: int, max_inv_offset: int) -> int:
    return 0 if max_inv_offset <= inv_offset else base_lots


def glft_ask_lots(base_lots: int, inv_offset: int, min_inv_offset: int) -> int:
    return 0 if inv_offset <= min_inv_offset else base_lots


def rebalance_spot_to_perp(spot_usd: int, perp_usd: int, xfer: int) -> tuple[int, int]:
    amt = min(spot_usd, xfer)
    return (spot_usd - amt, perp_usd + amt)


def perp_equity_after_spike(perp_margin: int, short_notional: int, price_mult_bps: int) -> int:
    delta = max(0, price_mult_bps - BPS_SCALE)
    loss = (short_notional * delta) // BPS_SCALE
    return max(0, perp_margin - loss)


def perp_maint_margin_req(short_notional: int, price_mult_bps: int, mmr_bps: int) -> int:
    return (short_notional * price_mult_bps * mmr_bps) // BPS_SQ


def step_arb_bar(cfg: ArbCfg, st: ArbState, bar: ArbBar) -> tuple[ArbState, ArbStepOut]:
    spot_c = select_exec_cost_bps(bar.urgency_bps, cfg.max_passive_urgency_bps, bar.spot_maker_bps, bar.spot_taker_bps)
    perp_c = select_exec_cost_bps(bar.urgency_bps, cfg.max_passive_urgency_bps, bar.perp_maker_bps, bar.perp_taker_bps)
    dual_c = spot_c + perp_c
    entry_t = ou_entry_threshold_bps(spot_c, perp_c, cfg.safety_bps, bar.z_sigma_bps)
    exit_t = ou_exit_threshold_bps(entry_t, cfg.hysteresis_bps)
    raw_aim = ou_next_target_bps(
        st.weight_bps, cfg.max_weight_bps, bar.expected_edge_bps, entry_t, exit_t,
        bar.signal_fund_offset_bps, cfg.min_fund_offset, cfg.unwind_fund_floor,
    )
    is_safe = bar.price_spike_mult_bps <= cfg.max_spike_mult_bps
    eff_aim = raw_aim if is_safe else 0
    w_next = gp_next_weight_bps(st.weight_bps, eff_aim, cfg.band_bps, cfg.trade_rate_bps, cfg.max_weight_bps)
    turn = turnover_bps(st.weight_bps, w_next)
    fee = trade_cost_units(st.equity, turn, dual_c)
    eq_next = apply_bar_mtm(
        st.equity, w_next, turn, dual_c, bar.basis_pnl_offset_bps, bar.funding_event_offset_bps
    )
    st_next = ArbState(equity=eq_next, weight_bps=w_next, perp_margin_bps=st.perp_margin_bps)
    out = ArbStepOut(
        equity_after=eq_next,
        weight_after_bps=w_next,
        turnover=turn,
        dual_exec_cost_bps=dual_c,
        fee_units=fee,
        margin_safe=1 if is_safe else 0,
    )
    return st_next, out


def run_arb_trace(cfg: ArbCfg, st: ArbState, bars: list[ArbBar]) -> list[ArbStepOut]:
    cur = st
    out: list[ArbStepOut] = []
    for b in bars:
        cur, step_out = step_arb_bar(cfg, cur, b)
        out.append(step_out)
    return out


# ============================================================================
# v3 Bellman Continuation, Unified Portfolio Margin, Knapsack & HF Microstructure
# ============================================================================


def bellman_should_exit(
    expected_edge_bps: int,
    exit_floor_bps: int,
    fund_offset: int,
    unwind_fund_floor: int,
    pre_settle_lock: int,
) -> bool:
    return fund_offset <= unwind_fund_floor or (pre_settle_lock == 0 and expected_edge_bps <= exit_floor_bps)


def bellman_next_target_bps(
    cur_w: int,
    target_w: int,
    max_w: int,
    expected_edge_bps: int,
    entry_t: int,
    exit_floor: int,
    fund_offset: int,
    min_fund_offset: int,
    unwind_fund_floor: int,
    pre_settle_lock: int,
) -> int:
    cw = min(cur_w, max_w)
    tw = min(target_w, max_w)
    if bellman_should_exit(expected_edge_bps, exit_floor, fund_offset, unwind_fund_floor, pre_settle_lock):
        return 0
    if ou_should_enter(expected_edge_bps, entry_t, fund_offset, min_fund_offset):
        return tw
    return cw


def uni_haircut_loss(hedged_notional: int, price_mult_bps: int, c_spot_bps: int) -> int:
    hc = max(0, BPS_SCALE - c_spot_bps)
    return (hedged_notional * price_mult_bps * hc) // BPS_SQ


def uni_adj_equity_after_spike(equity: int, hedged_notional: int, price_mult_bps: int, c_spot_bps: int) -> int:
    return max(0, equity - uni_haircut_loss(hedged_notional, price_mult_bps, c_spot_bps))


def apply_bar_mtm_exact(
    eq_nano: int, w_next: int, turn: int, exec_cost_bps: int, ret_offset: int, fund_offset: int
) -> int:
    return apply_bar_mtm(eq_nano, w_next, turn, exec_cost_bps, ret_offset, fund_offset)


def rotation_should_replace(
    incumbent_edge: int, challenger_edge: int, exit_cost_a: int, entry_cost_b: int, rot_margin_bps: int
) -> bool:
    return (incumbent_edge + exit_cost_a + entry_cost_b + rot_margin_bps) <= challenger_edge


def alloc_cap_step(rem_budget: int, desired_w: int, per_asset_cap: int) -> tuple[int, int]:
    w = min(rem_budget, min(desired_w, per_asset_cap))
    return (w, rem_budget - w)


def alloc_knapsack_list(rem_budget: int, per_asset_cap: int, desired: list[int]) -> list[int]:
    rem = rem_budget
    out: list[int] = []
    for d in desired:
        w, rem = alloc_cap_step(rem, d, per_asset_cap)
        out.append(w)
    return out


def hawkes_decay_bps(dt_ms: int, tau_ms: int) -> int:
    num = 2 * tau_ms * tau_ms
    denom = num + 2 * tau_ms * dt_ms + dt_ms * dt_ms
    if denom <= 0:
        return BPS_SCALE
    return (BPS_SCALE * num) // denom


def hawkes_step_intensity(prev_lam: int, dt_ms: int, tau_ms: int, jump_imp: int) -> int:
    return (prev_lam * hawkes_decay_bps(dt_ms, tau_ms)) // BPS_SCALE + jump_imp


def hawkes_imbalance_centered(buy_lam: int, sell_lam: int, eps: int) -> int:
    tot = buy_lam + sell_lam + eps
    if tot <= 0:
        return BPS_SCALE
    up = (buy_lam * BPS_SCALE) // tot
    dn = (sell_lam * BPS_SCALE) // tot
    return max(0, BPS_SCALE + up - dn)


def hawkes_toxic_cancel_ask(imb_centered: int, tox_thresh_bps: int) -> bool:
    return (BPS_SCALE + tox_thresh_bps) <= imb_centered


def hawkes_toxic_cancel_bid(imb_centered: int, tox_thresh_bps: int) -> bool:
    return imb_centered <= max(0, BPS_SCALE - tox_thresh_bps)


def gtx_bid_admitted(bid_ticks: int, mkt_ask_ticks: int) -> bool:
    return (bid_ticks + 1) <= mkt_ask_ticks


def gtx_ask_admitted(ask_ticks: int, mkt_bid_ticks: int) -> bool:
    return (mkt_bid_ticks + 1) <= ask_ticks


def fifo_queue_step(order_lots: int, q_ahead: int, trade_lots: int, is_through: int) -> tuple[int, int]:
    if is_through >= 1:
        return (min(order_lots, trade_lots), q_ahead)
    return (min(order_lots, max(0, trade_lots - q_ahead)), max(0, q_ahead - trade_lots))


def quote_preserve_priority(cur_on: int, cur_ticks: int, new_ticks: int, toxic_cancel: int) -> bool:
    return cur_on >= 1 and toxic_cancel == 0 and cur_ticks == new_ticks


def hf_req_disloc_bps(dual_fee_bps: int, lat_guard_bps: int, base_edge_bps: int) -> int:
    return max(dual_fee_bps + lat_guard_bps, base_edge_bps)


def hf_add_lots_capped(cur_lots: int, max_lots: int, lot_size: int) -> int:
    return min(lot_size, max(0, max_lots - cur_lots))


def hf_red_lots_capped(cur_lots: int, lot_size: int) -> int:
    return min(lot_size, cur_lots)


def hf_apply_fill_lots(cur_lots: int, max_lots: int, add_fill: int, red_fill: int) -> int:
    up = min(max_lots, cur_lots + add_fill)
    return up - min(up, red_fill)


def bench_arb_ticks(n_ticks: int = 100_000) -> dict[str, object]:
    """Deterministic xorshift64* 8-asset benchmark identical to `main.rt --mode bench` (0-diff FNV-1a!)."""
    n_ticks = (n_ticks // 8) * 8
    n_steps = n_ticks // 8
    cfg = ArbCfg()
    rng = 0x9E3779B97F4A7C15

    # Pre-generate SoA lists matching main.rt generate_bench_batch bit-for-bit
    edges = [0] * n_ticks
    zsigs = [0] * n_ticks
    smks = [0] * n_ticks
    stks = [0] * n_ticks
    pmks = [0] * n_ticks
    ptks = [0] * n_ticks
    urgs = [0] * n_ticks
    bos = [0] * n_ticks
    fos = [0] * n_ticks
    sfos = [0] * n_ticks
    sps = [0] * n_ticks

    for i in range(n_ticks):
        rng ^= (rng >> 12) & MASK64
        rng ^= (rng << 25) & MASK64
        rng ^= (rng >> 27) & MASK64
        r1 = (rng * 0x2545F4914F6CDD1D) & MASK64

        rng ^= (rng >> 12) & MASK64
        rng ^= (rng << 25) & MASK64
        rng ^= (rng >> 27) & MASK64
        r2 = (rng * 0x2545F4914F6CDD1D) & MASK64

        edges[i] = 8 + (r1 % 48)
        zsigs[i] = 4 + ((r1 >> 8) % 12)
        smks[i] = 2 + ((r1 >> 16) % 4)
        stks[i] = 9 + ((r1 >> 20) % 6)
        pmks[i] = 2 + ((r1 >> 24) % 3)
        ptks[i] = 5 + ((r1 >> 28) % 5)
        urgs[i] = 1500 + ((r1 >> 32) % 7500)
        bos[i] = 9985 + (r2 % 33)
        fos[i] = (9997 + ((r2 >> 10) % 9)) if ((i >> 2) % 8 == 0) else 10_000
        sfos[i] = 9970 + ((r2 >> 18) % 40)
        sps[i] = 18_400 if ((r2 >> 30) % 512 == 0) else (10_000 + ((r2 >> 36) % 300))

    eq = [EQ_SCALE] * 8
    wt = [0] * 8
    h = 0xCBF29CE484222325
    chunk_steps = max(1, min(125, n_steps))
    chunk_ns: list[float] = []

    t_all0 = time.perf_counter_ns()
    offset = 0
    while offset < n_steps:
        end = min(n_steps, offset + chunk_steps)
        t0 = time.perf_counter_ns()
        for idx in range(offset, end):
            base = idx * 8
            for lane in range(8):
                k = base + lane
                st = ArbState(equity=eq[lane], weight_bps=wt[lane], perp_margin_bps=5000)
                bar = ArbBar(
                    edges[k], zsigs[k], smks[k], stks[k], pmks[k], ptks[k],
                    urgs[k], bos[k], fos[k], sfos[k], sps[k],
                )
                st_n, out = step_arb_bar(cfg, st, bar)
                eq[lane] = st_n.equity
                wt[lane] = st_n.weight_bps
                mix = (
                    out.equity_after
                    + ((out.weight_after_bps << 1) & MASK64)
                    + ((out.turnover << 17) & MASK64)
                    + ((out.fee_units << 33) & MASK64)
                    + ((out.dual_exec_cost_bps << 49) & MASK64)
                    + out.margin_safe
                ) & MASK64
                h = ((h ^ mix) * 0x100000001B3) & MASK64
        dt = time.perf_counter_ns() - t0
        chunk_ns.append(dt / float((end - offset) * 8))
        offset = end

    total_ns = time.perf_counter_ns() - t_all0
    chunk_ns.sort()
    m = len(chunk_ns)
    return {
        "id": "python_cpython",
        "label": "Python 3.12 Fixed-Point Reference",
        "ticks": n_ticks,
        "total_ns": total_ns,
        "m_ticks_per_sec": round(n_ticks / (total_ns / 1_000.0), 4),
        "mean_ns_per_tick": round(total_ns / float(n_ticks), 2),
        "p50_ns": round(chunk_ns[m // 2], 2),
        "p99_ns": round(chunk_ns[(m * 99) // 100], 2),
        "p999_ns": round(chunk_ns[(m * 999) // 1000], 2),
        "checksum": f"{h:016x}",
    }


def compute_parity_vectors() -> dict[str, object]:
    """Compute all 22 canonical test vectors identical to `ParityVectors.antt` and `main.rt`."""
    v_impact_1 = sqrt_impact_bps(45, 120, 100)
    v_taker_1 = taker_friction_bps(10, 3, v_impact_1)
    v_maker_1 = maker_expected_friction_bps(2, adverse_selection_bps(8, 5000), 3)
    v_sel_passive = select_exec_cost_bps(4000, 6500, v_maker_1, v_taker_1)
    v_sel_urgent = select_exec_cost_bps(8000, 6500, v_maker_1, v_taker_1)
    v_gp_in_band = gp_next_weight_bps(4000, 4400, 500, 5500, 10_000)
    v_gp_up = gp_next_weight_bps(2000, 7500, 500, 5500, 10_000)
    v_gp_down = gp_next_weight_bps(8000, 2000, 600, 5500, 10_000)
    v_lot_round = round_qty_floor(1_234_567, 1000)

    ocfg = OverlayCfg()
    init_ov = OverlaySt(mode=Mode.ARMED, hwm=1_000_000, day_id=1, day_start_eq=1_000_000)
    s1 = overlay_evaluate(init_ov, ocfg, 890_000, 1)
    s2 = overlay_arm(s1, ocfg)
    s3 = overlay_evaluate(s2, ocfg, 890_000, 2)
    v_ov_mult_after_rearm = size_mult_bps(s3, ocfg)

    ecfg = ExecCfg()
    bars = [
        SimBar(1, 6000, 400, 4000, 9, 18, 10120, 9998, True),
        SimBar(1, 3400, 500, 4500, 9, 18, 9940, 10000, True),
        SimBar(2, 8500, 400, 7500, 10, 20, 10250, 10005, True),
        SimBar(2, 1000, 300, 3000, 8, 16, 9880, 10000, True),
    ]
    st0 = SimState(equity=1_000_000, weight_bps=0, overlay=init_ov, overlay_enabled=True)
    trace = [asdict(step) for step in run_trace(ocfg, ecfg, st0, bars)]

    # v2 Delta-Neutral OU Basis, GLFT L2 Quoting & Margin Safety vectors
    v_ou_entry_thresh = ou_entry_threshold_bps(4, 3, 4, 12)
    v_ou_target_enter = ou_next_target_bps(0, 4500, 35, v_ou_entry_thresh, ou_exit_threshold_bps(v_ou_entry_thresh, 6), 10002, 9995, 9975)
    v_ou_target_hold = ou_next_target_bps(3000, 4500, 26, v_ou_entry_thresh, ou_exit_threshold_bps(v_ou_entry_thresh, 6), 10001, 9995, 9975)
    v_glft_res_skewed = glft_reservation_px(50000, 12500, 120)
    v_glft_bid_1 = glft_bid_px(v_glft_res_skewed, glft_half_spread_ticks(10, 8, 4500, 60))
    v_glft_ask_1 = glft_ask_px(v_glft_res_skewed, glft_half_spread_ticks(10, 8, 4500, 60))
    v_dn_shock_up = dual_leg_wealth(50_000_000, 100, 100, 40_000, 300, 60_000, 50)
    v_dn_shock_down = dual_leg_wealth(50_000_000, 100, 100, 40_000, 300, 24_000, 50)
    v_margin_eq_80pct_spike = perp_equity_after_spike(500_000, 500_000, 18_000)
    v_margin_req_80pct_spike = perp_maint_margin_req(500_000, 18_000, 500)

    acfg = ArbCfg()
    arb_bars = [
        ArbBar(34, 8, 4, 12, 3, 8, 4000, 10006, 10000, 10002, 10120),
        ArbBar(24, 8, 4, 12, 3, 8, 3500, 10009, 10004, 10003, 10090),
        ArbBar(18, 8, 4, 12, 3, 8, 8000, 9994, 10000, 9970, 10200),
        ArbBar(40, 8, 4, 12, 3, 8, 4000, 10002, 10000, 10005, 18500),
    ]
    ast0 = ArbState(equity=1_000_000, weight_bps=0, perp_margin_bps=5000)
    arb_trace = [asdict(step) for step in run_arb_trace(acfg, ast0, arb_bars)]

    return {
        "v_impact_1": v_impact_1,
        "v_taker_1": v_taker_1,
        "v_maker_1": v_maker_1,
        "v_sel_passive": v_sel_passive,
        "v_sel_urgent": v_sel_urgent,
        "v_gp_in_band": v_gp_in_band,
        "v_gp_up": v_gp_up,
        "v_gp_down": v_gp_down,
        "v_lot_round": v_lot_round,
        "v_ov_mult_after_rearm": v_ov_mult_after_rearm,
        "v_trace_out": trace,
        "v_ou_entry_thresh": v_ou_entry_thresh,
        "v_ou_target_enter": v_ou_target_enter,
        "v_ou_target_hold": v_ou_target_hold,
        "v_glft_res_skewed": v_glft_res_skewed,
        "v_glft_bid_1": v_glft_bid_1,
        "v_glft_ask_1": v_glft_ask_1,
        "v_dn_shock_up": v_dn_shock_up,
        "v_dn_shock_down": v_dn_shock_down,
        "v_margin_eq_80pct_spike": v_margin_eq_80pct_spike,
        "v_margin_req_80pct_spike": v_margin_req_80pct_spike,
        "v_arb_trace_out": arb_trace,
        "v_glft_net_maker": glft_net_maker_friction_bps(2, 3, 2, 2),
        "v_bellman_exit": 1 if bellman_should_exit(1, 2, 9998, 9965, 1) else 0,
        "v_bellman_target": bellman_next_target_bps(0, 3000, 3000, 28, 21, 2, 10004, 10001, 9965, 0),
        "v_uni_adj_eq": uni_adj_equity_after_spike(1_000_000, 900_000, 20_000, 8_000),
        "v_rot_replace": 1 if rotation_should_replace(12, 31, 6, 6, 4) else 0,
        "v_knapsack_sum": sum(alloc_knapsack_list(9000, 3000, [4000, 3500, 2500, 3000])),
        "v_hawkes_decay": hawkes_decay_bps(200, 400),
        "v_hawkes_imb": hawkes_imbalance_centered(4500, 1500, 1000),
        "v_gtx_bid_ok": 1 if gtx_bid_admitted(3027, 3028) else 0,
        "v_fifo_touch_blocked": fifo_queue_step(125_000, 500_000, 400_000, 0)[0],
        "v_fifo_touch_partial": fifo_queue_step(125_000, 500_000, 580_000, 0)[0],
        "v_hf_req_disloc": hf_req_disloc_bps(20, 15, 35),
    }


def _native_rattle_cmd(mode: str) -> list[str]:
    if sys.platform != "win32":
        bin_p = Path.home() / ".cache" / "near-rattle-toolchain" / "bin" / "rattle_kernel"
        if not bin_p.exists():
            root = Path(__file__).resolve().parent.parent.parent
            subprocess.run([sys.executable, str(root / "tools" / "rattle_transpile.py"), "--build"], check=True)
        return [str(bin_p), "--mode", mode]
    return ["wsl", "-d", "Ubuntu", "--", "bash", "-lc", f'"$HOME/.cache/near-rattle-toolchain/bin/rattle_kernel" --mode {mode}']


def run_native_rattle_batch(
    ocfg: OverlayCfg, ecfg: ExecCfg, overlay_enabled: bool, bars: list[SimBar]
) -> list[StepOut]:
    """Delegate v1 batch simulation to compiled native Rattle binary."""
    header = ",".join(
        str(x)
        for x in [
            ocfg.daily_halt_keep_bps, ocfg.half_on_keep_bps, ocfg.half_clear_keep_bps, ocfg.full_stop_keep_bps,
            ocfg.cooldown_trades, ocfg.tier_mult_bps, ocfg.transition_mult_bps, ocfg.min_mult_bps,
            ecfg.max_weight_bps, ecfg.min_weight_bps, ecfg.trade_rate_bps, ecfg.max_passive_urgency_bps,
            1 if overlay_enabled else 0,
        ]
    )
    rows = [header]
    for b in bars:
        rows.append(
            f"{b.day_id},{b.w_aim_bps},{b.band_bps},{b.urgency_bps},"
            f"{b.maker_bps},{b.taker_bps},{b.ret_offset_bps},{b.funding_offset_bps},"
            f"{1 if b.armed_bar else 0}"
        )
    proc = subprocess.run(
        _native_rattle_cmd("batch-csv"),
        input=("\n".join(rows) + "\n").encode("utf-8"),
        capture_output=True,
        timeout=60,
        check=True,
    )
    out: list[StepOut] = []
    for line in proc.stdout.decode("utf-8", errors="replace").splitlines()[1:]:
        parts = line.strip().split(",")
        if len(parts) == 5:
            out.append(StepOut(*(int(p) for p in parts)))
    return out


def run_native_rattle_arb_batch(cfg: ArbCfg, perp_margin_bps: int, bars: list[ArbBar]) -> list[ArbStepOut]:
    """Delegate v2 delta-neutral arbitrage batch simulation to compiled native Rattle binary."""
    header = ",".join(
        str(x)
        for x in [
            cfg.max_weight_bps, cfg.trade_rate_bps, cfg.band_bps, cfg.max_passive_urgency_bps,
            cfg.hysteresis_bps, cfg.safety_bps, cfg.min_fund_offset, cfg.unwind_fund_floor,
            cfg.mmr_bps, cfg.max_spike_mult_bps, perp_margin_bps,
        ]
    )
    rows = [header]
    for b in bars:
        rows.append(
            f"{b.expected_edge_bps},{b.z_sigma_bps},{b.spot_maker_bps},{b.spot_taker_bps},"
            f"{b.perp_maker_bps},{b.perp_taker_bps},{b.urgency_bps},{b.basis_pnl_offset_bps},"
            f"{b.funding_event_offset_bps},{b.signal_fund_offset_bps},{b.price_spike_mult_bps}"
        )
    proc = subprocess.run(
        _native_rattle_cmd("arb-batch-csv"),
        input=("\n".join(rows) + "\n").encode("utf-8"),
        capture_output=True,
        timeout=90,
        check=True,
    )
    out: list[ArbStepOut] = []
    for line in proc.stdout.decode("utf-8", errors="replace").splitlines()[1:]:
        parts = line.strip().split(",")
        if len(parts) == 6:
            out.append(ArbStepOut(*(int(p) for p in parts)))
    return out


def save_overlay_state(st: OverlaySt, path: str | Path) -> None:
    import os

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    data = asdict(st)
    data["mode"] = st.mode.name.lower()
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def load_overlay_state(path: str | Path) -> OverlaySt:
    p = Path(path)
    if not p.exists():
        return OverlaySt()
    data = json.loads(p.read_text(encoding="utf-8"))
    mode_str = str(data.get("mode", "disarmed")).upper()
    mode = Mode[mode_str] if mode_str in Mode.__members__ else Mode.DISARMED
    return OverlaySt(
        mode=mode,
        hwm=int(data.get("hwm", EQ_SCALE)),
        has_rearm_peak=bool(data.get("has_rearm_peak", False)),
        rearm_peak=int(data.get("rearm_peak", 0)),
        day_id=int(data.get("day_id", 0)),
        day_start_eq=int(data.get("day_start_eq", EQ_SCALE)),
        halted_day=bool(data.get("halted_day", False)),
        half_tier=bool(data.get("half_tier", False)),
        cooldown_left=int(data.get("cooldown_left", 0)),
    )
