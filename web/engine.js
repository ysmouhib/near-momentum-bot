/**
 * Bit-exact JavaScript/BigInt ES-module mirror of the Anthropic Rattle (.rt) /
 * AnTT (.antt) fixed-point kernel (Fees, Execution, Overlay, Accounting,
 * DeltaNeutral, BasisOu, GlftQuotes, MarginSafety), plus client-side Dual-Leg
 * GLFT/OU Simulator and 1,000,000-tick V8 benchmark harness.
 *
 * Pinned bit-for-bit (0 ULP difference) across all 6 execution engines:
 *   AnTT nf == Rattle Plain == Rattle Fast SoA == Rattle 4-Lane AVX2 SIMD == Python == V8 JS
 */

export const BPS_SCALE = 10000n;
export const EQ_SCALE = 1000000n;
export const BPS_SQ = 100000000n;
export const INV_ZERO = 10000n;
const MASK64 = 0xffffffffffffffffn;

export const Mode = Object.freeze({
  DISARMED: 0,
  ARMED: 1,
  STOPPED: 2,
});

export function isqrtBigInt(n) {
  let x = BigInt(n);
  if (x < 0n) throw new RangeError("negative isqrt");
  if (x < 2n) return x;
  let lo = 1n;
  let hi = 1n << BigInt((x.toString(2).length + 1) >> 1);
  if (hi > x) hi = x;
  let ans = 1n;
  while (lo <= hi) {
    const mid = lo + ((hi - lo) >> 1n);
    if (mid <= x / mid) {
      ans = mid;
      lo = mid + 1n;
    } else {
      hi = mid - 1n;
    }
  }
  return ans;
}

export function sqrtImpactBps(etaBps, volBps, sqrtPart) {
  return Number((BigInt(etaBps) * BigInt(volBps) * BigInt(sqrtPart)) / 100000n);
}

export function takerFrictionBps(takerFee, halfSpread, impact) {
  return Number(BigInt(takerFee) + BigInt(halfSpread) + BigInt(impact));
}

export function adverseSelectionBps(advCoeffBps, toxicityBps) {
  return Number((BigInt(advCoeffBps) * BigInt(toxicityBps)) / BPS_SCALE);
}

export function makerExpectedFrictionBps(makerFee, advSel, missPenalty) {
  return Number(BigInt(makerFee) + BigInt(advSel) + BigInt(missPenalty));
}

export function glftNetMakerFrictionBps(makerFee, advSel, missPen, spreadCap) {
  const s = BigInt(advSel) + BigInt(missPen);
  const c = BigInt(spreadCap);
  return Number(BigInt(makerFee) + (s >= c ? s - c : 0n));
}

export function bellmanShouldExit(edge, exitFloor, fundOff, unwFloor, lock) {
  return fundOff <= unwFloor || (lock === 0 && edge <= exitFloor);
}

export function bellmanNextTargetBps(curW, targetW, maxW, edge, entryT, exitFloor, fundOff, minFund, unwFloor, lock) {
  const cw = Math.min(curW, maxW);
  const tw = Math.min(targetW, maxW);
  if (bellmanShouldExit(edge, exitFloor, fundOff, unwFloor, lock)) return 0;
  if (ouShouldEnter(edge, entryT, fundOff, minFund)) return tw;
  return cw;
}

export function uniAdjEquityAfterSpike(equity, hedgedNotional, pmBps, cSpotBps) {
  const hc = BPS_SCALE >= BigInt(cSpotBps) ? BPS_SCALE - BigInt(cSpotBps) : 0n;
  const loss = (BigInt(hedgedNotional) * BigInt(pmBps) * hc) / BPS_SQ;
  const e = BigInt(equity);
  return Number(e >= loss ? e - loss : 0n);
}

export function rotationShouldReplace(incEdge, chalEdge, exitA, entryB, rotMargin) {
  return BigInt(incEdge) + BigInt(exitA) + BigInt(entryB) + BigInt(rotMargin) <= BigInt(chalEdge);
}

export function allocKnapsackSum(remBudget, cap, desiredList) {
  let rem = remBudget;
  let tot = 0;
  for (const d of desiredList) {
    const w = Math.min(rem, Math.min(d, cap));
    tot += w;
    rem -= w;
  }
  return tot;
}

export function hawkesDecayBps(dtMs, tauMs) {
  const t = BigInt(tauMs);
  const d = BigInt(dtMs);
  const num = 2n * t * t;
  const denom = num + 2n * t * d + d * d;
  if (denom <= 0n) return Number(BPS_SCALE);
  return Number((BPS_SCALE * num) / denom);
}

export function hawkesImbalanceCentered(buyLam, sellLam, eps) {
  const b = BigInt(buyLam);
  const s = BigInt(sellLam);
  const tot = b + s + BigInt(eps);
  if (tot <= 0n) return Number(BPS_SCALE);
  const up = (b * BPS_SCALE) / tot;
  const dn = (s * BPS_SCALE) / tot;
  const sum = BPS_SCALE + up;
  return Number(sum >= dn ? sum - dn : 0n);
}

export function hawkesToxicCancelAsk(imbCentered, toxThreshBps) {
  return BPS_SCALE + BigInt(toxThreshBps) <= BigInt(imbCentered);
}

export function gtxBidAdmitted(bidTicks, mktAskTicks) {
  return BigInt(bidTicks) + 1n <= BigInt(mktAskTicks);
}

export function gtxAskAdmitted(askTicks, mktBidTicks) {
  return BigInt(mktBidTicks) + 1n <= BigInt(askTicks);
}

export function fifoQueueStep(orderLots, qAhead, tradeLots, isThrough) {
  if (isThrough >= 1) return [Math.min(orderLots, tradeLots), qAhead];
  return [Math.min(orderLots, Math.max(0, tradeLots - qAhead)), Math.max(0, qAhead - tradeLots)];
}

export function hfReqDislocBps(dualFee, latGuard, baseEdge) {
  return Math.max(dualFee + latGuard, baseEdge);
}

export function hfApplyFillLots(curLots, maxLots, addFill, redFill) {
  const m = BigInt(maxLots);
  const sum = BigInt(curLots) + BigInt(addFill);
  const up = m <= sum ? m : sum;
  const r = BigInt(redFill);
  const sub = up <= r ? up : r;
  return Number(up - sub);
}

export function chooseExecMode(urgency, maxPassive, makerBps, takerBps) {
  if (BigInt(urgency) <= BigInt(maxPassive)) {
    return BigInt(makerBps) <= BigInt(takerBps) ? 0 : 1;
  }
  return 1;
}

export function selectExecCostBps(urgency, maxPassive, makerBps, takerBps) {
  if (BigInt(urgency) <= BigInt(maxPassive)) {
    return BigInt(makerBps) <= BigInt(takerBps) ? Number(makerBps) : Number(takerBps);
  }
  return Number(takerBps);
}

export function tradeCostUnits(equity, turnoverBpsVal, frictionBps) {
  return Number((BigInt(equity) * BigInt(turnoverBpsVal) * BigInt(frictionBps)) / BPS_SQ);
}

export function turnoverBps(wOld, wNew) {
  const a = BigInt(wOld);
  const b = BigInt(wNew);
  return Number(a >= b ? a - b : b - a);
}

export function gpNextWeightBps(wCur, wAim, band, rateBps, maxW) {
  const mw = BigInt(maxW);
  const cur = BigInt(wCur) <= mw ? BigInt(wCur) : mw;
  const aim = BigInt(wAim) <= mw ? BigInt(wAim) : mw;
  const bnd = BigInt(band);
  const rate = BigInt(rateBps) <= BPS_SCALE ? BigInt(rateBps) : BPS_SCALE;
  if (cur <= aim) {
    const diff = aim - cur;
    if (diff <= bnd) return Number(cur);
    const edge = aim - bnd;
    const delta = ((edge - cur) * rate) / BPS_SCALE;
    return Number(cur + delta);
  }
  const diff = cur - aim;
  if (diff <= bnd) return Number(cur);
  const edge = aim + bnd;
  const delta = ((cur - edge) * rate) / BPS_SCALE;
  return Number(cur - delta);
}

export function roundQtyFloor(qty, step) {
  const s = BigInt(step);
  if (s <= 0n) return 0;
  return Number((BigInt(qty) / s) * s);
}

export function overlayArm(st, cfg) {
  if (st.mode === Mode.ARMED) return { ...st };
  if (st.mode === Mode.DISARMED) {
    return { ...st, mode: Mode.ARMED, cooldown_left: cfg.cooldown_trades, halted_day: false };
  }
  return {
    ...st, mode: Mode.ARMED, cooldown_left: cfg.cooldown_trades, halted_day: false,
    has_rearm_peak: true, rearm_peak: 0,
  };
}

export function overlayDisarm(st) {
  if (st.mode === Mode.DISARMED) return { ...st };
  if (st.mode === Mode.ARMED) return { ...st, mode: Mode.DISARMED };
  return { ...st, mode: Mode.DISARMED, has_rearm_peak: true, rearm_peak: 0 };
}

export function overlayEvaluate(st, cfg, eq, day) {
  const sameDay = day === st.day_id;
  const dayId1 = sameDay ? st.day_id : day;
  const dayStart1 = sameDay ? st.day_start_eq : eq;
  const halted0 = sameDay ? st.halted_day : false;
  const hwm1 = Math.max(st.hwm, eq);
  const rpCand = Math.max(st.rearm_peak, eq);
  const keepRp = Boolean(st.has_rearm_peak && rpCand < hwm1);
  const rp1 = keepRp ? rpCand : 0;
  const stopRef = keepRp ? rp1 : hwm1;

  const base = {
    ...st, hwm: hwm1, has_rearm_peak: keepRp, rearm_peak: rp1,
    day_id: dayId1, day_start_eq: dayStart1, halted_day: halted0,
  };
  if (st.mode === Mode.STOPPED) return base;

  const eqScaled = BigInt(eq) * BPS_SCALE;
  const tripStop = stopRef > 0 && eqScaled <= BigInt(stopRef) * BigInt(cfg.full_stop_keep_bps);
  if (tripStop) return { ...base, mode: Mode.STOPPED, half_tier: false };

  const tripDay = dayStart1 > 0 && eqScaled <= BigInt(dayStart1) * BigInt(cfg.daily_halt_keep_bps);
  const halted1 = tripDay ? true : halted0;
  let half1;
  if (st.half_tier) {
    half1 = !(BigInt(hwm1) * BigInt(cfg.half_clear_keep_bps) < eqScaled);
  } else {
    half1 = hwm1 > 0 && eqScaled <= BigInt(hwm1) * BigInt(cfg.half_on_keep_bps);
  }
  return { ...base, halted_day: halted1, half_tier: half1 };
}

export function canEnter(st, armedBar = true) {
  return st.mode === Mode.ARMED && !st.halted_day && Boolean(armedBar);
}

export function shouldFlatten(st) {
  return st.mode === Mode.STOPPED;
}

export function sizeMultBps(st, cfg) {
  const m1 = st.half_tier ? BigInt(cfg.tier_mult_bps) : BPS_SCALE;
  const m2 = st.cooldown_left > 0 ? (m1 * BigInt(cfg.transition_mult_bps)) / BPS_SCALE : m1;
  const floored = m2 >= BigInt(cfg.min_mult_bps) ? m2 : BigInt(cfg.min_mult_bps);
  return Number(floored <= BPS_SCALE ? floored : BPS_SCALE);
}

export function applyBarMtm(eq, wNext, turn, execCostBps, retOffset, fundOffset) {
  const e = BigInt(eq);
  const w = BigInt(wNext);
  const rOff = BigInt(retOffset);
  const fOff = BigInt(fundOffset);

  let eqRet;
  if (BPS_SCALE <= rOff) {
    eqRet = e + (e * w * (rOff - BPS_SCALE)) / BPS_SQ;
  } else {
    const loss = (e * w * (BPS_SCALE - rOff)) / BPS_SQ;
    eqRet = e >= loss ? e - loss : 0n;
  }

  let eqFund;
  if (BPS_SCALE <= fOff) {
    eqFund = eqRet + (e * w * (fOff - BPS_SCALE)) / BPS_SQ;
  } else {
    const fl = (e * w * (BPS_SCALE - fOff)) / BPS_SQ;
    eqFund = eqRet >= fl ? eqRet - fl : 0n;
  }

  const fee = BigInt(tradeCostUnits(eq, turn, execCostBps));
  return Number(eqFund >= fee ? eqFund - fee : 0n);
}

export function stepSim(ocfg, ecfg, st, bar) {
  const ov1 = st.overlay_enabled ? overlayEvaluate(st.overlay, ocfg, st.equity, bar.day_id) : st.overlay;
  const flatten = st.overlay_enabled && shouldFlatten(ov1);
  const allowInc = st.overlay_enabled ? canEnter(ov1, bar.armed_bar) : Boolean(bar.armed_bar);
  const mult = st.overlay_enabled ? sizeMultBps(ov1, ocfg) : Number(BPS_SCALE);
  const scaledAim = Number((BigInt(bar.w_aim_bps) * BigInt(mult)) / BPS_SCALE);
  const rawNext = gpNextWeightBps(st.weight_bps, scaledAim, bar.band_bps, ecfg.trade_rate_bps, ecfg.max_weight_bps);
  let gatedNext;
  if (flatten) gatedNext = 0;
  else if (allowInc || rawNext <= st.weight_bps) gatedNext = rawNext;
  else gatedNext = st.weight_bps;
  const wNext = ecfg.min_weight_bps <= gatedNext ? gatedNext : 0;
  const turn = turnoverBps(st.weight_bps, wNext);
  const effUrgency = flatten ? Number(BPS_SCALE) : bar.urgency_bps;
  const execCost = selectExecCostBps(effUrgency, ecfg.max_passive_urgency_bps, bar.maker_bps, bar.taker_bps);
  const fee = tradeCostUnits(st.equity, turn, execCost);
  const eqNext = applyBarMtm(st.equity, wNext, turn, execCost, bar.ret_offset_bps, bar.funding_offset_bps);
  return [
    { equity: eqNext, weight_bps: wNext, overlay: ov1, overlay_enabled: st.overlay_enabled },
    { equity_after: eqNext, weight_after_bps: wNext, turnover: turn, exec_cost_bps: execCost, fee_units: fee },
  ];
}

// ============================================================================
// New v2 Delta-Neutral OU Basis, GLFT L2 Quoting & Margin Safety Mirrors
// ============================================================================

export function dualLegWealth(reserve, qSpot, qPerp, s0, b0, s1, b1) {
  const a = BigInt(reserve) + BigInt(s1) * BigInt(qSpot) + (BigInt(s0) + BigInt(b0)) * BigInt(qPerp);
  const d1 = BigInt(s0) * BigInt(qSpot);
  const after1 = a >= d1 ? a - d1 : 0n;
  const d2 = (BigInt(s1) + BigInt(b1)) * BigInt(qPerp);
  return Number(after1 >= d2 ? after1 - d2 : 0n);
}

export function dualRoundtripCostBps(spotCost, perpCost, safetyBps) {
  return Number(2n * (BigInt(spotCost) + BigInt(perpCost)) + BigInt(safetyBps));
}

export function ouEntryThresholdBps(spotCost, perpCost, safetyBps, zSigmaBps) {
  return dualRoundtripCostBps(spotCost, perpCost, safetyBps) + Number(zSigmaBps);
}

export function ouExitThresholdBps(entryThresh, hysteresisBps) {
  return Math.max(0, Number(entryThresh) - Number(hysteresisBps));
}

export function ouShouldEnter(expectedEdgeBps, entryThresh, fundOffset, minFundOffset) {
  return entryThresh <= expectedEdgeBps && minFundOffset <= fundOffset;
}

export function ouShouldExit(expectedEdgeBps, exitThresh, fundOffset, unwindFundFloor) {
  return expectedEdgeBps <= exitThresh || fundOffset <= unwindFundFloor;
}

export function ouNextTargetBps(curW, maxW, expectedEdgeBps, entryT, exitT, fundOffset, minFundOffset, unwindFundFloor) {
  const cw = Math.min(curW, maxW);
  if (ouShouldExit(expectedEdgeBps, exitT, fundOffset, unwindFundFloor)) return 0;
  if (ouShouldEnter(expectedEdgeBps, entryT, fundOffset, minFundOffset)) return maxW;
  return cw;
}

export function glftReservationPx(midPx, invOffset, gammaTicks) {
  const inv = BigInt(invOffset);
  const g = BigInt(gammaTicks);
  const m = BigInt(midPx);
  if (INV_ZERO <= inv) {
    const skew = ((inv - INV_ZERO) * g) / BPS_SCALE;
    return Number(m >= skew ? m - skew : 0n);
  }
  const skew = ((INV_ZERO - inv) * g) / BPS_SCALE;
  return Number(m + skew);
}

export function glftHalfSpreadTicks(baseHalfTicks, volTicks, vpinBps, vpinCoeffTicks) {
  return Number(BigInt(baseHalfTicks) + BigInt(volTicks) + (BigInt(vpinBps) * BigInt(vpinCoeffTicks)) / BPS_SCALE);
}

export function glftBidPx(resPx, halfSpread) {
  return Math.max(0, Number(resPx) - Number(halfSpread));
}

export function glftAskPx(resPx, halfSpread) {
  return Number(resPx) + Number(halfSpread);
}

export function perpEquityAfterSpike(perpMargin, shortNotional, priceMultBps) {
  const pm = BigInt(priceMultBps);
  const delta = pm >= BPS_SCALE ? pm - BPS_SCALE : 0n;
  const loss = (BigInt(shortNotional) * delta) / BPS_SCALE;
  const m = BigInt(perpMargin);
  return Number(m >= loss ? m - loss : 0n);
}

export function perpMaintMarginReq(shortNotional, priceMultBps, mmrBps) {
  return Number((BigInt(shortNotional) * BigInt(priceMultBps) * BigInt(mmrBps)) / BPS_SQ);
}

export function stepArbBar(cfg, st, bar) {
  const spotC = selectExecCostBps(bar.urgency_bps, cfg.max_passive_urgency_bps, bar.spot_maker_bps, bar.spot_taker_bps);
  const perpC = selectExecCostBps(bar.urgency_bps, cfg.max_passive_urgency_bps, bar.perp_maker_bps, bar.perp_taker_bps);
  const dualC = spotC + perpC;
  const entryT = ouEntryThresholdBps(spotC, perpC, cfg.safety_bps, bar.z_sigma_bps);
  const exitT = ouExitThresholdBps(entryT, cfg.hysteresis_bps);
  const rawAim = ouNextTargetBps(
    st.weight_bps, cfg.max_weight_bps, bar.expected_edge_bps, entryT, exitT,
    bar.signal_fund_offset_bps, cfg.min_fund_offset, cfg.unwind_fund_floor,
  );
  const isSafe = bar.price_spike_mult_bps <= cfg.max_spike_mult_bps;
  const effAim = isSafe ? rawAim : 0;
  const wNext = gpNextWeightBps(st.weight_bps, effAim, cfg.band_bps, cfg.trade_rate_bps, cfg.max_weight_bps);
  const turn = turnoverBps(st.weight_bps, wNext);
  const fee = tradeCostUnits(st.equity, turn, dualC);
  const eqNext = applyBarMtm(st.equity, wNext, turn, dualC, bar.basis_pnl_offset_bps, bar.funding_event_offset_bps);
  return [
    { equity: eqNext, weight_bps: wNext, perp_margin_bps: st.perp_margin_bps },
    {
      equity_after: eqNext,
      weight_after_bps: wNext,
      turnover: turn,
      dual_exec_cost_bps: dualC,
      fee_units: fee,
      margin_safe: isSafe ? 1 : 0,
    },
  ];
}

export function computeParityVectors() {
  const v_impact_1 = sqrtImpactBps(45, 120, 100);
  const v_taker_1 = takerFrictionBps(10, 3, v_impact_1);
  const v_maker_1 = makerExpectedFrictionBps(2, adverseSelectionBps(8, 5000), 3);
  const v_sel_passive = selectExecCostBps(4000, 6500, v_maker_1, v_taker_1);
  const v_sel_urgent = selectExecCostBps(8000, 6500, v_maker_1, v_taker_1);
  const v_gp_in_band = gpNextWeightBps(4000, 4400, 500, 5500, 10000);
  const v_gp_up = gpNextWeightBps(2000, 7500, 500, 5500, 10000);
  const v_gp_down = gpNextWeightBps(8000, 2000, 600, 5500, 10000);
  const v_lot_round = roundQtyFloor(1234567, 1000);

  const ocfg = {
    daily_halt_keep_bps: 9800, half_on_keep_bps: 9500, half_clear_keep_bps: 9700, full_stop_keep_bps: 9000,
    cooldown_trades: 3, tier_mult_bps: 5000, transition_mult_bps: 5000, min_mult_bps: 2500,
  };
  const initOv = {
    mode: Mode.ARMED, hwm: 1000000, has_rearm_peak: false, rearm_peak: 0,
    day_id: 1, day_start_eq: 1000000, halted_day: false, half_tier: false, cooldown_left: 0,
  };
  const s1 = overlayEvaluate(initOv, ocfg, 890000, 1);
  const s2 = overlayArm(s1, ocfg);
  const s3 = overlayEvaluate(s2, ocfg, 890000, 2);
  const v_ov_mult_after_rearm = sizeMultBps(s3, ocfg);

  const ecfg = { max_weight_bps: 10000, min_weight_bps: 400, trade_rate_bps: 5500, max_passive_urgency_bps: 6500 };
  const bars = [
    { day_id: 1, w_aim_bps: 6000, band_bps: 400, urgency_bps: 4000, maker_bps: 9, taker_bps: 18, ret_offset_bps: 10120, funding_offset_bps: 9998, armed_bar: true },
    { day_id: 1, w_aim_bps: 3400, band_bps: 500, urgency_bps: 4500, maker_bps: 9, taker_bps: 18, ret_offset_bps: 9940, funding_offset_bps: 10000, armed_bar: true },
    { day_id: 2, w_aim_bps: 8500, band_bps: 400, urgency_bps: 7500, maker_bps: 10, taker_bps: 20, ret_offset_bps: 10250, funding_offset_bps: 10005, armed_bar: true },
    { day_id: 2, w_aim_bps: 1000, band_bps: 300, urgency_bps: 3000, maker_bps: 8, taker_bps: 16, ret_offset_bps: 9880, funding_offset_bps: 10000, armed_bar: true },
  ];
  let st = { equity: 1000000, weight_bps: 0, overlay: initOv, overlay_enabled: true };
  const v_trace_out = [];
  for (const b of bars) {
    const [stNext, out] = stepSim(ocfg, ecfg, st, b);
    st = stNext;
    v_trace_out.push(out);
  }

  const v_ou_entry_thresh = ouEntryThresholdBps(4, 3, 4, 12);
  const v_ou_target_enter = ouNextTargetBps(0, 4500, 35, v_ou_entry_thresh, ouExitThresholdBps(v_ou_entry_thresh, 6), 10002, 9995, 9975);
  const v_ou_target_hold = ouNextTargetBps(3000, 4500, 26, v_ou_entry_thresh, ouExitThresholdBps(v_ou_entry_thresh, 6), 10001, 9995, 9975);
  const v_glft_res_skewed = glftReservationPx(50000, 12500, 120);
  const v_glft_bid_1 = glftBidPx(v_glft_res_skewed, glftHalfSpreadTicks(10, 8, 4500, 60));
  const v_glft_ask_1 = glftAskPx(v_glft_res_skewed, glftHalfSpreadTicks(10, 8, 4500, 60));
  const v_dn_shock_up = dualLegWealth(50000000, 100, 100, 40000, 300, 60000, 50);
  const v_dn_shock_down = dualLegWealth(50000000, 100, 100, 40000, 300, 24000, 50);
  const v_margin_eq_80pct_spike = perpEquityAfterSpike(500000, 500000, 18000);
  const v_margin_req_80pct_spike = perpMaintMarginReq(500000, 18000, 500);

  const acfg = {
    max_weight_bps: 4500, trade_rate_bps: 7500, band_bps: 200, max_passive_urgency_bps: 6500,
    hysteresis_bps: 6, safety_bps: 4, min_fund_offset: 9995, unwind_fund_floor: 9975,
    mmr_bps: 500, max_spike_mult_bps: 18000,
  };
  const arbBars = [
    { expected_edge_bps: 34, z_sigma_bps: 8, spot_maker_bps: 4, spot_taker_bps: 12, perp_maker_bps: 3, perp_taker_bps: 8, urgency_bps: 4000, basis_pnl_offset_bps: 10006, funding_event_offset_bps: 10000, signal_fund_offset_bps: 10002, price_spike_mult_bps: 10120 },
    { expected_edge_bps: 24, z_sigma_bps: 8, spot_maker_bps: 4, spot_taker_bps: 12, perp_maker_bps: 3, perp_taker_bps: 8, urgency_bps: 3500, basis_pnl_offset_bps: 10009, funding_event_offset_bps: 10004, signal_fund_offset_bps: 10003, price_spike_mult_bps: 10090 },
    { expected_edge_bps: 18, z_sigma_bps: 8, spot_maker_bps: 4, spot_taker_bps: 12, perp_maker_bps: 3, perp_taker_bps: 8, urgency_bps: 8000, basis_pnl_offset_bps: 9994, funding_event_offset_bps: 10000, signal_fund_offset_bps: 9970, price_spike_mult_bps: 10200 },
    { expected_edge_bps: 40, z_sigma_bps: 8, spot_maker_bps: 4, spot_taker_bps: 12, perp_maker_bps: 3, perp_taker_bps: 8, urgency_bps: 4000, basis_pnl_offset_bps: 10002, funding_event_offset_bps: 10000, signal_fund_offset_bps: 10005, price_spike_mult_bps: 18500 },
  ];
  let ast = { equity: 1000000, weight_bps: 0, perp_margin_bps: 5000 };
  const v_arb_trace_out = [];
  for (const b of arbBars) {
    const [stN, out] = stepArbBar(acfg, ast, b);
    ast = stN;
    v_arb_trace_out.push(out);
  }

  return {
    v_impact_1, v_taker_1, v_maker_1, v_sel_passive, v_sel_urgent,
    v_gp_in_band, v_gp_up, v_gp_down, v_lot_round, v_ov_mult_after_rearm, v_trace_out,
    v_ou_entry_thresh, v_ou_target_enter, v_ou_target_hold,
    v_glft_res_skewed, v_glft_bid_1, v_glft_ask_1,
    v_dn_shock_up, v_dn_shock_down, v_margin_eq_80pct_spike, v_margin_req_80pct_spike,
    v_arb_trace_out,
    v_glft_net_maker: glftNetMakerFrictionBps(2, 3, 2, 2),
    v_bellman_exit: bellmanShouldExit(1, 2, 9998, 9965, 1) ? 1 : 0,
    v_bellman_target: bellmanNextTargetBps(0, 3000, 3000, 28, 21, 2, 10004, 10001, 9965, 0),
    v_uni_adj_eq: uniAdjEquityAfterSpike(1000000, 900000, 20000, 8000),
    v_rot_replace: rotationShouldReplace(12, 31, 6, 6, 4) ? 1 : 0,
    v_knapsack_sum: allocKnapsackSum(9000, 3000, [4000, 3500, 2500, 3000]),
    v_hawkes_decay: hawkesDecayBps(200, 400),
    v_hawkes_imb: hawkesImbalanceCentered(4500, 1500, 1000),
    v_gtx_bid_ok: gtxBidAdmitted(3027, 3028) ? 1 : 0,
    v_fifo_touch_blocked: fifoQueueStep(125000, 500000, 400000, 0)[0],
    v_fifo_touch_partial: fifoQueueStep(125000, 500000, 580000, 0)[0],
    v_hf_req_disloc: hfReqDislocBps(20, 15, 35),
  };
}

export function benchArbTicks(ticks = 1000000) {
  const nTicks = Math.floor(ticks / 8) * 8;
  const nSteps = nTicks / 8;
  const acfg = {
    max_weight_bps: 4500, trade_rate_bps: 7500, band_bps: 200, max_passive_urgency_bps: 6500,
    hysteresis_bps: 6, safety_bps: 4, min_fund_offset: 9995, unwind_fund_floor: 9975,
    mmr_bps: 500, max_spike_mult_bps: 18000,
  };
  const edges = new Uint32Array(nTicks);
  const zsigs = new Uint32Array(nTicks);
  const smks = new Uint32Array(nTicks);
  const stks = new Uint32Array(nTicks);
  const pmks = new Uint32Array(nTicks);
  const ptks = new Uint32Array(nTicks);
  const urgs = new Uint32Array(nTicks);
  const bos = new Uint32Array(nTicks);
  const fos = new Uint32Array(nTicks);
  const sfos = new Uint32Array(nTicks);
  const sps = new Uint32Array(nTicks);

  let rng = 0x9e3779b97f4a7c15n;
  for (let i = 0; i < nTicks; i++) {
    rng ^= (rng >> 12n) & MASK64;
    rng ^= (rng << 25n) & MASK64;
    rng ^= (rng >> 27n) & MASK64;
    const r1 = (rng * 0x2545f4914f6cdd1dn) & MASK64;

    rng ^= (rng >> 12n) & MASK64;
    rng ^= (rng << 25n) & MASK64;
    rng ^= (rng >> 27n) & MASK64;
    const r2 = (rng * 0x2545f4914f6cdd1dn) & MASK64;

    edges[i] = Number(8n + (r1 % 48n));
    zsigs[i] = Number(4n + ((r1 >> 8n) % 12n));
    smks[i] = Number(2n + ((r1 >> 16n) % 4n));
    stks[i] = Number(9n + ((r1 >> 20n) % 6n));
    pmks[i] = Number(2n + ((r1 >> 24n) % 3n));
    ptks[i] = Number(5n + ((r1 >> 28n) % 5n));
    urgs[i] = Number(1500n + ((r1 >> 32n) % 7500n));
    bos[i] = Number(9985n + (r2 % 33n));
    fos[i] = ((i >> 2) % 8 === 0) ? Number(9997n + ((r2 >> 10n) % 9n)) : 10000;
    sfos[i] = Number(9970n + ((r2 >> 18n) % 40n));
    sps[i] = ((r2 >> 30n) % 512n === 0n) ? 18400 : Number(10000n + ((r2 >> 36n) % 300n));
  }

  const eq = [1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000];
  const wt = [0, 0, 0, 0, 0, 0, 0, 0];
  let h = 0xcbf29ce484222325n;
  const chunkSteps = Math.max(1, Math.min(125, nSteps));
  const chunkNs = [];
  const nowNs = () => (typeof process !== "undefined" && process.hrtime && process.hrtime.bigint)
    ? process.hrtime.bigint()
    : BigInt(Math.round(performance.now() * 1e6));

  const tAll0 = nowNs();
  let offset = 0;
  while (offset < nSteps) {
    const end = Math.min(nSteps, offset + chunkSteps);
    const t0 = nowNs();
    for (let idx = offset; idx < end; idx++) {
      const base = idx * 8;
      for (let lane = 0; lane < 8; lane++) {
        const k = base + lane;
        const [stN, out] = stepArbBar(
          acfg,
          { equity: eq[lane], weight_bps: wt[lane], perp_margin_bps: 5000 },
          {
            expected_edge_bps: edges[k], z_sigma_bps: zsigs[k],
            spot_maker_bps: smks[k], spot_taker_bps: stks[k],
            perp_maker_bps: pmks[k], perp_taker_bps: ptks[k],
            urgency_bps: urgs[k], basis_pnl_offset_bps: bos[k],
            funding_event_offset_bps: fos[k], signal_fund_offset_bps: sfos[k],
            price_spike_mult_bps: sps[k],
          },
        );
        eq[lane] = stN.equity;
        wt[lane] = stN.weight_bps;
        const mix = (
          BigInt(out.equity_after)
          + ((BigInt(out.weight_after_bps) << 1n) & MASK64)
          + ((BigInt(out.turnover) << 17n) & MASK64)
          + ((BigInt(out.fee_units) << 33n) & MASK64)
          + ((BigInt(out.dual_exec_cost_bps) << 49n) & MASK64)
          + BigInt(out.margin_safe)
        ) & MASK64;
        h = ((h ^ mix) * 0x100000001b3n) & MASK64;
      }
    }
    const dt = Number(nowNs() - t0);
    chunkNs.push(dt / ((end - offset) * 8));
    offset = end;
  }
  const totalNs = Number(nowNs() - tAll0);
  chunkNs.sort((a, b) => a - b);
  const m = chunkNs.length;
  return {
    id: "nodejs_v8_bigint",
    label: "Node.js v26 V8 BigInt Mirror",
    ticks: nTicks,
    total_ns: totalNs,
    m_ticks_per_sec: Number((nTicks / (totalNs / 1000.0)).toFixed(4)),
    mean_ns_per_tick: Number((totalNs / nTicks).toFixed(2)),
    p50_ns: Number(chunkNs[Math.floor(m / 2)].toFixed(2)),
    p99_ns: Number(chunkNs[Math.floor((m * 99) / 100)].toFixed(2)),
    p999_ns: Number(chunkNs[Math.floor((m * 999) / 1000)].toFixed(2)),
    checksum: h.toString(16).padStart(16, "0"),
  };
}

export function simulateDualArbLab({
  notionalUsd = 25000,
  basisBps = 18,
  funding8hBps = 2.0,
  spotMakerBps = 2,
  spotTakerBps = 10,
  perpMakerBps = 2,
  perpTakerBps = 5,
  vpinBps = 3000,
  safetyBps = 4,
  zSigmaBps = 6,
  spikePct = 80,
}) {
  const advSel = adverseSelectionBps(8, vpinBps);
  const effSpotMk = makerExpectedFrictionBps(spotMakerBps, Math.floor(advSel / 2), 2);
  const effPerpMk = makerExpectedFrictionBps(perpMakerBps, Math.floor(advSel / 3), 1);
  const effSpotTk = takerFrictionBps(spotTakerBps, 2, 2);
  const effPerpTk = takerFrictionBps(perpTakerBps, 1, 1);

  const makerEntryThresh = ouEntryThresholdBps(effSpotMk, effPerpMk, safetyBps, zSigmaBps);
  const takerEntryThresh = ouEntryThresholdBps(effSpotTk, effPerpTk, safetyBps, zSigmaBps);
  const expectedEdge = Math.max(0, Math.round(basisBps + funding8hBps * 4.0));
  const makerAdmitted = ouShouldEnter(expectedEdge, makerEntryThresh, 10000 + Math.round(funding8hBps), 9995);
  const takerAdmitted = ouShouldEnter(expectedEdge, takerEntryThresh, 10000 + Math.round(funding8hBps), 9995);

  const halfCap = Math.round(notionalUsd * 0.5);
  const pmBps = 10000 + Math.round(spikePct * 100);
  const eqAfter = perpEquityAfterSpike(halfCap, halfCap, pmBps);
  const reqAfter = perpMaintMarginReq(halfCap, pmBps, 500);

  return {
    expectedEdgeBps: expectedEdge,
    makerDualOneWayBps: effSpotMk + effPerpMk,
    takerDualOneWayBps: effSpotTk + effPerpTk,
    makerEntryThreshBps: makerEntryThresh,
    takerEntryThreshBps: takerEntryThresh,
    makerAdmitted,
    takerAdmitted,
    glftSavingsRoundtripBps: 2 * ((effSpotTk + effPerpTk) - (effSpotMk + effPerpMk)),
    perpEqAfterSpikeUsd: eqAfter,
    perpMaintReqUsd: reqAfter,
    solventAfterSpike: eqAfter > reqAfter,
  };
}
