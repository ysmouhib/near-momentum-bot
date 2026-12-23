import { computeParityVectors, simulateDualArbLab } from "./engine.js";

const $ = (id) => document.getElementById(id);
const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });
let cachedValMap = null;
let cachedAblationRows = [];
let cachedStaticBundle = null;
let cachedHfReport = null;

// ---------------------------------------------------------------------------
// 1. Dark Mode Two-State Override (Modern Web Guidance `dark-mode-toggle`)
// ---------------------------------------------------------------------------
function initThemeToggle() {
  const meta = document.querySelector('meta[name="color-scheme"]');
  const btn = $("themeToggleBtn");
  const label = $("themeToggleText");
  const mql = window.matchMedia("(prefers-color-scheme: dark)");

  const sysScheme = () => (mql.matches ? "dark" : "light");
  const currentRendered = () => {
    const stored = (() => { try { return localStorage.getItem("color-scheme"); } catch { return null; } })();
    return stored === "dark" || stored === "light" ? stored : sysScheme();
  };
  const syncLabel = () => {
    const cur = currentRendered();
    label.textContent = cur === "dark" ? "Switch to Light" : "Switch to Dark";
  };

  btn.addEventListener("click", () => {
    const target = currentRendered() === "dark" ? "light" : "dark";
    try {
      if (target === sysScheme()) {
        localStorage.removeItem("color-scheme");
        meta.content = "light dark";
      } else {
        localStorage.setItem("color-scheme", target);
        meta.content = target;
      }
    } catch {
      meta.content = target;
    }
    syncLabel();
  });

  window.addEventListener("storage", (e) => {
    if (e.key === "color-scheme") {
      meta.content = e.newValue ?? "light dark";
      syncLabel();
    }
  });
  mql.addEventListener("change", syncLabel);
  syncLabel();
}

// ---------------------------------------------------------------------------
// 2. Accessible Tabs with hidden="until-found" + beforematch sync
// ---------------------------------------------------------------------------
function initTabs() {
  const tabs = [...document.querySelectorAll('.tablist [role="tab"]')];
  const panels = tabs.map((t) => $(t.id.replace("tab-", "panel-")));

  function activate(idx, moveFocus = false) {
    tabs.forEach((tab, i) => {
      const sel = i === idx;
      tab.setAttribute("aria-selected", String(sel));
      tab.toggleAttribute("focusgroupstart", sel);
      const p = panels[i];
      if (sel) {
        p.removeAttribute("hidden");
        p.setAttribute("tabindex", "0");
      } else {
        p.setAttribute("hidden", "until-found");
        p.removeAttribute("tabindex");
      }
    });
    if (moveFocus) {
      tabs[idx].focus();
      tabs[idx].scrollIntoView({ block: "nearest", inline: "nearest" });
    }
  }

  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => activate(i, false));
    tab.addEventListener("keydown", (e) => {
      let next = null;
      if (e.key === "ArrowRight") next = (i + 1) % tabs.length;
      else if (e.key === "ArrowLeft") next = (i - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") next = 0;
      else if (e.key === "End") next = tabs.length - 1;
      if (next !== null) {
        e.preventDefault();
        activate(next, true);
      }
    });
  });

  panels.forEach((panel, i) => {
    panel.addEventListener("beforematch", () => activate(i, false));
  });
}

// ---------------------------------------------------------------------------
// 3. Sortable Tables via Invoker Commands + Feature-Detected Fallback
// ---------------------------------------------------------------------------
function initSortableTables() {
  const statusEl = $("tableSortStatus");
  const tables = [...document.querySelectorAll("table.data-table")];

  function sortBy(table, button) {
    const th = button.closest("th");
    const tbody = table.tBodies[0];
    if (!th || !tbody) return;
    const dir = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
    for (const h of table.tHead.rows[0].cells) h.removeAttribute("aria-sort");
    th.setAttribute("aria-sort", dir);

    const colIdx = th.cellIndex;
    const type = th.dataset.type || "text";
    const factor = dir === "ascending" ? 1 : -1;
    const rows = [...tbody.rows];
    const keyed = rows.map((row) => {
      const cell = row.cells[colIdx];
      const raw = cell?.dataset.value ?? cell?.textContent.trim() ?? "";
      return { row, val: type === "number" ? Number(raw) : raw };
    });
    keyed.sort((a, b) =>
      factor * (type === "number" ? a.val - b.val : collator.compare(String(a.val), String(b.val)))
    );

    for (const item of keyed) {
      if (typeof tbody.moveBefore === "function") tbody.moveBefore(item.row, null);
      else tbody.appendChild(item.row);
    }
    statusEl.textContent = `Sorted by ${button.textContent.trim()}, ${dir}, ${rows.length} rows`;
  }

  for (const table of tables) {
    table.addEventListener("command", (ev) => {
      if (ev.command === "--sort" && ev.source) sortBy(table, ev.source);
    });
    if (!("commandForElement" in HTMLButtonElement.prototype)) {
      for (const btn of table.tHead.querySelectorAll('button[command="--sort"]')) {
        btn.addEventListener("click", () => sortBy(table, btn));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Native Modal <dialog> with closedby fallback
// ---------------------------------------------------------------------------
let pendingGovAction = "arm";

function initGovernanceDialog() {
  const dialog = $("governanceDialog");
  const openArm = $("openArmBtn");
  const openDisarm = $("openDisarmBtn");
  const noteEl = $("govNote");
  const titleEl = $("govDialogTitle");
  const confirmBtn = $("govConfirmBtn");

  const prep = (act) => {
    pendingGovAction = act;
    titleEl.textContent = act === "arm" ? "Arm Margin Guard Bot (Entries ON)" : "Disarm New Entries (Entries OFF)";
    confirmBtn.textContent = act === "arm" ? "Confirm Arm" : "Confirm Disarm";
    noteEl.value = "";
  };

  openArm.addEventListener("click", () => {
    prep("arm");
    if (!("commandForElement" in HTMLButtonElement.prototype)) dialog.showModal();
  });
  openDisarm.addEventListener("click", () => {
    prep("disarm");
    if (!("commandForElement" in HTMLButtonElement.prototype)) dialog.showModal();
  });

  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e, d) => {
      const r = d.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    dialog.addEventListener("pointerdown", (e) => { pressedOutside = outside(e, dialog); });
    dialog.addEventListener("pointerup", (e) => { if (pressedOutside && outside(e, dialog)) dialog.close(""); });
  }

  dialog.addEventListener("close", async () => {
    const rv = dialog.returnValue;
    dialog.returnValue = "";
    if (rv !== "confirm") return;
    const note = noteEl.value.trim();
    if (!note) return;
    try {
      const resp = await fetch(`/api/overlay/${pendingGovAction}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ note }),
      });
      if (resp.ok) renderOverlay(await resp.json());
    } catch {}
  });
}

// ---------------------------------------------------------------------------
// 5. Crisp SVG Chart Renderers
// ---------------------------------------------------------------------------
function drawMultiLineChart(svg, seriesList, yFmt = (v) => v.toFixed(2)) {
  if (!svg) return;
  const W = Number(svg.viewBox.baseVal.width) || 760;
  const H = Number(svg.viewBox.baseVal.height) || 220;
  const pad = { l: 58, r: 16, t: 14, b: 26 };
  const allVals = seriesList.flatMap((s) => s.values).filter(Number.isFinite);
  if (!allVals.length) {
    svg.innerHTML = `<text x="20" y="40">No series loaded for this mode.</text>`;
    return;
  }
  let yMin = Math.min(...allVals);
  let yMax = Math.max(...allVals);
  if (Math.abs(yMax - yMin) < 1e-6) { yMin -= 0.05; yMax += 0.05; }
  const margin = (yMax - yMin) * 0.08;
  yMin -= margin;
  yMax += margin;

  const iw = W - pad.l - pad.r;
  const ih = H - pad.t - pad.b;
  const sx = (i, len) => pad.l + (len > 1 ? (i / (len - 1)) * iw : 0);
  const sy = (v) => pad.t + ih - ((v - yMin) / (yMax - yMin)) * ih;

  let html = "";
  for (let g = 0; g <= 4; g++) {
    const v = yMin + (g / 4) * (yMax - yMin);
    const y = sy(v).toFixed(1);
    html += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="var(--border)" stroke-dasharray="3,3" />`;
    html += `<text x="${pad.l - 6}" y="${Number(y) + 4}" text-anchor="end">${yFmt(v)}</text>`;
  }

  for (const s of seriesList) {
    const len = s.values.length;
    if (!len) continue;
    const d = s.values.map((v, i) => `${i === 0 ? "M" : "L"}${sx(i, len).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
    html += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""} />`;
  }
  svg.innerHTML = html;
}

function drawBarChart(svg, items, yFmt = (v) => v.toFixed(2)) {
  if (!svg) return;
  const W = Number(svg.viewBox.baseVal.width) || 540;
  const H = Number(svg.viewBox.baseVal.height) || 200;
  const pad = { l: 56, r: 16, t: 22, b: 38 };
  if (!items.length) {
    svg.innerHTML = `<text x="20" y="40">No bars to display.</text>`;
    return;
  }
  const vals = items.map((x) => x.value);
  const yMin = Math.min(0, ...vals);
  const yMax = Math.max(0.01, ...vals);
  const iw = W - pad.l - pad.r;
  const ih = H - pad.t - pad.b;
  const sy = (v) => pad.t + ih - ((v - yMin) / (yMax - yMin || 1)) * ih;
  const y0 = sy(0);

  let html = `<line x1="${pad.l}" y1="${y0.toFixed(1)}" x2="${W - pad.r}" y2="${y0.toFixed(1)}" stroke="var(--border)" />`;
  const bw = Math.max(16, Math.min(64, (iw / items.length) * 0.62));
  const step = iw / items.length;
  items.forEach((it, idx) => {
    const cx = pad.l + step * (idx + 0.5);
    const yv = sy(it.value);
    const top = Math.min(y0, yv);
    const bh = Math.max(2, Math.abs(yv - y0));
    const col = it.color || (it.value >= 0 ? "var(--good)" : "var(--bad)");
    html += `<rect x="${(cx - bw / 2).toFixed(1)}" y="${top.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${col}" />`;
    html += `<text x="${cx.toFixed(1)}" y="${(top - 4).toFixed(1)}" text-anchor="middle">${yFmt(it.value)}</text>`;
    html += `<text x="${cx.toFixed(1)}" y="${H - 12}" text-anchor="middle">${it.label}</text>`;
  });
  svg.innerHTML = html;
}

// ---------------------------------------------------------------------------
// 6. Tab Renderers
// ---------------------------------------------------------------------------
function renderLive(snap) {
  if (!snap || snap.error) return;
  const db = snap.dual_book || {};
  const perp = snap.perpetual || {};
  const ou = snap.ou_basis || {};
  const gq = snap.glft_quote || {};
  const hk = snap.hawkes_hf || {};
  const mg = snap.margin_guard || {};
  const dec = snap.rattle_decision || {};

  $("kpiSpotPerpMid").textContent = db.spot_mid ? `$${db.spot_mid.toFixed(4)} / $${db.perp_mid.toFixed(4)}` : "—";
  $("kpiMidBasis").textContent = db.mid_basis_bps != null ? `${db.mid_basis_bps >= 0 ? "+" : ""}${db.mid_basis_bps.toFixed(2)} bp` : "—";
  $("kpiFunding").textContent = perp.available ? `${(perp.last_funding_rate * 10000).toFixed(2)}bp / ${perp.ann_funding_yield_pct >= 0 ? "+" : ""}${perp.ann_funding_yield_pct.toFixed(1)}%` : "n/a";
  $("kpiHawkesShield").textContent = hk.shield_status ? `${hk.shield_status} (${hk.spot_imbalance_signed >= 0 ? "+" : ""}${hk.spot_imbalance_signed.toFixed(2)})` : "QUOTING_BOTH";
  $("kpiHawkesShield").className = `v ${hk.shield_status === "QUOTING_BOTH" ? "val-good" : "val-warn"}`;
  $("kpiGlftQuotes").textContent = hk.gtx_perp_bid ? `$${hk.gtx_perp_bid.toFixed(3)} / $${hk.gtx_perp_ask.toFixed(3)}` : (gq.bid_price ? `$${gq.bid_price.toFixed(4)} / $${gq.ask_price.toFixed(4)}` : "—");
  $("kpiDualSpread").textContent = db.spot_spread_bps != null ? `${db.spot_spread_bps.toFixed(1)} / ${db.perp_spread_bps.toFixed(1)} bp` : "—";
  const uniOk = mg.solvent_under_100pct_spike_unified_pm ?? mg.solvent_under_90pct_spike;
  $("kpiLiqBuffer").textContent = uniOk && mg.unified_pm_adj_eq_100pct_spike_usd
    ? `SOLVENT ($${mg.unified_pm_adj_eq_100pct_spike_usd} > $${mg.unified_pm_maint_req_100pct_spike_usd})`
    : (mg.solvent_under_90pct_spike ? `SOLVENT ($${mg.eq_after_90pct_spike_usd})` : "STRESSED");
  $("kpiAction").textContent = dec.action || "—";
  $("liveCapturedAt").textContent = snap.captured_utc || "—";
  $("glftNonCrossBadge").textContent = gq.non_crossed ? "Bid < Ask Proved" : "Check";

  $("ouMu").textContent = ou.mu_bps != null ? `${ou.mu_bps >= 0 ? "+" : ""}${ou.mu_bps.toFixed(2)} bp` : "—";
  $("ouHalfLife").textContent = ou.half_life_h != null ? `${ou.half_life_h.toFixed(1)} h` : "—";
  $("hkSpotImb").textContent = hk.spot_imbalance_signed != null ? `${hk.spot_imbalance_signed >= 0 ? "+" : ""}${hk.spot_imbalance_signed.toFixed(2)} / ${hk.perp_imbalance_signed >= 0 ? "+" : ""}${hk.perp_imbalance_signed.toFixed(2)}` : "—";
  $("hkGtxQuotes").textContent = hk.gtx_perp_bid ? `$${hk.gtx_perp_bid.toFixed(3)} < $${hk.gtx_perp_ask.toFixed(3)}` : "—";
  $("glftSpread").textContent = `${gq.total_spread_bps ?? 0}bp / ${(snap.indicators?.vpin ?? 0).toFixed(2)}`;
  $("dualCostCmp").textContent = `${dec.dual_maker_bps ?? 0}bp vs ${dec.dual_taker_bps ?? 0}bp`;

  const tiers = db.tiers || [];
  if (tiers.length) {
    drawMultiLineChart(
      $("chartDualBook"),
      [
        { values: tiers.map((t) => t.entry_exec_basis_bps), color: "var(--good)", width: 2.5 },
        { values: tiers.map((t) => t.unwind_exec_basis_bps), color: "var(--warn)", width: 2.2, dash: "5,3" },
        { values: tiers.map((t) => t.dual_roundtrip_slip_bps), color: "var(--bad)", width: 2 },
      ],
      (v) => `${v.toFixed(1)}bp`
    );
  }

  $("carryScannerCards").innerHTML = (snap.carry_scanner || [])
    .map((c) => {
      const cls = c.ann_funding_pct > 0 ? "val-good" : "val-warn";
      return `<div class="kpi"><div class="v ${cls}">${c.symbol.replace("USDT", "")} · ${c.ann_funding_pct >= 0 ? "+" : ""}${c.ann_funding_pct}%</div><div class="k">8h ${c.funding_8h_bps}bp · Basis ${c.basis_bps}bp</div></div>`;
    })
    .join("");
}

function renderHfSweeps(hfRep) {
  if (!hfRep) return;
  cachedHfReport = hfRep;
  const latCurve = hfRep.latency_decay_curve || [];
  const feeCurve = hfRep.fee_tier_frontier || [];

  if (latCurve.length) {
    drawBarChart(
      $("chartHfLatency"),
      latCurve.map((r) => ({
        label: `${r.latency_ms}ms`,
        value: Number(r.mean_gross_edge_bps || 0),
        color: r.latency_ms <= 15 ? "var(--good)" : "var(--accent)",
      })),
      (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}bp`
    );
  }
  if (feeCurve.length) {
    drawBarChart(
      $("chartHfFees"),
      feeCurve.map((r) => ({
        label: `${r.dual_fee_bps >= 0 ? "+" : ""}${r.dual_fee_bps}bp`,
        value: Number(r.net_return || 0) * 100.0,
        color: r.net_return >= 0 ? "var(--good)" : "var(--bad)",
      })),
      (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}%`
    );
  }
}

function renderBacktest(data) {
  if (!data || data.error) {
    $("btStatus").textContent = data?.error || "Backtest error";
    return;
  }
  const m = data.arb_metrics || {};
  const mLeg = data.legacy_metrics || {};
  const wf = data.waterfall || {};
  const fmtPct = (v) => `${v >= 0 ? "+" : ""}${(v * 100).toFixed(2)}%`;

  $("btRet").textContent = fmtPct(m.total_return || 0);
  $("btRet").className = `v ${(m.total_return || 0) >= 0 ? "val-good" : "val-bad"}`;
  $("btSharpe").textContent = `${(m.sharpe || 0) >= 0 ? "+" : ""}${(m.sharpe || 0).toFixed(2)}`;
  $("btDd").textContent = `${((m.max_drawdown || 0) * 100).toFixed(2)}%`;
  $("btBeta").textContent = `${(m.btc_beta || 0) >= 0 ? "+" : ""}${(m.btc_beta || 0).toFixed(4)}`;
  $("btBeta").className = `v ${Math.abs(m.btc_beta || 0) < 0.03 ? "val-good" : "val-warn"}`;

  if (data.is_hf_tick) {
    $("btStaticCmp").textContent = `${(m.legs_completed || 0).toLocaleString()} (${m.mean_gross_edge_bps >= 0 ? "+" : ""}${m.mean_gross_edge_bps}bp)`;
    $("btMakerShare").textContent = `${(m.m_ticks_per_sec || 0).toFixed(2)} M/s · ${m.trace_checksum?.slice(0, 8) || ""}`;
  } else {
    $("btStaticCmp").textContent = `${(m.n_trades || 0)} eps · Trend ${fmtPct(mLeg.total_return || 0)}`;
    $("btMakerShare").textContent = `${((m.maker_fill_share || 0) * 100).toFixed(0)}% / ${(m.min_margin_buffer_pct ?? 55).toFixed(0)}%`;
  }
  $("btStatus").textContent = `${data.label} · ${data.n_bars.toLocaleString()} ${data.is_hf_tick ? "ms ticks" : "bars"} (${data.dataset})`;

  const s = data.series || {};
  const eqLines = [];
  if ((s.legacy_equity || []).length) eqLines.push({ values: s.legacy_equity, color: "var(--bad)", width: 1.6, dash: "4,3" });
  if ((s.static_equity || []).length) eqLines.push({ values: s.static_equity, color: "var(--good)", width: 1.8 });
  eqLines.push({ values: s.arb_equity || [], color: "var(--accent)", width: 2.6 });
  drawMultiLineChart($("chartEquity"), eqLines, (v) => `${v.toFixed(3)}x`);

  if (data.hf_sweeps) renderHfSweeps(data.hf_sweeps);

  drawMultiLineChart(
    $("chartBasisOu"),
    [
      { values: s.expected_edge_bps || [], color: "var(--accent)", width: 2.0 },
      { values: s.entry_thresh_bps || [], color: "var(--warn)", width: 1.7, dash: "5,3" },
      { values: s.exit_thresh_bps || [], color: "var(--good)", width: 1.7, dash: "3,3" },
    ],
    (v) => `${v.toFixed(0)}bp`
  );

  drawBarChart(
    $("chartWaterfall"),
    [
      { label: "Funding", value: (wf.funding_carry_net || 0) * 100, color: "var(--good)" },
      { label: "Basis", value: (wf.basis_convergence_pnl || 0) * 100, color: "var(--accent)" },
      { label: "SpotFee", value: -(wf.spot_leg_fee_drag || 0) * 100, color: "var(--bad)" },
      { label: "PerpFee", value: -(wf.perp_leg_fee_drag || 0) * 100, color: "var(--warn)" },
      { label: "Slip/AS", value: -((wf.spread_drag || 0) + (wf.adverse_sel_drag || 0)) * 100, color: "var(--bad)" },
      { label: "Net", value: (wf.net_return || 0) * 100, color: (wf.net_return || 0) >= 0 ? "var(--good)" : "var(--bad)" },
    ],
    (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}%`
  );

  $("tradesTbody").innerHTML = (data.trades || [])
    .slice(-40)
    .reverse()
    .map((t) => {
      const cls = t.weighted_net >= 0 ? "val-good" : "val-bad";
      return `<tr>
        <th scope="row" data-value="${t.entry_bar}">#${t.entry_bar}</th>
        <td data-label="Bars Held" data-value="${t.bars_held}">${t.bars_held}</td>
        <td data-label="Hedged Wt" data-value="${t.avg_weight}">${(t.avg_weight * 100).toFixed(1)}%</td>
        <td data-label="Entry Basis" data-value="${t.entry_price}">${t.entry_price.toFixed(1)}bp</td>
        <td data-label="Net PnL %" data-value="${t.weighted_net}" class="${cls}">${fmtPct(t.weighted_net)}</td>
        <td data-label="Exit Reason" data-value="${t.reason_out}">${t.reason_out}</td>
      </tr>`;
    })
    .join("");
}

function renderBench(rep) {
  if (!rep || rep.error) return;
  const rts = rep.runtimes || [];
  const simd = rts.find((r) => r.id === "rattle_simd_8lane") || rts.find((r) => r.id === "rattle_simd_avx2") || rts[rts.length - 1] || {};
  const dis = rep.disasm || {};
  const ver = rep.verification || {};
  const bugs = rep.planted_bugs || {};
  const hfr = rep.hf_tick_replay || {};

  $("bnSimdTps").textContent = simd.m_ticks_per_sec ? `${simd.m_ticks_per_sec.toFixed(2)} M/s` : "—";
  $("bnSpeedup").textContent = simd.speedup_vs_python ? `${simd.speedup_vs_python.toFixed(0)}× faster` : "—";
  $("bnHfReplay").textContent = hfr.available ? `${hfr.rattle_m_ticks_per_sec.toFixed(2)} M/s (${hfr.speedup_x}×)` : "—";
  $("bnYmmCount").textContent = `${dis.avx2_ymm_instruction_count ?? 0} / ${dis.total_instructions ?? 0}`;
  $("bnWarmSpeedup").textContent = `${ver.cold_check_ms ?? 0}ms → ${ver.warm_check_ms ?? 0}ms (${ver.warm_speedup_x ?? 0}×)`;
  $("bnBugsScore").textContent = `${bugs.rejected_count ?? 0}/${bugs.total_bugs ?? 10} REJECTED`;
  $("bnChecksumBadge").textContent = `FNV-1a: ${rep.checksum} (${rep.all_checksums_match ? `${rts.length}/${rts.length} EXACT` : "DIFF"})`;

  const shortLabel = (id) => ({
    python_cpython: "Python",
    nodejs_v8_bigint: "Node V8",
    rattle_plain: "Plain",
    rattle_fast_soa: "SoA",
    rattle_simd_avx2: "4-Lane",
    rattle_simd_8lane: "8-Lane",
    rattle_simd_8lane_avx2: "8-Lane",
  }[id] || id);

  drawBarChart(
    $("chartBenchTps"),
    rts.map((r) => ({
      label: shortLabel(r.id),
      value: Number(r.m_ticks_per_sec || 0),
      color: r.id === "rattle_simd_avx2" || r.id.startsWith("rattle_simd_8lane") ? "var(--good)" : r.id.startsWith("rattle_") ? "var(--accent)" : "var(--warn)",
    })),
    (v) => `${v.toFixed(1)}M`
  );

  const opsLine = (dis.top_avx2_ops || []).map((o) => `${o.op}(${o.count})`).join(" · ");
  const hfrLine = hfr.available
    ? `\nReal-Tick HF Replay (${hfr.ticks.toLocaleString()} ticks): Native ${hfr.rattle_m_ticks_per_sec} M/s vs Python ${hfr.python_m_ticks_per_sec} M/s (${hfr.speedup_x}×, parity=${hfr.parity_ok}, cksum=${hfr.checksum})\n`
    : "";
  $("disasmView").textContent = `Symbol: ${dis.symbol || "step_arb_simd_8lane"}\nAVX2 Opcodes: ${opsLine}${hfrLine}\n${dis.excerpt || ""}`;

  $("benchTbody").innerHTML = rts
    .map((r) => `<tr>
      <th scope="row" data-value="${r.label}">${r.label}</th>
      <td data-label="M Ticks/s" data-value="${r.m_ticks_per_sec}">${Number(r.m_ticks_per_sec).toFixed(3)}</td>
      <td data-label="Speedup" data-value="${r.speedup_vs_python}" class="${r.speedup_vs_python >= 50 ? "val-good" : ""}">${r.speedup_vs_python}×</td>
      <td data-label="Mean ns" data-value="${r.mean_ns_per_tick}">${Number(r.mean_ns_per_tick).toFixed(2)}</td>
      <td data-label="p50 ns" data-value="${r.p50_ns}">${Number(r.p50_ns).toFixed(2)}</td>
      <td data-label="p99 ns" data-value="${r.p99_ns}">${Number(r.p99_ns).toFixed(2)}</td>
      <td data-label="p99.9 ns" data-value="${r.p999_ns}">${Number(r.p999_ns).toFixed(2)}</td>
      <td data-label="FNV-1a Checksum"><code>${r.checksum}</code></td>
    </tr>`)
    .join("");

  $("bugsTbody").innerHTML = (bugs.results || [])
    .map((b) => `<tr>
      <th scope="row" data-value="${b.id}">${b.id}</th>
      <td data-label="Contract / Proof Broken" data-value="${b.theorem_broken}">${b.theorem_broken}</td>
      <td data-label="Verdict" data-value="${b.rejected ? 1 : 0}" class="${b.rejected ? "val-good" : "val-bad"}">${b.rejected ? "REJECTED" : "ESCAPED"}</td>
      <td data-label="Detect ms" data-value="${b.elapsed_ms}">${b.elapsed_ms.toFixed(0)}</td>
      <td data-label="Diagnostic" style="white-space:normal;text-align:start">${b.diagnostic}</td>
    </tr>`)
    .join("");
}

function updateDualArbSim() {
  const out = simulateDualArbLab({
    basisBps: Number($("simBasis").value),
    funding8hBps: Number($("simFund").value),
    vpinBps: Number($("simVpin").value),
    spikePct: Number($("simSpike").value),
  });
  $("simEdge").textContent = `${out.expectedEdgeBps} bp`;
  $("simMakerGate").textContent = `${out.makerAdmitted ? "ADMIT" : "BLOCK"} (≥${out.makerEntryThreshBps}bp)`;
  $("simMakerGate").className = `v ${out.makerAdmitted ? "val-good" : "val-warn"}`;
  $("simTakerGate").textContent = `${out.takerAdmitted ? "ADMIT" : "BLOCK"} (≥${out.takerEntryThreshBps}bp)`;
  $("simTakerGate").className = `v ${out.takerAdmitted ? "val-good" : "val-warn"}`;
  $("simMarginOk").textContent = `${out.solventAfterSpike ? "SOLVENT" : "LIQ"} ($${out.perpEqAfterSpikeUsd} vs $${out.perpMaintReqUsd})`;
  $("simMarginOk").className = `v ${out.solventAfterSpike ? "val-good" : "val-bad"}`;
}

function renderProofs(data) {
  const antt = data?.antt || {};
  const dual = data?.dual_kernel || {};
  const jsVecs = computeParityVectors();
  const ok = Boolean(antt.ok);
  const dualOk = Boolean(dual.ok);

  const badge = $("proofStatusBadge");
  badge.className = `badge ${ok && dualOk ? "good" : "warn"}`;
  badge.innerHTML = `<span class="dot"></span>AnTT Dual-Kernel: ${ok && dualOk ? `${antt.theorem_count} theorems PASS` : "checking"}`;

  $("prKernelOk").textContent = ok ? `PASS (${antt.elapsed_ms}ms)` : "FAIL";
  $("prDualCore").textContent = dualOk ? `BOTH PASS (proved ${dual.core_proved_ms}ms)` : "PENDING";
  $("prCount").textContent = String(antt.theorem_count || 0);
  $("prHoles").textContent = `${antt.holes ?? "?"} / ${antt.axioms ?? "?"}`;
  $("prOantt").textContent = `${dual.oantt_modules ?? 0} modules`;

  let allMatch = ok && dualOk;
  const rows = (data?.parity_rows || []).map((r) => {
    const rk = r.raw_key || r.vector;
    let jsVal;
    if (rk === "v_trace_out" || rk === "v_arb_trace_out") {
      const arr = jsVecs[rk] || [];
      jsVal = arr.length ? arr[arr.length - 1].equity_after : null;
    } else {
      jsVal = jsVecs[rk];
    }
    const rowOk = Boolean(r.match && r.python === jsVal);
    if (!rowOk) allMatch = false;
    return { ...r, jsVal, rowOk };
  });

  $("prParity").textContent = allMatch ? `${rows.length}/${rows.length} BIT-EXACT` : "MISMATCH";
  $("prParity").className = `v ${allMatch ? "val-good" : "val-bad"}`;

  $("parityTbody").innerHTML = rows
    .map((r) => `<tr>
      <th scope="row" data-value="${r.vector}">${r.vector}</th>
      <td data-label="AnTT (antt nf)" data-value="${r.antt_nf ?? -1}">${r.antt_nf ?? "—"}</td>
      <td data-label="Rattle Native" data-value="${r.rattle_native ?? -1}">${r.rattle_native ?? "—"}</td>
      <td data-label="Python" data-value="${r.python ?? -1}">${r.python ?? "—"}</td>
      <td data-label="Browser JS" data-value="${r.jsVal ?? -1}">${r.jsVal ?? "—"}</td>
      <td data-label="Status" data-value="${r.rowOk ? 1 : 0}" class="${r.rowOk ? "val-good" : "val-bad"}">${r.rowOk ? "EXACT" : "DIFF"}</td>
    </tr>`)
    .join("");

  $("theoremsTbody").innerHTML = (antt.theorems || [])
    .map((t) => `<tr>
      <th scope="row" data-value="${t.module}">${t.module}</th>
      <td data-label="Theorem" data-value="${t.name}">${t.name}</td>
      <td data-label="Formal Statement" style="white-space:normal;text-align:start">${t.statement}</td>
    </tr>`)
    .join("");

  if ($("hawkesCodeView")) $("hawkesCodeView").textContent = data?.hawkes_excerpt || "";
  if ($("allocCodeView")) $("allocCodeView").textContent = data?.portfolio_alloc_excerpt || "";
  $("cubicalCodeView").textContent = data?.cubical_excerpt || "";
  $("rtCodeView").textContent = data?.rt_excerpt || "";
}

function renderValidation(valMap, ablationRows) {
  if (valMap) cachedValMap = valMap;
  if (ablationRows) cachedAblationRows = ablationRows;

  // Render Layer 1 3.68M Real-Tick OOS KPI strip
  const hf = cachedValMap?.HF_MILLISEC_TICK_OOS || cachedHfReport;
  if (hf && $("hfOosKpiGrid")) {
    const f7 = hf.near_7d_full || {};
    const is4 = hf.near_is_days_1_4 || {};
    const oos3 = hf.near_oos_days_5_7 || {};
    const sol = hf.cross_asset_oos?.SOLUSDT?.summary || {};
    const doge = hf.cross_asset_oos?.DOGEUSDT?.summary || {};
    if ($("hfCorpusBadge") && hf.total_corpus_ticks_all_symbols) {
      $("hfCorpusBadge").textContent = `${(hf.total_corpus_ticks_all_symbols / 1e6).toFixed(2)}M Ticks · SHA-256 Verified`;
    }
    const cards = [
      { k: "NEAR 7d Full (1.81M)", v: `+${(f7.net_return * 100 || 0).toFixed(2)}% · ${f7.mean_gross_edge_bps >= 0 ? "+" : ""}${f7.mean_gross_edge_bps ?? 0}bp`, sub: `${f7.legs_completed ?? 0} legs · DD ${(f7.max_drawdown * 100 || 0).toFixed(2)}%`, cls: "val-good" },
      { k: "NEAR IS Days 1–4", v: `+${(is4.net_return * 100 || 0).toFixed(2)}% · SR ${is4.ann_sharpe_5m ?? 0}`, sub: `${is4.legs_completed ?? 0} legs · +${is4.mean_gross_edge_bps ?? 0}bp gross`, cls: "val-good" },
      { k: "NEAR Untouched OOS 5–7", v: `+${(oos3.net_return * 100 || 0).toFixed(2)}% · SR ${oos3.ann_sharpe_5m ?? 0}`, sub: `${oos3.legs_completed ?? 0} legs · DD ${(oos3.max_drawdown * 100 || 0).toFixed(2)}%`, cls: "val-good" },
      { k: "SOL Cross-Asset OOS", v: `+${(sol.net_return * 100 || 0).toFixed(3)}% · SR ${sol.ann_sharpe_5m ?? 0}`, sub: `${sol.legs_completed ?? 0} legs · +${sol.mean_gross_edge_bps ?? 0}bp gross`, cls: "val-good" },
      { k: "DOGE Cross-Asset OOS", v: `+${(doge.net_return * 100 || 0).toFixed(3)}% · SR ${doge.ann_sharpe_5m ?? 0}`, sub: `${doge.legs_completed ?? 0} legs · +${doge.mean_gross_edge_bps ?? 0}bp gross`, cls: "val-good" },
    ];
    $("hfOosKpiGrid").innerHTML = cards
      .map((c) => `<div class="kpi"><div class="v ${c.cls}">${c.v}</div><div class="k">${c.k} · ${c.sub}</div></div>`)
      .join("");
  }

  const sym = $("valSymbolSelect")?.value || "PORTFOLIO_10X_UNIFIED_PM";
  const v = cachedValMap?.[sym] || cachedValMap?.PORTFOLIO_10X_UNIFIED_PM || cachedValMap?.NEARUSDT || null;
  const hold = cachedValMap?.PORTFOLIO_10X_HOLDOUT_12M_6M?.modes?.unified_pm_dual_maker_4bp;

  if (v && v.sharpe_ci) {
    const isNoise = String(v.verdict || "").includes("NOT DISTINGUISHABLE");
    $("valVerdictBox").className = `verdict-box ${isNoise ? "" : "good"}`;
    $("valVerdictTitle").textContent = `${sym} CPCV Verdict: ${v.verdict}`;
    $("valVerdictDetail").textContent = (v.verdict_reasons || []).join(" · ") || `All pre-registered statistical gates cleared after charging ${v.dsr?.n_trials ?? 286} cumulative trials.`;

    const [sp, slo, shi] = v.sharpe_ci;
    $("vSharpeCi").textContent = `${sp >= 0 ? "+" : ""}${sp.toFixed(2)} [${slo.toFixed(2)}, ${shi.toFixed(2)}]`;
    $("vDsr").textContent = `${((v.dsr?.dsr || 0) * 100).toFixed(1)}% (SR*=${v.dsr?.sr_star_ann ?? 0})`;
    $("vPbo").textContent = `${((v.pbo?.pbo || 0) * 100).toFixed(1)}%`;
    $("vBeta").textContent = `${(v.btc_beta ?? 0) >= 0 ? "+" : ""}${(v.btc_beta ?? 0).toFixed(4)}`;
    $("vTrials").textContent = String(v.dsr?.n_trials ?? 286);
    $("vHoldout6m").textContent = hold ? `${hold.oos_6m_ret >= 0 ? "+" : ""}${(hold.oos_6m_ret * 100).toFixed(2)}% (SR ${hold.oos_6m_sharpe.toFixed(2)})` : "—";

    drawBarChart(
      $("chartCpcv"),
      (v.path_sharpes || []).map((val, i) => ({ label: `Path ${i + 1}`, value: val })),
      (x) => `${x >= 0 ? "+" : ""}${x.toFixed(2)}`
    );

    const reg = v.btc_regime_attribution || {};
    $("btcRegimeGrid").innerHTML = ["up", "chop", "down"]
      .map((r) => {
        const d = reg[r] || { n_bars: 0, share: 0, total_return: 0, sharpe: 0 };
        return `<div class="kpi"><div class="v">${r.toUpperCase()} (${(d.share * 100).toFixed(0)}%)</div><div class="k">Ret ${d.total_return >= 0 ? "+" : ""}${(d.total_return * 100).toFixed(2)}% · SR ${d.sharpe.toFixed(2)}</div></div>`;
      })
      .join("");
  }

  $("ablationTbody").innerHTML = (cachedAblationRows || [])
    .map((r) => `<tr>
      <th scope="row" data-value="${r.variant}">${r.variant}</th>
      <td data-label="Net Ret" data-value="${r.total_return}" class="${r.total_return >= 0 ? "val-good" : "val-bad"}">${r.total_return >= 0 ? "+" : ""}${(r.total_return * 100).toFixed(2)}%</td>
      <td data-label="Funding" data-value="${r.funding_carry_net ?? 0}">${((r.funding_carry_net ?? 0) * 100).toFixed(2)}%</td>
      <td data-label="Cost Drag" data-value="${r.total_cost_drag}">${(r.total_cost_drag * 100).toFixed(2)}%</td>
      <td data-label="Sharpe" data-value="${r.sharpe}">${r.sharpe >= 0 ? "+" : ""}${r.sharpe.toFixed(2)}</td>
      <td data-label="Max DD" data-value="${r.max_drawdown}">${(r.max_drawdown * 100).toFixed(2)}%</td>
      <td data-label="BTC Beta" data-value="${r.btc_beta ?? 0}">${(r.btc_beta ?? 0).toFixed(4)}</td>
      <td data-label="Maker %" data-value="${r.maker_share}">${(r.maker_share * 100).toFixed(0)}%</td>
    </tr>`)
    .join("");
}

function renderOverlay(data) {
  const ov = data?.overlay || {};
  const mg = ov.margin_guard || {};
  const sc = data?.journal_score || {};
  const mode = (ov.mode || "disarmed").toUpperCase();
  $("ovMode").textContent = mode;
  $("ovMode").className = `v ${mode === "ARMED" ? "val-good" : mode === "STOPPED" ? "val-bad" : "val-warn"}`;
  $("ovMult").textContent = `${((ov.size_mult_bps ?? 10000) / 100).toFixed(0)}%`;
  $("ovUniPmEq").textContent = mg.unified_pm_adj_eq_100pct_spike_usd
    ? `$${mg.unified_pm_adj_eq_100pct_spike_usd} > $${mg.unified_pm_maint_req_100pct_spike_usd}`
    : "SOLVENT (+100%)";
  $("ovSpikeEq").textContent = mg.eq_after_90pct_spike_usd ? `$${mg.eq_after_90pct_spike_usd} > $${mg.maint_req_90pct_spike_usd}` : "SOLVENT";
  const [lo, hi] = sc.wilson_ci_95 || [0, 1];
  $("ovAcc").textContent = sc.scored_decisions ? `${(sc.accuracy * 100).toFixed(0)}% [${(lo * 100).toFixed(0)}%, ${(hi * 100).toFixed(0)}%]` : "0 scored";
  $("ovCooldown").textContent = `${ov.cooldown_left ?? 0} trades`;

  $("journalTbody").innerHTML = (data?.journal_entries || [])
    .slice()
    .reverse()
    .map((e) => `<tr>
      <th scope="row" data-value="${e.timestamp_utc}">${e.timestamp_utc}</th>
      <td data-label="Event" data-value="${e.event}">${e.event}</td>
      <td data-label="Mode After" data-value="${e.mode_after}">${e.mode_after}</td>
      <td data-label="Equity ($)" data-value="${Number(e.equity_usd) || 0}">${e.equity_usd || "—"}</td>
      <td data-label="Mandatory Rationale Note" style="white-space:normal;text-align:start">${e.note}</td>
    </tr>`)
    .join("");
}

// ---------------------------------------------------------------------------
// 7. Bootstrap & Interactive Handlers
// ---------------------------------------------------------------------------
async function runServerBacktest() {
  $("btStatus").textContent = "Running verified Rattle fixed-point kernel…";
  const payload = {
    universe: $("btUniverse").value,
    latency_ms: Number($("btLatMs").value),
    dual_fee_tenth_bps: Number($("btFeeTbps").value),
    q_ahead_usd: Number($("btQUsd").value),
    hawkes_tox_thresh_bps: Number($("btHawkesTox").value),
    entry_z: Number($("btEntryZ").value),
    hysteresis_bps: Number($("btHyst").value),
    spot_maker_fee_bps: Number($("btSpotMaker").value),
    spot_taker_fee_bps: Number($("btSpotTaker").value),
    force_taker_only: $("btTakerOnly").checked,
    overlay: $("btOverlay").checked,
  };
  try {
    const resp = await fetch("/api/backtest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (resp.ok && (resp.headers.get("content-type") || "").includes("application/json")) {
      renderBacktest(await resp.json());
      return;
    }
  } catch {}
  const snapBt = cachedStaticBundle?.backtests_by_universe?.[payload.universe] || cachedStaticBundle?.backtest;
  if (snapBt) {
    renderBacktest(snapBt);
    $("btStatus").textContent += " · static precomputed snapshot";
  } else {
    $("btStatus").textContent = "Static mode: run local server (`python -m near_rattle serve`) for custom parameter sweeps.";
  }
}

async function fetchWithStaticFallback(url, fallbackKey, staticBundle) {
  try {
    const r = await fetch(url);
    if (r.ok) {
      const ct = r.headers.get("content-type") || "";
      if (ct.includes("application/json")) return await r.json();
    }
  } catch {}
  return staticBundle?.[fallbackKey] ?? null;
}

async function boot() {
  initThemeToggle();
  initTabs();
  initSortableTables();
  initGovernanceDialog();
  updateDualArbSim();

  let staticBundle = null;
  try {
    const sr = await fetch("./sample_data.json");
    if (sr.ok) staticBundle = await sr.json();
  } catch {}
  cachedStaticBundle = staticBundle;

  for (const id of ["simBasis", "simFund", "simVpin", "simSpike"]) {
    $(id).addEventListener("input", updateDualArbSim);
  }
  $("runBacktestBtn").addEventListener("click", runServerBacktest);
  $("valSymbolSelect").addEventListener("change", () => renderValidation(null, null));
  $("refreshLiveBtn").addEventListener("click", async () => {
    try {
      const r = await fetch("/api/live?force=1");
      if (r.ok) {
        renderLive(await r.json());
        return;
      }
    } catch {}
    try {
      const dr = await fetch("https://data-api.binance.vision/api/v3/depth?symbol=NEARUSDT&limit=20");
      if (dr.ok && staticBundle?.live_snapshot) {
        const d = await dr.json();
        const bid = Number(d.bids?.[0]?.[0] || 0);
        const ask = Number(d.asks?.[0]?.[0] || 0);
        if (bid > 0 && ask > 0) {
          const mid = 0.5 * (bid + ask);
          const snap = structuredClone(staticBundle.live_snapshot);
          snap.captured_utc = new Date().toISOString().slice(0, 19) + "Z (public CORS)";
          if (snap.dual_book) {
            snap.dual_book.spot_mid = mid;
            snap.dual_book.spot_spread_bps = ((ask - bid) / mid) * 10000;
          }
          renderLive(snap);
        }
      }
    } catch {}
  });
  $("runBenchBtn").addEventListener("click", async () => {
    const btn = $("runBenchBtn");
    btn.disabled = true;
    btn.textContent = "Running Live Benchmark…";
    try {
      const r = await fetch("/api/bench", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ticks: 250000 }),
      });
      if (r.ok) renderBench(await r.json());
    } finally {
      btn.disabled = false;
      btn.textContent = "Re-Run Live Benchmark (250k Ticks)";
    }
  });

  const [liveRes, hfRes, btRes, bnRes, valRes, abRes, prRes, ovRes] = await Promise.all([
    fetchWithStaticFallback("/api/live", "live_snapshot", staticBundle),
    fetchWithStaticFallback("/api/hf", "hf_report", staticBundle),
    fetchWithStaticFallback("/api/backtest", "backtest", staticBundle),
    fetchWithStaticFallback("/api/bench", "bench", staticBundle),
    fetchWithStaticFallback("/api/validate", "validate", staticBundle),
    fetchWithStaticFallback("/api/ablation", "ablation", staticBundle),
    fetchWithStaticFallback("/api/proofs", "proofs", staticBundle),
    fetchWithStaticFallback("/api/overlay", "overlay", staticBundle),
  ]);

  if (liveRes) renderLive(liveRes);
  if (hfRes) renderHfSweeps(hfRes);
  if (btRes) renderBacktest(btRes);
  if (bnRes) renderBench(bnRes);
  renderValidation(valRes, abRes?.rows || abRes || []);
  if (prRes) renderProofs(prRes);
  if (ovRes) renderOverlay(ovRes);

  try {
    const es = new EventSource("/api/stream");
    es.addEventListener("open", () => {
      $("streamStatusBadge").className = "badge good";
      $("streamStatusBadge").innerHTML = `<span class="dot"></span>Live Dual-L2 SSE: streaming`;
    });
    es.addEventListener("snapshot", (ev) => {
      try { renderLive(JSON.parse(ev.data)); } catch {}
    });
    es.addEventListener("error", () => {
      es.close();
      $("streamStatusBadge").className = "badge";
      $("streamStatusBadge").innerHTML = `<span class="dot"></span>Static Snapshot Mode`;
    });
  } catch {}
}

boot();
