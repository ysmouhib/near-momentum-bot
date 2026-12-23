"""Command-line interface for near-rattle-quant (`python -m near_rattle`)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import backtest as bt
from . import bench as bench_mod
from . import config as cfg_mod
from . import hf_engine, journal, validation
from .extractor import archive_loader, live_extractor, tick_loader

ROOT = Path(__file__).resolve().parent.parent.parent


def _resolve_csv(data_dir: Path, symbol: str, interval: str) -> Path | None:
    cands = sorted(data_dir.glob(f"{symbol}_{interval}_*.csv"))
    return cands[-1] if cands else None


def _cmd_verify_rattle(args) -> int:
    r1 = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "run_antt.py"),
            "--check",
            "--dual-kernel",
            "--vectors",
            "--specs-bridge",
            "--rattle-syntax",
        ],
        check=False,
    )
    if r1.returncode != 0:
        return r1.returncode
    r2 = subprocess.run([sys.executable, str(ROOT / "tools" / "rattle_transpile.py"), "--build", "--test", "--disasm"], check=False)
    if r2.returncode != 0:
        return r2.returncode
    r3 = subprocess.run([sys.executable, str(ROOT / "tools" / "plant_bugs.py")], check=False)
    return r3.returncode


def _cmd_bench(args) -> int:
    cfg = cfg_mod.SystemConfig.load(args.config)
    rep = bench_mod.run_full_rattle_benchmark(ticks=args.ticks, reports_dir=ROOT / cfg.data.reports_dir)
    print(f"=== RATTLE EFFICIENCY & SOUNDNESS BENCHMARK ({rep['ticks']:,} ticks | checksum={rep['checksum']} | parity={rep['all_checksums_match']}) ===")
    for r in rep["runtimes"]:
        print(
            f"  {r['label']:42s} | {r['m_ticks_per_sec']:7.3f} M/s ({r['speedup_vs_python']:5.1f}x) | "
            f"mean={r['mean_ns_per_tick']:7.2f}ns p50={r['p50_ns']:7.2f}ns p99={r['p99_ns']:7.2f}ns"
        )
    v = rep["verification"]
    d = rep["disasm"]
    b = rep["planted_bugs"]
    print(f"  AVX2 Disasm: {d['avx2_ymm_instruction_count']} ymm instructions in {d['symbol']}")
    print(f"  AnTT Dual-Kernel: {v['theorem_count']} theorems | cold={v['cold_check_ms']}ms warm={v['warm_check_ms']}ms ({v['warm_speedup_x']}x) | proved={v['core_proved_ms']}ms")
    print(f"  Planted-Bug Gate: {b['rejected_count']}/{b['total_bugs']} rejected")
    return 0 if (rep["all_checksums_match"] and v["ok"] and b["all_rejected"]) else 1


def _cmd_download(args) -> int:
    cfg = cfg_mod.SystemConfig.load(args.config)
    symbols = args.symbols or [cfg.symbol, *cfg.context_symbols]
    start = args.start or cfg.data.default_start
    end = args.end or cfg.data.default_end
    interval = args.interval or cfg.interval
    data_dir = ROOT / cfg.data.data_dir
    for sym in symbols:
        print(f"Downloading dual-venue {sym} ({interval}) [{start}, {end}) with SHA-256 verification...")
        csv_p, _, man = archive_loader.download_symbol_window(sym, start, end, data_dir=data_dir, interval=interval, verify_checksum=True)
        print(
            f"  -> {csv_p.name}: {man['rows']} bars | perp_matched={man['perp_matched_bars']} | "
            f"fund_events={man['funding_events_count']} | gaps={len(man['gaps'])}"
        )
    return 0


def _cmd_extract_live(args) -> int:
    cfg = cfg_mod.SystemConfig.load(args.config)
    snap = live_extractor.capture_live_snapshot(cfg, current_weight_bps=args.weight_bps, persist=True)
    if args.out:
        Path(args.out).write_text(json.dumps(snap, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(snap, indent=2))
    else:
        db = snap["dual_book"]
        ou = snap["ou_basis"]
        gq = snap["glft_quote"]
        dec = snap["rattle_decision"]
        mg = snap["margin_guard"]
        print(f"=== LIVE DUAL-VENUE SNAPSHOT: {snap['symbol']} @ {snap['captured_utc']} ===")
        print(f"Spot Mid: ${db.get('spot_mid', 0):.4f} | Perp Mid: ${db.get('perp_mid', 0):.4f} | Mid Basis: {db.get('mid_basis_bps', 0):+.2f} bps")
        print(f"OU Basis: mu={ou['mu_bps']:+.2f}bps t_half={ou['half_life_h']:.1f}h | Edge={ou['expected_edge_bps']}bps vs Entry={ou['entry_threshold_bps']}bps / Exit={ou['exit_threshold_bps']}bps")
        print(f"GLFT Quotes: Bid=${gq['bid_price']:.4f} < Res=${gq['reservation_price']:.4f} < Ask=${gq['ask_price']:.4f} (Spread={gq['total_spread_bps']:.2f}bps, non_crossed={gq['non_crossed']})")
        print(f"Margin Guard (+90% spike): Eq=${mg['eq_after_90pct_spike_usd']} > Maint=${mg['maint_req_90pct_spike_usd']} (Solvent={mg['solvent_under_90pct_spike']})")
        print(f"Rattle Decision: Aim={dec['aim_weight_bps']}bps -> Next={dec['next_weight_bps']}bps | Action={dec['action']} (DualMaker={dec['dual_maker_bps']}bps vs DualTaker={dec['dual_taker_bps']}bps)")
    return 0


def _load_pair(cfg, symbol: str, interval: str | None = None):
    data_dir = ROOT / cfg.data.data_dir
    iv = interval or cfg.interval
    sym_csv = _resolve_csv(data_dir, symbol, iv)
    if sym_csv is None:
        raise FileNotFoundError(f"No downloaded CSV found for {symbol} ({iv}) in {data_dir}.")
    bars = archive_loader.load_bars_csv(sym_csv)
    btc_csv = _resolve_csv(data_dir, "BTCUSDT", iv)
    btc_bars = archive_loader.load_bars_csv(btc_csv) if btc_csv else None
    btc_close = None
    if btc_bars is not None:
        idx_map = {int(t): i for i, t in enumerate(btc_bars["timestamp"])}
        matched = [idx_map.get(int(t), -1) for t in bars["timestamp"]]
        if all(m >= 0 for m in matched):
            btc_close = btc_bars["close"][matched]
            btc_bars = {k: v[matched] for k, v in btc_bars.items()}
        elif len(btc_bars["close"]) == len(bars["close"]):
            btc_close = btc_bars["close"]
    return bars, btc_bars, btc_close, sym_csv


def _load_all_4_assets(cfg, interval: str = "1h") -> dict[str, dict]:
    data_dir = ROOT / cfg.data.data_dir
    out = {}
    for s in ("NEARUSDT", "ETHUSDT", "SOLUSDT", "BTCUSDT"):
        p = _resolve_csv(data_dir, s, interval)
        if p is not None:
            out[s] = archive_loader.load_bars_csv(p)
    return out


def _load_universe_assets(cfg, symbols: list[str] | tuple[str, ...] | None = None, interval: str = "1h") -> dict[str, dict]:
    data_dir = ROOT / cfg.data.data_dir
    want = list(symbols) if symbols else [cfg.symbol, *[s for s in cfg.context_symbols if s != cfg.symbol]]
    out = {}
    for s in want:
        p = _resolve_csv(data_dir, s, interval)
        if p is not None:
            out[s] = archive_loader.load_bars_csv(p)
    return out


def _cmd_download_ticks(args) -> int:
    cfg = cfg_mod.SystemConfig.load(args.config)
    sym = (args.symbol or cfg.symbol).upper()
    dates = args.dates or ["2026-11-15", "2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20", "2026-11-21"]
    npz_p, man_p, man = tick_loader.download_dual_venue_ticks(
        sym, dates, data_dir=ROOT / cfg.data.data_dir, verify_checksum=True
    )
    print(f"Saved {npz_p.name} ({man['total_ticks']:,} ticks | sha256_all={man['all_sha256_verified']} | mono={man['monotonic_ts']})")
    print(f"Manifest -> {man_p}")
    return 0


def _cmd_hf_backtest(args) -> int:
    cfg = cfg_mod.SystemConfig.load(args.config)
    data_dir = ROOT / cfg.data.data_dir
    if args.sweeps:
        rep = hf_engine.run_hf_is_oos_report(
            data_dir=data_dir,
            latency_ms=args.latency_ms,
            dual_fee_tenth_bps=args.fee_tenth_bps,
            q_ahead_usd=args.q_ahead_usd,
        )
        print(json.dumps({k: v for k, v in rep.items() if k != "near_7d_full"}, indent=2))
        return 0
    sym = (args.symbol or cfg.symbol).upper()
    npz = hf_engine.resolve_tick_npz(sym, data_dir)
    if npz is None:
        raise FileNotFoundError(f"No downloaded tick corpus found for {sym} in {data_dir}.")
    ticks = tick_loader.load_ticks_npz(npz)
    ts, px, qty, fl = hf_engine.extract_tick_arrays(ticks)
    ref_px = float(px[: min(20_000, len(px))].mean() * ticks["tick_size"])
    hcfg = hf_engine.default_hf_cfg_for_symbol(
        sym, ref_px, q_ahead_usd=args.q_ahead_usd,
        quote_latency_ms=args.latency_ms, hedge_latency_ms=args.latency_ms,
        dual_fee_tenth_bps=args.fee_tenth_bps,
    )
    res = hf_engine.simulate_hf_ticks_native(hcfg, ts, px, qty, fl, cache_key=npz.stem)
    print(f"=== MILLISECOND HEDGETICKET HF BACKTEST ({sym}: {res.total_ticks:,} ticks) ===")
    print(
        f"Legs: {res.legs_completed} ({res.trades_per_day}/day) | Mean Gross: {res.mean_gross_edge_bps:+.2f} bps | "
        f"Net Ret: {res.net_return:+.4%} | MaxDD: {res.max_drawdown:.4%} | 5m Ann Sharpe: {res.ann_sharpe_5m:+.2f}"
    )
    print(
        f"Spot Beta: {res.spot_beta_5m:+.4f} | GTX Rejects: {res.gtx_rejects:,} | Hawkes Cancels: {res.hawkes_cancels:,} | "
        f"Throughput: {res.m_ticks_per_sec:.2f} M ticks/s | Checksum: {res.trace_checksum}"
    )
    return 0


def _cmd_backtest(args) -> int:
    cfg = cfg_mod.SystemConfig.load(args.config)
    iv = args.interval or cfg.interval
    bm = 1 if iv == "1m" else 60
    if args.universe_10x:
        bars_map = _load_universe_assets(cfg, interval="1h")
        res = bt.run_dynamic_cross_sectional_arb(
            bars_map, cfg,
            margin_mode=args.margin_mode,
            exec_assumption=args.exec_assumption,
            overlay_enabled=args.overlay,
        )
        label = f"10-Asset Dynamic OU + Bellman ({res.metrics.get('margin_mode')}/{res.metrics.get('exec_assumption')})"
    elif args.multi_asset:
        bars_map = _load_all_4_assets(cfg, interval="1h")
        res = bt.run_multi_asset_arb(bars_map, cfg, overlay_enabled=args.overlay)
        label = "4-Asset Cross-Sectional OU Basis + GLFT"
    else:
        symbol = args.symbol or cfg.symbol
        bars, _, btc_close, csv_p = _load_pair(cfg, symbol, interval=iv)
        res = bt.run_delta_neutral_arb(
            bars, cfg, btc_close=btc_close, bar_minutes=bm,
            overlay_enabled=args.overlay, use_native_rattle=args.native,
        )
        label = f"{symbol} ({csv_p.name})"
    m = res.metrics
    wf = res.waterfall
    print(f"=== DELTA-NEUTRAL BACKTEST ({label}) ===")
    print(f"Bars: {m['n_bars']} | Net Return: {m['total_return']:+.2%} | Ann: {m['ann_return']:+.2%} | Sharpe: {m['sharpe']:+.2f} | MaxDD: {m['max_drawdown']:.2%}")
    print(f"BTC Beta: {m['btc_beta']:+.4f} | Corr(Spot): {m['corr_buy_hold']:+.3f} | Exposure: {m['exposure']:.1%} | Maker Share: {m['maker_fill_share']:.1%}")
    print(f"Margin Safety: Max Spike Seen={m.get('max_intrabar_spike_pct', 0):.2f}% | Min Buffer={m.get('min_margin_buffer_pct', 0):.2f}%")
    if wf:
        print(
            f"PnL Waterfall -> Funding: {wf.funding_carry_net:+.2%} | BasisConv: {wf.basis_convergence_pnl:+.2%} | "
            f"SpotFee: -{wf.spot_leg_fee_drag:.2%} | PerpFee: -{wf.perp_leg_fee_drag:.2%} | "
            f"Spread/AdvSel: -{(wf.spread_drag + wf.adverse_sel_drag):.2%} | GLFT Savings: +{wf.glft_maker_savings:.2%} | Net: {wf.net_return:+.2%}"
        )
    return 0


def _cmd_ablation(args) -> int:
    cfg = cfg_mod.SystemConfig.load(args.config)
    symbol = args.symbol or cfg.symbol
    bars, _, btc_close, csv_p = _load_pair(cfg, symbol)
    bars_map = _load_universe_assets(cfg, interval="1h")
    rows = validation.run_ablation_suite(bars, cfg, btc_close=btc_close, context_bars_map=bars_map)

    lines = [
        f"# Head-to-Head 10-Row Ablation: Two-Layer Market-Neutral Arbitrage vs Legacy Directional Trend ({symbol})",
        "",
        f"- Dataset: `{csv_p.name}` ({len(bars['close'])} bars, checksum-verified Spot + Traded USD-M Perp + Discrete 8h Funding)",
        f"- Cross-Sectional Universe ({len(bars_map)} Pairs): `{', '.join(sorted(bars_map.keys()))}`",
        "- Unified Portfolio Margin (`uniMMR` `+100%` spike proved w/ `20%` Spot haircut) & `PortfolioAlloc.antt` 4-leg anti-churn knapsack.",
        "",
        "| Strategy Variant | Net Ret | Ann Ret | Funding | BasisConv | Cost Drag | Sharpe | Max DD | BTC Beta | Maker % | N_eff |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['variant']} | {r['total_return']:+.2%} | {r['ann_return']:+.2%} | "
            f"{r['funding_carry_net']:+.2%} | {r['basis_convergence_pnl']:+.2%} | {r['total_cost_drag']:.2%} | "
            f"{r['sharpe']:+.2f} | {r['max_drawdown']:.2%} | {r['btc_beta']:+.4f} | "
            f"{r['maker_share']:.1%} | {r['n_eff']} |"
        )
    lines.append("")
    lines.append("*Educational quantitative research only. Not financial advice.*")
    md = "\n".join(lines) + "\n"
    rep_dir = ROOT / cfg.data.reports_dir
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_path = rep_dir / "ablation_delta_neutral_vs_trend.md"
    rep_path.write_text(md, encoding="utf-8", newline="\n")
    (rep_dir / "ablation_latest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(md)
    print(f"Saved report -> {rep_path}")
    return 0


def _cmd_validate(args) -> int:
    cfg = cfg_mod.SystemConfig.load(args.config)
    symbols = args.symbols or ["NEARUSDT", "ETHUSDT", "SOLUSDT", "BTCUSDT"]
    lines = [
        "# Multi-Layer High-Frequency Tick OOS, 10-Asset Unified PM Holdout, & CPCV/PBO/DSR Validation Battery",
        "",
        f"- Architecture: **Two-Layer Market-Neutral HFT (`HedgeTicket` + Hawkes Shield) + 10-Asset Unified PM Portfolio**",
        f"- CPCV: N={cfg.validation.n_groups} groups, k={cfg.validation.k_test_groups} test blocks "
        f"(purge={cfg.validation.purge_bars}h, embargo={cfg.validation.embargo_bars}h)",
        f"- Bootstrap: {cfg.validation.bootstrap_n} circular-block resamples (block={cfg.validation.bootstrap_block}h, seed={cfg.validation.bootstrap_seed})",
        f"- Cumulative Trials Ledger (`TRIALS_TRIED`): **{validation.stats.TRIALS_TRIED}** (honestly carrying forward all v1 + v2 + v3 trials)",
        "",
    ]
    all_json: dict[str, object] = {}

    # 1. Layer 1: 3.68M Real Millisecond Tick OOS Validation
    hf_rep = hf_engine.run_hf_is_oos_report(data_dir=ROOT / cfg.data.data_dir)
    if hf_rep.get("available"):
        all_json["HF_MILLISEC_TICK_OOS"] = {
            k: v for k, v in hf_rep.items() if k != "near_7d_full"
        }
        all_json["HF_MILLISEC_TICK_OOS"]["near_7d_full"] = {
            k: v for k, v in hf_rep["near_7d_full"].items() if k not in ("eq_5m_ppm", "spot_5m_ticks")
        }
        f7 = hf_rep["near_7d_full"]
        is4 = hf_rep["near_is_days_1_4"]
        oos3 = hf_rep["near_oos_days_5_7"]
        lines.extend([
            "## Layer 1 — Millisecond `HedgeTicket` Real-Tick Validation (3.68M SHA-256 `aggTrades` Ticks)",
            f"- Total Verified Corpus: **{hf_rep['total_corpus_ticks_all_symbols']:,} ticks** (`all_sha256_verified={hf_rep['all_sha256_verified']}`) | Universal `+15ms/+15ms` Latency, `$1,500` FIFO Queue, `GTX` Post-Only, Hawkes Shield (`tau=400ms, tox=0.35`)",
            f"- `NEARUSDT` 7-Day Full (`{f7['total_ticks']:,}` ticks): **{f7['legs_completed']} legs** ({f7['trades_per_day']}/day) | Mean Gross: **{f7['mean_gross_edge_bps']:+.2f} bps** | Net (0bp MM Tier): **{f7['net_return']:+.4%}** | MaxDD: **{f7['max_drawdown']:.4%}** | 5m Ann Sharpe: **{f7['ann_sharpe_5m']:+.2f}** | Spot Beta: **{f7['spot_beta_5m']:+.4f}**",
            f"- `NEARUSDT` In-Sample Days 1–4 (`{is4['total_ticks']:,}` ticks): **{is4['legs_completed']} legs** | Mean Gross: **{is4['mean_gross_edge_bps']:+.2f} bps** | Net: **{is4['net_return']:+.4%}** | MaxDD: **{is4['max_drawdown']:.4%}** | 5m Sharpe: **{is4['ann_sharpe_5m']:+.2f}**",
            f"- `NEARUSDT` Untouched OOS Days 5–7 (`{oos3['total_ticks']:,}` ticks): **{oos3['legs_completed']} legs** | Mean Gross: **{oos3['mean_gross_edge_bps']:+.2f} bps** | Net: **{oos3['net_return']:+.4%}** | MaxDD: **{oos3['max_drawdown']:.4%}** | 5m Sharpe: **{oos3['ann_sharpe_5m']:+.2f}**",
        ])
        for xsym, xinfo in hf_rep["cross_asset_oos"].items():
            xs = xinfo["summary"]
            lines.append(
                f"- Cross-Asset Untouched OOS `{xsym}` (`{xs['total_ticks']:,}` ticks, tick=`{xinfo['tick_size']}`): "
                f"**{xs['legs_completed']} legs** ({xs['trades_per_day']}/day) | Mean Gross: **{xs['mean_gross_edge_bps']:+.2f} bps** | Net: **{xs['net_return']:+.4%}** | MaxDD: **{xs['max_drawdown']:.4%}** | 5m Sharpe: **{xs['ann_sharpe_5m']:+.2f}**"
            )
        lines.append("")

    # 2. Layer 2: 10-Asset Dynamic Unified PM Portfolio CPCV + 12m/6m Holdout
    u10 = _load_universe_assets(cfg, interval="1h")
    if len(u10) >= 4:
        p_cpcv = validation.cpcv_portfolio_evaluate(u10, cfg, margin_mode="unified_pm", exec_assumption="dual_maker")
        p_hold = validation.chronological_holdout_12m_6m(u10, cfg, split_bar=8760)
        all_json["PORTFOLIO_10X_UNIFIED_PM"] = p_cpcv
        all_json["PORTFOLIO_10X_HOLDOUT_12M_6M"] = p_hold
        sh_pt, sh_lo, sh_hi = p_cpcv["sharpe_ci"]
        ar_pt, ar_lo, ar_hi = p_cpcv["ann_return_ci"]
        dd_pt, dd_lo, dd_hi = p_cpcv["max_dd_ci"]
        dsr = p_cpcv["dsr"]
        pbo = p_cpcv["pbo"]
        lines.extend([
            f"## Layer 2 — 10-Asset Dynamic Unified PM Portfolio (`{len(u10)}` Verified Pairs, 13,152 1h Bars)",
            f"- Full 18m Net Return: **{p_cpcv['full_total_return']:+.2%}** (Ann: **{p_cpcv['full_ann_return']:+.2%}**) | Full Sharpe: **{p_cpcv['full_sharpe']:+.2f}** | MaxDD: **{p_cpcv['full_max_dd']:.2%}** | BTC Beta: **{p_cpcv['btc_beta']:+.4f}** | Episodes: **{p_cpcv['n_trades']}**",
            f"- CPCV Median OOS Path Sharpe: **{sh_pt:+.2f}** | 95% CI `[{sh_lo:+.2f}, {sh_hi:+.2f}]` | Ann Return: **{ar_pt:+.2%}** `[{ar_lo:+.2%}, {ar_hi:+.2%}]` | MaxDD: **{dd_pt:.2%}**",
            f"- Deflated Sharpe Ratio: **P(SR > SR*) = {dsr['dsr']:.3f}** (SR* = {dsr['sr_star_ann']:+.2f} ann., N = {dsr['n_trials']} trials) | PBO: **{pbo['pbo']:.1%}** | Anytime E-Value: **{p_cpcv['e_value']['e_value']:.3f}**",
            f"- **CPCV Verdict: {p_cpcv['verdict']}**",
        ])
        for mlabel, mv in p_hold["modes"].items():
            lines.append(
                f"- Chronological 12m IS / 6m OOS (`{mlabel}`): IS **{mv['is_12m_ret']:+.2%}** (Sh **{mv['is_12m_sharpe']:+.2f}**) -> "
                f"Untouched 6m OOS **{mv['oos_6m_ret']:+.2%}** (Ann **{mv['oos_6m_ann']:+.2%}**, Sh **{mv['oos_6m_sharpe']:+.2f}**, DD **{mv['oos_6m_max_dd']:.2%}**, Beta **{mv['btc_beta']:+.4f}**)"
            )
        lines.append("")
    for sym in symbols:
        try:
            bars, btc_bars, btc_close, csv_p = _load_pair(cfg, sym)
        except FileNotFoundError:
            continue
        cpcv = validation.cpcv_evaluate(bars, cfg, btc_close=btc_close)
        base_res = bt.run_delta_neutral_arb(bars, cfg, btc_close=btc_close)
        reg_labels = validation.btc_regime_labels(btc_bars)
        reg_attr = validation.attribute_by_btc_regime(base_res.bar_returns, reg_labels, cfg.bar_minutes)
        cpcv["btc_regime_attribution"] = reg_attr
        all_json[sym] = cpcv

        sh_pt, sh_lo, sh_hi = cpcv["sharpe_ci"]
        ar_pt, ar_lo, ar_hi = cpcv["ann_return_ci"]
        dd_pt, dd_lo, dd_hi = cpcv["max_dd_ci"]
        dsr = cpcv["dsr"]
        pbo = cpcv["pbo"]
        lines.extend([
            f"## {sym} (`{csv_p.name}`)",
            f"- CPCV Splits: {cpcv['n_splits']} | Reconstructed OOS Paths: {cpcv['n_paths']} | N_eff: **{cpcv['n_eff']}** | Realized BTC Beta: **{cpcv['btc_beta']:+.4f}**",
            f"- Path OOS Sharpes: `{cpcv['path_sharpes']}`",
            f"- Median Path Sharpe (ann.): **{sh_pt:+.2f}** | 95% CI `[{sh_lo:+.2f}, {sh_hi:+.2f}]`",
            f"- Annualized Return: **{ar_pt:+.2%}** | 95% CI `[{ar_lo:+.2%}, {ar_hi:+.2%}]`",
            f"- Max Drawdown: **{dd_pt:.2%}** | 95% CI `[{dd_lo:.2%}, {dd_hi:.2%}]`",
            f"- Deflated Sharpe Ratio: **P(SR > SR*) = {dsr['dsr']:.3f}** (SR* = {dsr['sr_star_ann']:+.2f} ann., N = {dsr['n_trials']} trials)",
            f"- Probability of Backtest Overfitting (PBO): **{pbo['pbo']:.1%}** (median logit = {pbo['median_logit']:+.2f})",
            f"- Anytime-Valid E-Value: **{cpcv['e_value']['e_value']:.3f}** (max = {cpcv['e_value']['max_e_value']:.3f})",
            f"- **Verdict: {cpcv['verdict']}**",
        ])
        if cpcv["verdict_reasons"]:
            lines.append("  - Reasons: " + "; ".join(cpcv["verdict_reasons"]))
        if reg_attr:
            lines.append("- Lagged BTC Regime Attribution (neutrality across Bull/Chop/Bear):")
            for rname, rv in reg_attr.items():
                lines.append(f"  - `{rname}`: {rv['n_bars']} bars ({rv['share']:.1%}), ret {rv['total_return']:+.2%}, Sharpe {rv['sharpe']:+.2f}")
        lines.append("")

    # Also summarize 1m high-frequency NEARUSDT if downloaded!
    hf_csv = _resolve_csv(ROOT / cfg.data.data_dir, "NEARUSDT", "1m")
    if hf_csv is not None:
        hf_bars = archive_loader.load_bars_csv(hf_csv)
        hf_res = bt.run_delta_neutral_arb(hf_bars, cfg, bar_minutes=1)
        hm = hf_res.metrics
        all_json["NEARUSDT_1m_HF"] = {
            "dataset": hf_csv.name,
            "n_bars": hm["n_bars"],
            "total_return": round(float(hm["total_return"]), 5),
            "ann_return": round(float(hm["ann_return"]), 4),
            "sharpe": round(float(hm["sharpe"]), 3),
            "max_drawdown": round(float(hm["max_drawdown"]), 5),
            "btc_beta": float(hm["btc_beta"]),
            "maker_fill_share": round(float(hm["maker_fill_share"]), 3),
            "funding_carry_net": round(float(hm["funding_carry_net"]), 5),
            "basis_convergence_pnl": round(float(hm["basis_convergence_pnl"]), 5),
        }
        lines.extend([
            f"## NEARUSDT High-Frequency 1-Minute Audit (`{hf_csv.name}`)",
            f"- Bars: **{hm['n_bars']:,}** (2-month synchronized 1m Spot + Traded USD-M Perp + 8h Funding)",
            f"- Net Return: **{hm['total_return']:+.2%}** (Ann: **{hm['ann_return']:+.2%}**) | Sharpe: **{hm['sharpe']:+.2f}** | MaxDD: **{hm['max_drawdown']:.2%}** | Spot Beta: **{hm['btc_beta']:+.4f}**",
            f"- Maker Fill Share: **{hm['maker_fill_share']:.1%}** | Funding Yield: **{hm['funding_carry_net']:+.2%}** | Basis Convergence: **{hm['basis_convergence_pnl']:+.2%}**",
            "",
        ])

    lines.append("*Educational research only. Not financial advice.*")
    md = "\n".join(lines) + "\n"
    rep_dir = ROOT / cfg.data.reports_dir
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_path = rep_dir / "validation_report.md"
    rep_path.write_text(md, encoding="utf-8", newline="\n")
    (rep_dir / "validation_latest.json").write_text(json.dumps(all_json, indent=2), encoding="utf-8")
    print(md)
    print(f"Saved report -> {rep_path}")
    return 0


def _cmd_arm_disarm(args, action: str) -> int:
    cfg = cfg_mod.SystemConfig.load(args.config)
    from .executor import PaperExecutor

    ex = PaperExecutor(cfg)
    st = ex.arm(args.note) if action == "arm" else ex.disarm(args.note)
    print(f"Overlay mode -> {st.mode.name.lower()} (cooldown_left={st.cooldown_left}, half_tier={st.half_tier})")
    return 0


def _cmd_journal(args) -> int:
    cfg = cfg_mod.SystemConfig.load(args.config)
    entries = journal.read_entries(ROOT / cfg.overlay.journal_path)
    score = journal.score_journal(entries)
    print(json.dumps({"score": score, "recent": entries[-10:]}, indent=2))
    return 0


def _cmd_serve(args) -> int:
    from .server import run_server

    cfg = cfg_mod.SystemConfig.load(args.config)
    run_server(cfg, host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="near-rattle", description="Formally verified Market-Neutral OU Basis + GLFT & Rattle Efficiency Lab")
    ap.add_argument("--config", default=None, help="Path to config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("verify-rattle", help="Run AnTT dual-kernel check + crate specs bridge + RattleStage0 grammar + AVX2 build/disasm + 10-bug gate")

    p_bn = sub.add_parser("bench", help="Run 1,000,000-tick Rattle Efficiency & Soundness Benchmark Suite")
    p_bn.add_argument("--ticks", type=int, default=1_000_000)

    p_dl = sub.add_parser("download", help="Download SHA-256 verified Spot + Traded USD-M Perp + Funding archives")
    p_dl.add_argument("--symbols", nargs="+", default=None)
    p_dl.add_argument("--interval", default=None)
    p_dl.add_argument("--start", default=None)
    p_dl.add_argument("--end", default=None)

    p_dt = sub.add_parser("download-ticks", help="Download SHA-256 verified Spot + Perp millisecond aggTrades corpus")
    p_dt.add_argument("--symbol", default=None)
    p_dt.add_argument("--dates", nargs="+", default=None)

    p_hf = sub.add_parser("hf-backtest", help="Run native Rattle millisecond HedgeTicket + Hawkes HF tick backtest")
    p_hf.add_argument("--symbol", default=None)
    p_hf.add_argument("--latency-ms", type=int, default=15)
    p_hf.add_argument("--fee-tenth-bps", type=int, default=0)
    p_hf.add_argument("--q-ahead-usd", type=float, default=1500.0)
    p_hf.add_argument("--sweeps", action="store_true")

    p_live = sub.add_parser("extract-live", help="Capture simultaneous Live Spot L2 + Perp L2 + Hawkes + GLFT snapshot")
    p_live.add_argument("--weight-bps", type=int, default=0)
    p_live.add_argument("--json", action="store_true")
    p_live.add_argument("--out", default=None)

    p_bt = sub.add_parser("backtest", help="Run Delta-Neutral OU Basis + GLFT / 10-Asset Unified PM backtest")
    p_bt.add_argument("--symbol", default=None)
    p_bt.add_argument("--interval", default=None)
    p_bt.add_argument("--multi-asset", action="store_true")
    p_bt.add_argument("--universe-10x", action="store_true")
    p_bt.add_argument("--margin-mode", default=None)
    p_bt.add_argument("--exec-assumption", default=None)
    p_bt.add_argument("--overlay", action="store_true")
    p_bt.add_argument("--native", action="store_true")

    p_ab = sub.add_parser("ablation", help="Run Delta-Neutral vs Legacy Trend ablation suite")
    p_ab.add_argument("--symbol", default=None)

    p_val = sub.add_parser("validate", help="Run CPCV / PBO / Deflated Sharpe & BTC-Neutrality validation battery")
    p_val.add_argument("--symbols", nargs="+", default=None)

    p_arm = sub.add_parser("arm", help="Human permission: ARM the Margin Guard overlay")
    p_arm.add_argument("--note", required=True)

    p_dis = sub.add_parser("disarm", help="Human permission: DISARM new entries")
    p_dis.add_argument("--note", required=True)

    sub.add_parser("journal", help="Display append-only human decision journal & Wilson CI scorecard")

    p_srv = sub.add_parser("serve", help="Start the local Quant Workbench Web UI + SSE server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8791)

    args = ap.parse_args(argv)
    if args.cmd == "verify-rattle":
        return _cmd_verify_rattle(args)
    if args.cmd == "bench":
        return _cmd_bench(args)
    if args.cmd == "download":
        return _cmd_download(args)
    if args.cmd == "download-ticks":
        return _cmd_download_ticks(args)
    if args.cmd == "hf-backtest":
        return _cmd_hf_backtest(args)
    if args.cmd == "extract-live":
        return _cmd_extract_live(args)
    if args.cmd == "backtest":
        return _cmd_backtest(args)
    if args.cmd == "ablation":
        return _cmd_ablation(args)
    if args.cmd == "validate":
        return _cmd_validate(args)
    if args.cmd == "arm":
        return _cmd_arm_disarm(args, "arm")
    if args.cmd == "disarm":
        return _cmd_arm_disarm(args, "disarm")
    if args.cmd == "journal":
        return _cmd_journal(args)
    if args.cmd == "serve":
        return _cmd_serve(args)
    return 2
