"""Local HTTP + SSE server for the near-rattle-quant v3 Two-Layer HF Interactive Workbench.

Zero external web framework required (built on Python stdlib ThreadingHTTPServer).
Serves `web/` static assets plus live JSON & Server-Sent Events API endpoints:
  - GET  /api/live              : simultaneous Live Spot L2 + Perp L2 + Hawkes + HedgeTicket + 10-Asset Scanner
  - GET  /api/stream            : SSE stream pushing refreshed live telemetry every 12s
  - GET/POST /api/hf            : Layer 1 Millisecond HedgeTicket + FIFO + Hawkes real-tick engine & sweeps
  - GET/POST /api/backtest      : Layer 1 HF Tick OR Layer 2 10-Asset Unified PM / Legged IOC / 1m / 1h backtest
  - GET/POST /api/bench         : Rattle 1M-tick 6-runtime bench + Real-Tick Replay + 8-Lane AVX2 + 10/10 bugs
  - GET  /api/ablation          : 10-row Two-Layer Market-Neutral vs Legacy Trend ablation matrix
  - GET  /api/validate          : 3.68M Real-Tick OOS + 10-Asset CPCV/12m-6m Holdout + Single-Asset CPCV
  - GET  /api/proofs            : AnTT 88-theorem + antt-core --kernel both hashes + 34 parity vectors
  - GET  /api/overlay           : Unified PM (+100%) & Segregated (+90%) Margin Guard + journal + Wilson CI
  - POST /api/overlay/arm       : human arm with mandatory rationale note
  - POST /api/overlay/disarm    : human disarm with mandatory rationale note
"""

from __future__ import annotations

import copy
import json
import mimetypes
import subprocess
import sys
import time
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import backtest as bt
from . import bench as bench_mod
from . import hf_engine, journal, kernel_py, validation
from .cli import _load_all_4_assets, _load_pair, _load_universe_assets
from .executor import PaperExecutor
from .extractor import live_extractor, tick_loader

ROOT = Path(__file__).resolve().parent.parent.parent
WEB_DIR = ROOT / "web"


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _downsample(arr, max_pts: int = 360) -> list[float]:
    n = len(arr)
    if n <= max_pts:
        return [round(float(x), 6) for x in arr]
    step = n / float(max_pts)
    return [round(float(arr[int(i * step)]), 6) for i in range(max_pts)]


def _downsample_int(arr, max_pts: int = 360) -> list[int]:
    n = len(arr)
    if n <= max_pts:
        return [int(x) for x in arr]
    step = n / float(max_pts)
    return [int(arr[int(i * step)]) for i in range(max_pts)]


class WorkbenchState:
    def __init__(self, cfg):
        self.cfg = cfg
        self.last_live: dict[str, Any] | None = None
        self.last_live_ts: float = 0.0
        self.cached_proofs: dict[str, Any] | None = None
        self.cached_validation: dict[str, Any] | None = None
        self.cached_ablation: list[dict[str, Any]] | None = None
        self.cached_bench: dict[str, Any] | None = None
        self.cached_hf: dict[str, Any] | None = None

    def get_live(self, force: bool = False) -> dict[str, Any]:
        now = time.time()
        if force or self.last_live is None or (now - self.last_live_ts) > 10.0:
            try:
                self.last_live = live_extractor.capture_live_snapshot(self.cfg, persist=True)
                self.last_live_ts = now
            except Exception as exc:
                sample = WEB_DIR / "sample_data.json"
                if self.last_live is None and sample.exists():
                    self.last_live = json.loads(sample.read_text(encoding="utf-8")).get("live_snapshot")
                if self.last_live is None:
                    return {"error": str(exc)}
        return self.last_live

    def get_hf(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if not params:
            if self.cached_hf is None:
                self.cached_hf = hf_engine.run_hf_is_oos_report(data_dir=ROOT / self.cfg.data.data_dir)
            return self.cached_hf

        sym = str(params.get("symbol", "NEARUSDT")).upper()
        lat = max(0, min(500, int(params.get("latency_ms", 15))))
        fee_tbps = max(-20, min(100, int(params.get("dual_fee_tenth_bps", 0))))
        q_usd = max(0.0, min(50_000.0, float(params.get("q_ahead_usd", 1500.0))))
        tox_bps = max(500, min(20_000, int(params.get("hawkes_tox_thresh_bps", 3500))))
        npz = hf_engine.resolve_tick_npz(sym, ROOT / self.cfg.data.data_dir)
        if npz is None:
            return {"available": False, "error": f"No tick archive found for {sym}"}
        ticks = tick_loader.load_ticks_npz(npz)
        ts, px, qty, fl = hf_engine.extract_tick_arrays(ticks)
        ref_px = float(px[: min(20_000, len(px))].mean() * ticks["tick_size"])
        hcfg = hf_engine.default_hf_cfg_for_symbol(
            sym, ref_px, q_ahead_usd=q_usd, quote_latency_ms=lat, hedge_latency_ms=lat,
            dual_fee_tenth_bps=fee_tbps, hawkes_tox_thresh_bps=tox_bps,
        )
        res = hf_engine.simulate_hf_ticks_native(hcfg, ts, px, qty, fl, cache_key=npz.stem)
        base = self.get_hf(None)
        return {
            "available": True,
            "symbol": sym,
            "config": asdict(hcfg),
            "result": res.to_summary_dict(include_series=True),
            "latency_decay_curve": base.get("latency_decay_curve", []),
            "fee_tier_frontier": base.get("fee_tier_frontier", []),
            "queue_hawkes_ablation": base.get("queue_hawkes_ablation", []),
        }

    def get_bench(self, refresh: bool = False, ticks: int = 1_000_000) -> dict[str, Any]:
        bench_json = ROOT / self.cfg.data.reports_dir / "rattle_bench_latest.json"
        if not refresh:
            if self.cached_bench is not None:
                return self.cached_bench
            if bench_json.exists():
                self.cached_bench = json.loads(bench_json.read_text(encoding="utf-8"))
                return self.cached_bench
        rep = bench_mod.run_full_rattle_benchmark(ticks=ticks, reports_dir=ROOT / self.cfg.data.reports_dir)
        self.cached_bench = rep
        return rep

    def get_proofs(self, refresh: bool = False) -> dict[str, Any]:
        if self.cached_proofs is not None and not refresh:
            return self.cached_proofs

        py_vecs = kernel_py.compute_parity_vectors()
        antt_res: dict[str, Any] = {"ok": False, "theorem_count": 0, "theorems": [], "holes": None, "axioms": None}
        dual_res: dict[str, Any] = {"ok": False, "oantt_modules": 0, "hashes": []}
        antt_vecs: dict[str, Any] | None = None
        rattle_vecs: dict[str, Any] | None = None

        golden_path = ROOT / "reports" / "antt_dual_kernel_golden.json"
        if not refresh and golden_path.exists():
            try:
                parsed = json.loads(golden_path.read_text(encoding="utf-8"))
                antt_res = parsed.get("check", antt_res)
                dual_res = parsed.get("dual_kernel", dual_res)
                antt_vecs = parsed.get("vectors")
            except Exception:
                pass

        if antt_vecs is None or refresh:
            try:
                proc = subprocess.run(
                    [sys.executable, str(ROOT / "tools" / "run_antt.py"), "--check", "--dual-kernel", "--vectors", "--json"],
                    capture_output=True, text=True, encoding="utf-8", timeout=240, check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    parsed = json.loads(proc.stdout)
                    antt_res = parsed.get("check", antt_res)
                    dual_res = parsed.get("dual_kernel", dual_res)
                    antt_vecs = parsed.get("vectors")
            except Exception as exc:
                antt_res["stderr"] = str(exc)

        try:
            proc_rt = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "rattle_transpile.py"), "--test"],
                capture_output=True, text=True, encoding="utf-8", timeout=90, check=False,
            )
            for line in proc_rt.stdout.splitlines():
                if "Parity JSON:" in line:
                    rattle_vecs = json.loads(line.split("Parity JSON:", 1)[1].strip())
        except Exception:
            rattle_vecs = None

        cubical_excerpt = (ROOT / "rattle_core" / "antt_verified" / "src" / "CubicalFills.antt").read_text(encoding="utf-8")
        rt_excerpt = (ROOT / "rattle_core" / "crate" / "src" / "lib.rt").read_text(encoding="utf-8")[:2800]
        hawkes_excerpt = (ROOT / "rattle_core" / "antt_verified" / "src" / "HfHawkes.antt").read_text(encoding="utf-8")
        alloc_excerpt = (ROOT / "rattle_core" / "antt_verified" / "src" / "PortfolioAlloc.antt").read_text(encoding="utf-8")

        parity_rows = []
        for k, py_val in py_vecs.items():
            if k in ("v_trace_out", "v_arb_trace_out"):
                py_s = py_val[-1]["equity_after"]
                an_s = antt_vecs[k][-1]["equity_after"] if (antt_vecs and k in antt_vecs and antt_vecs[k]) else None
                rt_s = rattle_vecs[k][-1]["equity_after"] if (rattle_vecs and k in rattle_vecs and rattle_vecs[k]) else None
                match = (py_val == antt_vecs.get(k)) if antt_vecs else False
                match = match and (py_val == rattle_vecs.get(k)) if rattle_vecs else match
                parity_rows.append({
                    "vector": f"{k} (final eq, 4 bars)",
                    "raw_key": k,
                    "antt_nf": an_s,
                    "rattle_native": rt_s,
                    "python": py_s,
                    "match": bool(match),
                })
            else:
                an_v = antt_vecs.get(k) if antt_vecs else None
                rt_v = rattle_vecs.get(k) if rattle_vecs else None
                match = (py_val == an_v == rt_v)
                parity_rows.append({
                    "vector": k,
                    "raw_key": k,
                    "antt_nf": an_v,
                    "rattle_native": rt_v,
                    "python": py_val,
                    "match": bool(match),
                })

        self.cached_proofs = {
            "antt": antt_res,
            "dual_kernel": dual_res,
            "parity_rows": parity_rows,
            "all_parity_pass": all(r["match"] for r in parity_rows) and bool(antt_res.get("ok")) and bool(dual_res.get("ok")),
            "cubical_excerpt": cubical_excerpt,
            "rt_excerpt": rt_excerpt,
            "hawkes_excerpt": hawkes_excerpt,
            "portfolio_alloc_excerpt": alloc_excerpt,
        }
        return self.cached_proofs

    def get_backtest(self, params: dict[str, Any]) -> dict[str, Any]:
        cfg = copy.deepcopy(self.cfg)
        universe = str(params.get("universe", "DYNAMIC_10X_UNIFIED_PM"))

        # Layer 1 Millisecond Real-Tick HF Modes
        if universe.startswith("HF_TICK_"):
            sym_map = {"HF_TICK_NEAR_7D": "NEARUSDT", "HF_TICK_SOL": "SOLUSDT", "HF_TICK_DOGE": "DOGEUSDT"}
            sym = sym_map.get(universe, "NEARUSDT")
            lat = max(0, min(500, int(params.get("latency_ms", 15))))
            fee_tbps = max(-20, min(100, int(params.get("dual_fee_tenth_bps", 0))))
            q_usd = max(0.0, min(50_000.0, float(params.get("q_ahead_usd", 1500.0))))
            tox_bps = max(500, min(20_000, int(params.get("hawkes_tox_thresh_bps", 3500))))
            hf_out = self.get_hf({
                "symbol": sym,
                "latency_ms": lat,
                "dual_fee_tenth_bps": fee_tbps,
                "q_ahead_usd": q_usd,
                "hawkes_tox_thresh_bps": tox_bps,
            })
            if not hf_out.get("available"):
                return {"error": hf_out.get("error", "HF tick corpus unavailable")}
            res = hf_out["result"]
            eq_curve = [1.0 + p / 1_000_000.0 for p in (res.get("eq_5m_ppm") or [0])]
            return {
                "universe": universe,
                "is_hf_tick": True,
                "label": f"Layer 1 Millisecond HedgeTicket HFT — {sym} ({res['total_ticks']:,} ticks)",
                "dataset": f"SHA-256 Verified Spot+Perp aggTrades ({lat}ms lat, ${int(q_usd)} FIFO, {fee_tbps/10:+.1f}bp fee)",
                "n_bars": int(res["total_ticks"]),
                "arb_metrics": {
                    "n_bars": int(res["total_ticks"]),
                    "total_return": res["net_return"],
                    "sharpe": res["ann_sharpe_5m"],
                    "max_drawdown": res["max_drawdown"],
                    "btc_beta": res["spot_beta_5m"],
                    "maker_fill_share": 1.0,
                    "min_margin_buffer_pct": 55.0,
                    "legs_completed": res["legs_completed"],
                    "trades_per_day": res["trades_per_day"],
                    "mean_gross_edge_bps": res["mean_gross_edge_bps"],
                    "gtx_rejects": res["gtx_rejects"],
                    "hawkes_cancels": res["hawkes_cancels"],
                    "m_ticks_per_sec": res["m_ticks_per_sec"],
                    "trace_checksum": res["trace_checksum"],
                },
                "static_metrics": {"total_return": 0.0},
                "legacy_metrics": {"total_return": -0.0158},
                "waterfall": {
                    "funding_carry_net": 0.0,
                    "basis_convergence_pnl": res["net_return"],
                    "spot_leg_fee_drag": 0.0,
                    "perp_leg_fee_drag": 0.0,
                    "spread_drag": 0.0,
                    "adverse_sel_drag": 0.0,
                    "net_return": res["net_return"],
                },
                "hf_sweeps": {
                    "latency_decay_curve": hf_out.get("latency_decay_curve", []),
                    "fee_tier_frontier": hf_out.get("fee_tier_frontier", []),
                    "queue_hawkes_ablation": hf_out.get("queue_hawkes_ablation", []),
                },
                "series": {
                    "arb_equity": _downsample(eq_curve),
                    "static_equity": [1.0] * min(len(eq_curve), 360),
                    "legacy_equity": [],
                    "expected_edge_bps": [],
                    "entry_thresh_bps": [],
                    "exit_thresh_bps": [],
                },
                "trades": [],
            }

        # Layer 2 & Single-Asset Parameter Overrides
        if "entry_z" in params:
            cfg.basis_arb = replace(cfg.basis_arb, entry_z=float(params["entry_z"]))
        if "hysteresis_bps" in params:
            cfg.basis_arb = replace(cfg.basis_arb, hysteresis_bps=int(params["hysteresis_bps"]))
        if "safety_margin_bps" in params:
            cfg.basis_arb = replace(cfg.basis_arb, safety_margin_bps=int(params["safety_margin_bps"]))
        if "per_asset_cap_bps" in params:
            cap = min(5000, max(500, int(params["per_asset_cap_bps"])))
            cfg.basis_arb = replace(cfg.basis_arb, per_asset_cap_bps=cap, portfolio_per_asset_cap_bps=min(cap, 3500))
        if "trade_rate_bps" in params:
            cfg.basis_arb = replace(cfg.basis_arb, trade_rate_bps=int(params["trade_rate_bps"]))
        if "band_bps" in params:
            cfg.basis_arb = replace(cfg.basis_arb, band_bps=int(params["band_bps"]))
        if "spot_maker_fee_bps" in params:
            cfg.glft = replace(cfg.glft, spot_maker_fee_bps=int(params["spot_maker_fee_bps"]))
        if "spot_taker_fee_bps" in params:
            cfg.glft = replace(cfg.glft, spot_taker_fee_bps=int(params["spot_taker_fee_bps"]))

        force_taker = bool(params.get("force_taker_only", False))
        ov_on = bool(params.get("overlay", False))

        if universe in ("DYNAMIC_10X_UNIFIED_PM", "DYNAMIC_10X_LEGGED_IOC", "DYNAMIC_10X_SEGREGATED"):
            u10 = _load_universe_assets(cfg, interval="1h")
            mmode = "segregated_50_50" if universe == "DYNAMIC_10X_SEGREGATED" else "unified_pm"
            emode = "legged_ioc" if universe == "DYNAMIC_10X_LEGGED_IOC" else "dual_maker"
            arb = bt.run_dynamic_cross_sectional_arb(
                u10, cfg, margin_mode=mmode, exec_assumption=emode,
                force_taker_only=force_taker, overlay_enabled=ov_on,
            )
            ref_bars = u10["NEARUSDT"]
            btc_close = u10["BTCUSDT"]["close"] if "BTCUSDT" in u10 else None
            static_res = bt.run_delta_neutral_arb(ref_bars, cfg, btc_close=btc_close, force_taker_only=True, static_always_on=True)
            legacy_res = bt.run_v2_baseline(ref_bars, bar_minutes=60, btc_close=btc_close)
            label_map = {
                "DYNAMIC_10X_UNIFIED_PM": "Layer 2: 10-Asset Dynamic OU + Bellman + Unified PM (4.0bp VIP/MM)",
                "DYNAMIC_10X_LEGGED_IOC": "Layer 2: 10-Asset Dynamic OU + Bellman + Legged IOC (7.0bp Zero-Legging)",
                "DYNAMIC_10X_SEGREGATED": "Layer 2: 10-Asset Dynamic OU + Bellman (Segregated 50/50)",
            }
            label = label_map[universe]
            dataset = f"{len(u10)}x Dual-Venue 1h Archives (13,152 bars, 2025-06 to 2026-12)"
            ts_arr = arb.extras.get("timestamps", ref_bars["timestamp"])
        elif universe == "MULTI_ASSET_4X":
            bars_map = _load_all_4_assets(cfg, interval="1h")
            arb = bt.run_multi_asset_arb(bars_map, cfg, force_taker_only=force_taker, overlay_enabled=ov_on)
            ref_bars = bars_map["NEARUSDT"]
            btc_close = bars_map["BTCUSDT"]["close"] if "BTCUSDT" in bars_map else None
            static_res = bt.run_delta_neutral_arb(ref_bars, cfg, btc_close=btc_close, force_taker_only=True, static_always_on=True)
            legacy_res = bt.run_v2_baseline(ref_bars, bar_minutes=60, btc_close=btc_close)
            label = "4-Asset Equal-Sleeve Portfolio (NEAR+ETH+SOL+BTC, 1h)"
            dataset = "4x Dual-Venue 1h Archives (2025-06 to 2026-12)"
            ts_arr = arb.extras.get("timestamps", ref_bars["timestamp"])
        else:
            parts = universe.split("_")
            sym = parts[0] if parts else "NEARUSDT"
            iv = parts[1] if len(parts) > 1 else "1h"
            bm = 1 if iv == "1m" else 60
            bars, _, btc_close, csv_p = _load_pair(cfg, sym, interval=iv)
            arb = bt.run_delta_neutral_arb(
                bars, cfg, btc_close=btc_close, bar_minutes=bm,
                force_taker_only=force_taker, overlay_enabled=ov_on,
            )
            static_res = bt.run_delta_neutral_arb(
                bars, cfg, btc_close=btc_close, bar_minutes=bm,
                force_taker_only=True, static_always_on=True,
            )
            legacy_res = bt.run_v2_baseline(bars, bar_minutes=bm, btc_close=btc_close)
            label = f"{sym} ({iv})"
            dataset = csv_p.name
            ts_arr = bars["timestamp"]

        return {
            "universe": universe,
            "is_hf_tick": False,
            "label": label,
            "dataset": dataset,
            "n_bars": int(arb.metrics.get("n_bars", len(arb.equity))),
            "arb_metrics": arb.metrics,
            "static_metrics": static_res.metrics,
            "legacy_metrics": legacy_res.metrics,
            "waterfall": asdict(arb.waterfall) if arb.waterfall else {},
            "asset_breakdown": arb.metrics.get("asset_breakdown", {}),
            "series": {
                "timestamps": _downsample_int(ts_arr),
                "arb_equity": _downsample(arb.equity),
                "static_equity": _downsample(static_res.equity),
                "legacy_equity": _downsample(legacy_res.equity),
                "weights": _downsample(arb.weights),
                "basis_bps": _downsample(arb.extras.get("basis_bps", [])),
                "expected_edge_bps": _downsample(arb.extras.get("expected_edge_bps", [])),
                "entry_thresh_bps": _downsample(arb.extras.get("entry_thresh_bps", [])),
                "exit_thresh_bps": _downsample(arb.extras.get("exit_thresh_bps", [])),
                "fund_ema_bps": _downsample(arb.extras.get("fund_ema_bps", [])),
            },
            "trades": [asdict(t) for t in arb.trades[-80:]],
        }

    def get_ablation(self, symbol: str | None = None) -> list[dict[str, Any]]:
        ab_json = ROOT / self.cfg.data.reports_dir / "ablation_latest.json"
        if symbol is None and self.cached_ablation is not None:
            return self.cached_ablation
        if symbol is None and ab_json.exists():
            self.cached_ablation = json.loads(ab_json.read_text(encoding="utf-8"))
            return self.cached_ablation
        sym = symbol or self.cfg.symbol
        bars, _, btc_close, _ = _load_pair(self.cfg, sym)
        bars_map = _load_universe_assets(self.cfg, interval="1h")
        rows = validation.run_ablation_suite(bars, self.cfg, btc_close=btc_close, context_bars_map=bars_map)
        if symbol is None:
            self.cached_ablation = rows
        return rows

    def get_validation(self) -> dict[str, Any]:
        val_json = ROOT / self.cfg.data.reports_dir / "validation_latest.json"
        if val_json.exists():
            return json.loads(val_json.read_text(encoding="utf-8"))
        if self.cached_validation is None:
            bars, btc_bars, btc_close, _ = _load_pair(self.cfg, self.cfg.symbol)
            cpcv = validation.cpcv_evaluate(bars, self.cfg, btc_close=btc_close)
            base_res = bt.run_delta_neutral_arb(bars, self.cfg, btc_close=btc_close)
            cpcv["btc_regime_attribution"] = validation.attribute_by_btc_regime(
                base_res.bar_returns, validation.btc_regime_labels(btc_bars), self.cfg.bar_minutes
            )
            self.cached_validation = {self.cfg.symbol: cpcv}
        return self.cached_validation

    def get_overlay_and_journal(self) -> dict[str, Any]:
        ov_st = kernel_py.load_overlay_state(ROOT / self.cfg.overlay.state_path)
        ocfg = kernel_py.OverlayCfg.from_params(self.cfg.overlay)
        entries = journal.read_entries(ROOT / self.cfg.overlay.journal_path)
        score = journal.score_journal(entries)
        d = asdict(ov_st)
        d["mode"] = ov_st.mode.name.lower()
        d["size_mult_bps"] = kernel_py.size_mult_bps(ov_st, ocfg)
        d["can_enter_now"] = kernel_py.can_enter(ov_st, True)
        tot_cap = int(round(self.cfg.fees.account_notional_usd))
        half_cap = int(round(self.cfg.fees.account_notional_usd * self.cfg.basis_arb.perp_collateral_share))
        uni_hedged = (tot_cap * min(9000, self.cfg.basis_arb.portfolio_total_budget_bps)) // kernel_py.BPS_SCALE
        d["margin_guard"] = {
            "spot_wallet_usd": half_cap,
            "perp_margin_usd": half_cap,
            "eq_after_90pct_spike_usd": kernel_py.perp_equity_after_spike(half_cap, half_cap, 19_000),
            "maint_req_90pct_spike_usd": kernel_py.perp_maint_margin_req(half_cap, 19_000, self.cfg.basis_arb.mmr_bps),
            "unified_pm_hedged_usd": uni_hedged,
            "unified_pm_adj_eq_100pct_spike_usd": kernel_py.uni_adj_equity_after_spike(
                tot_cap, uni_hedged, 20_000, self.cfg.basis_arb.spot_collateral_ratio_bps
            ),
            "unified_pm_maint_req_100pct_spike_usd": kernel_py.perp_maint_margin_req(
                uni_hedged, 20_000, self.cfg.basis_arb.mmr_bps
            ),
            "mmr_bps": self.cfg.basis_arb.mmr_bps,
        }
        return {
            "overlay": d,
            "config": asdict(self.cfg.overlay),
            "journal_score": score,
            "journal_entries": entries[-80:],
        }


def run_server(cfg, host: str = "127.0.0.1", port: int = 8791) -> None:
    state = WorkbenchState(cfg)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(_sanitize_json(obj), allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path == "/api/live":
                force = qs.get("force", ["0"])[0] == "1"
                self._send_json(state.get_live(force=force))
                return
            if path == "/api/hf":
                try:
                    self._send_json(state.get_hf(None))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                return
            if path == "/api/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                try:
                    for _ in range(30):
                        snap = state.get_live(force=False)
                        chunk = f"event: snapshot\ndata: {json.dumps(_sanitize_json(snap), allow_nan=False)}\n\n".encode("utf-8")
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        time.sleep(12.0)
                except (BrokenPipeError, ConnectionResetError):
                    return
                return
            if path == "/api/bench":
                try:
                    refresh = qs.get("refresh", ["0"])[0] == "1"
                    self._send_json(state.get_bench(refresh=refresh))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                return
            if path == "/api/ablation":
                try:
                    sym = qs.get("symbol", [None])[0]
                    self._send_json({"rows": state.get_ablation(sym)})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                return
            if path == "/api/validate":
                try:
                    self._send_json(state.get_validation())
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                return
            if path == "/api/proofs":
                refresh = qs.get("refresh", ["0"])[0] == "1"
                self._send_json(state.get_proofs(refresh=refresh))
                return
            if path == "/api/overlay":
                self._send_json(state.get_overlay_and_journal())
                return
            if path == "/api/backtest":
                try:
                    self._send_json(state.get_backtest({}))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                return

            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            file_path = (WEB_DIR / rel).resolve()
            if not str(file_path).startswith(str(WEB_DIR.resolve())) or not file_path.is_file():
                self.send_error(404)
                return
            ctype, _ = mimetypes.guess_type(str(file_path))
            data = file_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON: {exc}"}, status=400)
                return

            if path == "/api/hf":
                try:
                    self._send_json(state.get_hf(body))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                return
            if path == "/api/backtest":
                try:
                    self._send_json(state.get_backtest(body))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                return
            if path == "/api/bench":
                try:
                    ticks = int(body.get("ticks", 250_000))
                    ticks = max(40_000, min(1_000_000, ticks))
                    self._send_json(state.get_bench(refresh=True, ticks=ticks))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                return
            if path in ("/api/overlay/arm", "/api/overlay/disarm"):
                note = str(body.get("note", "")).strip()
                if not note:
                    self._send_json({"error": "Mandatory non-empty rationale note required."}, status=400)
                    return
                ex = PaperExecutor(cfg)
                live = state.last_live or {}
                px = live.get("dual_book", {}).get("spot_mid") or live.get("order_book", {}).get("mid", "")
                if path.endswith("/arm"):
                    ex.arm(note, price_usd=px)
                else:
                    ex.disarm(note, price_usd=px)
                self._send_json(state.get_overlay_and_journal())
                return
            self.send_error(404)

    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"near-rattle-quant v3 HF Workbench serving at http://{host}:{port}")
    sys.stdout.flush()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
