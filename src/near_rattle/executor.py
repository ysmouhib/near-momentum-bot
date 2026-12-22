"""Fail-closed paper / dry-run live executor sharing the exact verified Rattle kernel.

What you backtest is what you run:
  - Evaluates the Trend Rider 3-state kill-switch overlay BEFORE any order decision.
  - Any exception during overlay evaluation fails closed (blocks entries).
  - Rounds order quantities down via verified `kernel_py.round_qty_floor`.
  - Persists overlay state atomically (`tmp + os.replace`) and journals every transition.
"""

from __future__ import annotations

import datetime as dt
import logging
from decimal import Decimal
from typing import Any

from . import journal, kernel_py
from .extractor import live_extractor

logger = logging.getLogger(__name__)


def round_qty_decimal(qty: float, step_size: float) -> float:
    """Exact LOT_SIZE floor rounding using fixed-point integer kernel + Decimal."""
    if step_size <= 0 or qty <= 0:
        return 0.0
    scale = Decimal("100000000")
    q_int = int(Decimal(str(qty)) * scale)
    s_int = int(Decimal(str(step_size)) * scale)
    if s_int <= 0:
        return qty
    floored = kernel_py.round_qty_floor(q_int, s_int)
    return float(Decimal(floored) / scale)


class PaperExecutor:
    """Offline/live-telemetry paper executor bound to the verified Rattle overlay."""

    def __init__(self, cfg, initial_equity_usd: float | None = None):
        self.cfg = cfg
        self.equity_usd = float(initial_equity_usd or cfg.fees.account_notional_usd)
        self.current_weight_bps = 0
        self.ocfg = kernel_py.OverlayCfg.from_params(cfg.overlay)
        self.ov_state = kernel_py.load_overlay_state(cfg.overlay.state_path)

    def arm(self, note: str, price_usd: float | str = "") -> kernel_py.OverlaySt:
        self.ov_state = kernel_py.overlay_arm(self.ov_state, self.ocfg)
        kernel_py.save_overlay_state(self.ov_state, self.cfg.overlay.state_path)
        journal.append_entry(
            self.cfg.overlay.journal_path,
            event="arm",
            mode_after=self.ov_state.mode.name.lower(),
            note=note,
            equity_usd=round(self.equity_usd, 2),
            price_usd=price_usd,
            hwm_usd=round(self.ov_state.hwm / kernel_py.EQ_SCALE * self.cfg.fees.account_notional_usd, 2),
        )
        return self.ov_state

    def disarm(self, note: str, price_usd: float | str = "") -> kernel_py.OverlaySt:
        self.ov_state = kernel_py.overlay_disarm(self.ov_state)
        kernel_py.save_overlay_state(self.ov_state, self.cfg.overlay.state_path)
        journal.append_entry(
            self.cfg.overlay.journal_path,
            event="disarm",
            mode_after=self.ov_state.mode.name.lower(),
            note=note,
            equity_usd=round(self.equity_usd, 2),
            price_usd=price_usd,
            hwm_usd=round(self.ov_state.hwm / kernel_py.EQ_SCALE * self.cfg.fees.account_notional_usd, 2),
        )
        return self.ov_state

    def step_cycle(self, snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
        snap = snapshot or live_extractor.capture_live_snapshot(
            self.cfg, current_weight_bps=self.current_weight_bps, persist=True
        )
        day_id = int(dt.datetime.now(dt.timezone.utc).timestamp() // 86400)
        eq_scaled = int(round((self.equity_usd / max(1.0, self.cfg.fees.account_notional_usd)) * kernel_py.EQ_SCALE))

        try:
            prev_mode = self.ov_state.mode
            self.ov_state = kernel_py.overlay_evaluate(self.ov_state, self.ocfg, eq_scaled, day_id)
            kernel_py.save_overlay_state(self.ov_state, self.cfg.overlay.state_path)
            if self.ov_state.mode == kernel_py.Mode.STOPPED and prev_mode != kernel_py.Mode.STOPPED:
                journal.append_entry(
                    self.cfg.overlay.journal_path,
                    event="auto_full_stop",
                    mode_after="stopped",
                    note="Kill-switch -10% drawdown breached; flattened & locked pending human re-arm",
                    equity_usd=round(self.equity_usd, 2),
                    price_usd=snap["order_book"].get("mid", 0.0),
                )
        except Exception:
            logger.exception("Overlay evaluation error — failing closed")
            return {"status": "fail_closed", "weight_bps": self.current_weight_bps}

        dec = snap["rattle_decision"]
        flatten = kernel_py.should_flatten(self.ov_state)
        allow_inc = kernel_py.can_enter(self.ov_state, True)
        mult = kernel_py.size_mult_bps(self.ov_state, self.ocfg)
        scaled_aim = (dec["aim_weight_bps"] * mult) // kernel_py.BPS_SCALE
        max_w = min(self.cfg.gp_execution.max_weight_bps, self.cfg.overlay.max_exposure_bps)
        raw_next = kernel_py.gp_next_weight_bps(
            self.current_weight_bps, scaled_aim, dec["band_bps"], self.cfg.gp_execution.trade_rate_bps, max_w
        )
        if flatten:
            target_w = 0
        elif allow_inc or raw_next <= self.current_weight_bps:
            target_w = raw_next
        else:
            target_w = self.current_weight_bps

        prev_w = self.current_weight_bps
        self.current_weight_bps = target_w
        if prev_w > 0 and target_w == 0:
            self.ov_state = kernel_py.on_trade_closed(self.ov_state)
            kernel_py.save_overlay_state(self.ov_state, self.cfg.overlay.state_path)

        return {
            "status": "flattened" if flatten else ("executed" if target_w != prev_w else "hold"),
            "overlay_mode": self.ov_state.mode.name.lower(),
            "prev_weight_bps": prev_w,
            "next_weight_bps": target_w,
            "multiplier_bps": mult,
            "action": "TAKER_FLATTEN" if flatten else dec["action"],
        }
