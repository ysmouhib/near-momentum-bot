"""Typed configuration loader for near-rattle-quant (v2 Market-Neutral OU Basis + GLFT).

Secrets (BINANCE_API_KEY, BINANCE_API_SECRET) are read strictly from environment
variables and never serialized into config.yaml or reports.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class BasisArbParams:
    ou_window_bars: int = 168
    fast_basis_halflife_hours: float = 3.0
    funding_ema_events: int = 6
    funding_slow_events: int = 27
    hazard_window_events: int = 45
    max_horizon_hours: float = 48.0
    entry_z: float = 0.65
    hysteresis_bps: int = 22
    exit_carry_floor_bps: int = 2
    rot_margin_bps: int = 4
    safety_margin_bps: int = 3
    min_funding_bps: float = 0.10
    hostile_funding_bps: float = -0.35
    per_asset_cap_bps: int = 4500
    total_gross_cap_bps: int = 9000
    portfolio_per_asset_cap_bps: int = 3000
    portfolio_total_budget_bps: int = 9000
    margin_mode: str = "unified_pm"
    spot_collateral_ratio_bps: int = 8000
    exec_assumption: str = "dual_maker"
    trade_rate_bps: int = 10_000
    band_bps: int = 0
    max_passive_urgency_bps: int = 6500
    perp_collateral_share: float = 0.50
    mmr_bps: int = 500
    max_spike_mult_bps: int = 19_000


@dataclass
class GlftParams:
    gamma_risk: float = 0.15
    base_half_spread_bps: int = 2
    vpin_spread_coeff_bps: int = 12
    queue_buffer_bps: float = 1.0
    spot_maker_fee_bps: int = 2
    spot_taker_fee_bps: int = 10
    perp_maker_fee_bps: int = 2
    perp_taker_fee_bps: int = 5
    miss_penalty_bps: int = 2


@dataclass
class AlphaParams:
    """Retained strictly for legacy directional trend ablation baseline comparisons."""

    yz_vol_window: int = 48
    mom_horizons: tuple[int, ...] = (12, 36, 120, 336)
    mom_horizon_weights: tuple[float, ...] = (0.15, 0.30, 0.35, 0.20)
    btc_beta_window: int = 168
    resid_horizons: tuple[int, ...] = (24, 96)
    ofi_window: int = 24
    vpin_window: int = 36
    vpin_crash_threshold: float = 0.72
    funding_window: int = 42
    crowding_z_start: float = 1.5
    w_tsmom: float = 0.45
    w_resid: float = 0.25
    w_ofi: float = 0.15
    w_funding: float = 0.15
    phi_fast: float = 0.35
    phi_med: float = 0.08
    phi_slow: float = 0.02
    er_window: int = 48
    er_center: float = 0.18
    er_slope: float = 12.0
    vr_window: int = 48
    trend_window: int = 200


@dataclass
class GpExecutionParams:
    target_ann_vol: float = 0.40
    max_weight_bps: int = 10_000
    min_weight_bps: int = 400
    cost_aversion_lambda: float = 3.5
    band_kappa: float = 1.4
    min_band_bps: int = 250
    max_band_bps: int = 2800
    trade_rate_bps: int = 5500
    max_passive_urgency_bps: int = 6500
    chandelier_atr_period: int = 14
    chandelier_trail_atr: float = 3.5
    max_hold_bars: int = 240


@dataclass
class MicrostructureFeeParams:
    maker_fee_bps: int = 2
    taker_fee_bps: int = 10
    min_half_spread_bps: int = 2
    impact_eta_bps: int = 45
    adverse_sel_coeff_bps: int = 8
    miss_penalty_bps: int = 3
    account_notional_usd: float = 25_000.0
    include_funding_carry: bool = True


@dataclass
class OverlayParams:
    enabled: bool = False
    daily_loss_halt_bps: int = 200
    hwm_half_on_bps: int = 500
    hwm_half_clear_bps: int = 300
    hwm_full_stop_bps: int = 1000
    cooldown_trades_after_arm: int = 3
    transition_mult_bps: int = 5000
    tier_mult_bps: int = 5000
    min_mult_bps: int = 2500
    per_trade_risk_bps: int = 60
    max_exposure_bps: int = 4000
    hard_max_weight_bps: int = 10_000
    state_path: str = "state/overlay_state.json"
    journal_path: str = "state/journal.csv"


@dataclass
class ValidationParams:
    n_groups: int = 6
    k_test_groups: int = 2
    purge_bars: int = 72
    embargo_bars: int = 48
    bootstrap_n: int = 2000
    bootstrap_block: int = 168
    bootstrap_seed: int = 7
    v2_prior_trials: int = 219


@dataclass
class DataParams:
    data_dir: str = "data"
    reports_dir: str = "reports"
    sqlite_path: str = "data/live_telemetry.sqlite"
    default_start: str = "2025-06-01"
    default_end: str = "2026-12-01"


@dataclass
class SystemConfig:
    symbol: str = "NEARUSDT"
    context_symbols: tuple[str, ...] = (
        "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
        "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT",
    )
    interval: str = "1h"
    bar_minutes: int = 60
    paper_trading: bool = True
    mode: str = "delta_neutral_ou_glft"
    basis_arb: BasisArbParams = field(default_factory=BasisArbParams)
    glft: GlftParams = field(default_factory=GlftParams)
    alpha: AlphaParams = field(default_factory=AlphaParams)
    gp_execution: GpExecutionParams = field(default_factory=GpExecutionParams)
    fees: MicrostructureFeeParams = field(default_factory=MicrostructureFeeParams)
    overlay: OverlayParams = field(default_factory=OverlayParams)
    validation: ValidationParams = field(default_factory=ValidationParams)
    data: DataParams = field(default_factory=DataParams)
    api_key: str = field(default="", repr=False)
    api_secret: str = field(default="", repr=False)

    @classmethod
    def load(cls, path: str | Path | None = None) -> SystemConfig:
        raw: dict[str, Any] = {}
        if path is not None:
            p = Path(path)
            if p.exists():
                raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        else:
            default_p = Path(__file__).resolve().parent.parent.parent / "config.yaml"
            if default_p.exists():
                raw = yaml.safe_load(default_p.read_text(encoding="utf-8")) or {}

        def _build(dc_cls, section: dict[str, Any] | None):
            if not section:
                return dc_cls()
            known = set(dc_cls.__dataclass_fields__)
            kwargs = {}
            for k, v in section.items():
                if k in known:
                    if isinstance(v, list):
                        kwargs[k] = tuple(v)
                    else:
                        kwargs[k] = v
            return dc_cls(**kwargs)

        ctx = raw.get("context_symbols", ["BTCUSDT", "ETHUSDT", "SOLUSDT"])
        return cls(
            symbol=str(raw.get("symbol", "NEARUSDT")),
            context_symbols=tuple(ctx),
            interval=str(raw.get("interval", "1h")),
            bar_minutes=int(raw.get("bar_minutes", 60)),
            paper_trading=bool(raw.get("paper_trading", True)),
            mode=str(raw.get("mode", "delta_neutral_ou_glft")),
            basis_arb=_build(BasisArbParams, raw.get("basis_arb")),
            glft=_build(GlftParams, raw.get("glft")),
            alpha=_build(AlphaParams, raw.get("alpha")),
            gp_execution=_build(GpExecutionParams, raw.get("gp_execution")),
            fees=_build(MicrostructureFeeParams, raw.get("fees")),
            overlay=_build(OverlayParams, raw.get("overlay")),
            validation=_build(ValidationParams, raw.get("validation")),
            data=_build(DataParams, raw.get("data")),
            api_key=os.environ.get("BINANCE_API_KEY", ""),
            api_secret=os.environ.get("BINANCE_API_SECRET", ""),
        )

    def to_safe_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("api_key", None)
        d.pop("api_secret", None)
        return d
