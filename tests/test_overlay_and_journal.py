"""Unit tests for Trend Rider 3-state kill-switch overlay, persistence, and journal."""

from __future__ import annotations

import pytest

from near_rattle import journal, kernel_py


def test_overlay_kill_switch_hysteresis_and_rearm_stickiness():
    cfg = kernel_py.OverlayCfg()
    st = kernel_py.OverlaySt(mode=kernel_py.Mode.ARMED, hwm=1_000_000, day_id=1, day_start_eq=1_000_000)

    # -2.1% daily loss halts entries for day 1, clears on day 2
    st1 = kernel_py.overlay_evaluate(st, cfg, 979_000, 1)
    assert st1.halted_day is True
    assert kernel_py.can_enter(st1, True) is False
    st2 = kernel_py.overlay_evaluate(st1, cfg, 979_000, 2)
    assert st2.halted_day is False
    assert kernel_py.can_enter(st2, True) is True

    # -5.5% HWM turns half_tier ON; recovering to -4% (inside (-5%, -3%]) keeps it ON (hysteresis)
    st3 = kernel_py.overlay_evaluate(st2, cfg, 945_000, 2)
    assert st3.half_tier is True
    st4 = kernel_py.overlay_evaluate(st3, cfg, 960_000, 3)
    assert st4.half_tier is True  # still <= -3% clear boundary
    st5 = kernel_py.overlay_evaluate(st4, cfg, 975_000, 3)
    assert st5.half_tier is False  # cleared above -3%

    # -11% HWM triggers STOPPED -> stays STOPPED even if equity rockets to 2x HWM
    st6 = kernel_py.overlay_evaluate(st5, cfg, 890_000, 4)
    assert st6.mode == kernel_py.Mode.STOPPED
    assert kernel_py.should_flatten(st6) is True
    st6_bounce = kernel_py.overlay_evaluate(st6, cfg, 2_000_000, 5)
    assert st6_bounce.mode == kernel_py.Mode.STOPPED

    # Re-arm from STOPPED sticks at unchanged equity 890_000 and yields 0.5*0.5 = 25% multiplier
    st7 = kernel_py.overlay_arm(st6, cfg)
    st8 = kernel_py.overlay_evaluate(st7, cfg, 890_000, 5)
    assert st8.mode == kernel_py.Mode.ARMED
    assert st8.half_tier is True
    assert st8.cooldown_left == 3
    assert kernel_py.size_mult_bps(st8, cfg) == 2500


def test_atomic_persistence_and_journal_mandates(tmp_path):
    st_path = tmp_path / "overlay_state.json"
    j_path = tmp_path / "journal.csv"

    st = kernel_py.OverlaySt(mode=kernel_py.Mode.ARMED, hwm=1_250_000, half_tier=True, cooldown_left=2)
    kernel_py.save_overlay_state(st, st_path)
    loaded = kernel_py.load_overlay_state(st_path)
    assert loaded == st

    # Empty note must fail loudly
    with pytest.raises(ValueError):
        journal.append_entry(j_path, "arm", "armed", "   ")

    for i, pnl in enumerate([0.012, -0.005, 0.009, 0.015, -0.004]):
        journal.append_entry(j_path, "arm", "armed", f"regime call #{i}", equity_usd=25000, realized_pnl_pct=pnl)

    entries = journal.read_entries(j_path)
    assert len(entries) == 5
    sc = journal.score_journal(entries)
    assert sc["scored_decisions"] == 5
    assert sc["wins"] == 3
    # Wilson CI must not collapse to zero width on 5 calls
    assert sc["wilson_ci_95"][0] < sc["accuracy"] < sc["wilson_ci_95"][1]
