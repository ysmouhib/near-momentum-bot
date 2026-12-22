"""Append-only Trend Rider human regime decision journal & statistical scorecard.

Preserves near-momentum-bot v2's core discipline:
  - Every `arm` / `disarm` call requires a non-empty rationale `--note`.
  - Records are append-only CSV (never edited in place; errors fixed by `correction`).
  - Accuracy is scored with Wilson score CIs (which never collapse on small n) against
    the empirically measured break-even accuracy p* = L / (W + L) and anytime-valid e-values.
"""

from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np

from . import stats

JOURNAL_FIELDS = [
    "timestamp_utc",
    "event",
    "mode_after",
    "note",
    "equity_usd",
    "price_usd",
    "hwm_usd",
    "realized_pnl_pct",
]


def append_entry(
    path: str | Path,
    event: str,
    mode_after: str,
    note: str,
    equity_usd: float | str = "",
    price_usd: float | str = "",
    hwm_usd: float | str = "",
    realized_pnl_pct: float | str = "",
) -> dict[str, Any]:
    if event in ("arm", "disarm") and not str(note).strip():
        raise ValueError(f"Mandatory non-empty rationale note required for '{event}'")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new_file = not p.exists() or p.stat().st_size == 0
    row = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "event": event,
        "mode_after": mode_after,
        "note": str(note).strip(),
        "equity_usd": equity_usd,
        "price_usd": price_usd,
        "hwm_usd": hwm_usd,
        "realized_pnl_pct": realized_pnl_pct,
    }
    with p.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=JOURNAL_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    return row


def read_entries(path: str | Path) -> list[dict[str, str]]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def score_journal(entries: list[dict[str, str]]) -> dict[str, Any]:
    """Compute human regime accuracy, Wilson 95% CI, measured break-even p*, and e-value."""
    scored_pnls: list[float] = []
    arm_calls = 0
    disarm_calls = 0
    auto_events = 0
    for row in entries:
        ev = row.get("event", "")
        if ev == "arm":
            arm_calls += 1
        elif ev == "disarm":
            disarm_calls += 1
        elif ev.startswith("auto_"):
            auto_events += 1
        raw_pnl = str(row.get("realized_pnl_pct", "")).strip()
        if raw_pnl:
            try:
                scored_pnls.append(float(raw_pnl))
            except ValueError:
                pass

    n = len(scored_pnls)
    wins = [x for x in scored_pnls if x > 0.0]
    losses = [x for x in scored_pnls if x <= 0.0]
    k = len(wins)
    acc = (k / n) if n > 0 else 0.0
    ci_lo, ci_hi = stats.wilson_ci(k, n)
    avg_win = float(np.mean(wins)) if wins else 0.009
    avg_loss = float(abs(np.mean(losses))) if losses else 0.006
    breakeven_p = avg_loss / (avg_win + avg_loss) if (avg_win + avg_loss) > 0 else 0.5
    e_proc = stats.evalue_monitor(np.array(scored_pnls, dtype=np.float64)) if n > 0 else {"e_value": 1.0, "max_e_value": 1.0, "reject_05": False}

    return {
        "total_entries": len(entries),
        "arm_calls": arm_calls,
        "disarm_calls": disarm_calls,
        "auto_events": auto_events,
        "scored_decisions": n,
        "wins": k,
        "accuracy": round(acc, 4),
        "wilson_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
        "measured_avg_win": round(avg_win, 5),
        "measured_avg_loss": round(avg_loss, 5),
        "breakeven_accuracy": round(breakeven_p, 4),
        "edge_cleared": bool(n >= 10 and ci_lo > breakeven_p),
        "e_value": round(float(e_proc["e_value"]), 4),
    }
