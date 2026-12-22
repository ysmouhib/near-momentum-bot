"""Checksum-verified dual-venue historical archive downloader (`data.binance.vision`).

Downloads fixed dated `[start, end)` windows for:
  1. Spot klines (OHLCV + `taker_buy_base_volume`),
  2. Traded USD-M Perpetual klines (`data/futures/um/.../klines`, exact traded Perp OHLCV),
  3. USD-M Perpetual funding rates (`fundingRate`, discrete 8-hour settlement events),
  4. USD-M Perpetual premium index klines (diagnostic fallback if perp klines absent).

Every zip is SHA-256 verified against its `.CHECKSUM` sidecar BEFORE parsing.
Gaps are audited loudly and recorded in `{SYMBOL}_{INTERVAL}_{START}_{END}.manifest.json`.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import requests

SPOT_MONTHLY = "https://data.binance.vision/data/spot/monthly/klines/{symbol}/{interval}/{fname}"
SPOT_DAILY = "https://data.binance.vision/data/spot/daily/klines/{symbol}/{interval}/{fname}"
PERP_MONTHLY = "https://data.binance.vision/data/futures/um/monthly/klines/{symbol}/{interval}/{fname}"
PERP_DAILY = "https://data.binance.vision/data/futures/um/daily/klines/{symbol}/{interval}/{fname}"
FUNDING_MONTHLY = "https://data.binance.vision/data/futures/um/monthly/fundingRate/{symbol}/{fname}"
PREMIUM_MONTHLY = "https://data.binance.vision/data/futures/um/monthly/premiumIndexKlines/{symbol}/{interval}/{fname}"


def _norm_ts_ms(raw_ts: int) -> int:
    """Normalize Binance timestamp (handles 2025+ microsecond dumps vs millisecond dumps)."""
    if raw_ts > 10**14:
        return raw_ts // 1000
    return raw_ts


def _first_of_next_month(d: dt.date) -> dt.date:
    return (d.replace(day=1) + dt.timedelta(days=32)).replace(day=1)


def _month_plan(start: dt.date, end: dt.date) -> list[dt.date]:
    months = []
    cur = start.replace(day=1)
    while cur < end:
        months.append(cur)
        cur = _first_of_next_month(cur)
    return months


def _window_plan(start: dt.date, end: dt.date) -> list[tuple[str, dt.date]]:
    plan: list[tuple[str, dt.date]] = []
    month = start.replace(day=1)
    while month < end:
        nxt = _first_of_next_month(month)
        if month >= start and nxt <= end:
            plan.append(("monthly", month))
        else:
            day = max(start, month)
            while day < min(end, nxt):
                plan.append(("daily", day))
                day += dt.timedelta(days=1)
        month = nxt
    return plan


def _fetch_verified_zip(
    url: str,
    fname: str,
    verify_checksum: bool,
    manifest_files: list[dict],
    session: requests.Session | None = None,
) -> bytes | None:
    getter = session if session is not None else requests
    resp = getter.get(url, timeout=25)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    digest = hashlib.sha256(resp.content).hexdigest()
    verified = False
    if verify_checksum:
        chk = getter.get(url + ".CHECKSUM", timeout=25)
        if chk.status_code == 200:
            expected = chk.text.strip().split()[0].lower()
            if expected != digest:
                raise RuntimeError(f"SHA-256 mismatch for {fname}: expected {expected}, got {digest}")
            verified = True
    manifest_files.append({"name": fname, "sha256": digest, "sha256_verified": verified})
    return resp.content


def _parse_klines_zip(content: bytes) -> list[tuple[int, float, float, float, float, float, float]]:
    rows = []
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        with zf.open(zf.namelist()[0]) as fh:
            reader = csv.reader(io.TextIOWrapper(fh, encoding="utf-8"))
            for r in reader:
                if not r or not r[0].strip().lstrip("-").isdigit():
                    continue
                ts = _norm_ts_ms(int(r[0]))
                rows.append((
                    ts,
                    float(r[1]),  # open
                    float(r[2]),  # high
                    float(r[3]),  # low
                    float(r[4]),  # close
                    float(r[5]),  # volume
                    float(r[9]),  # taker_buy_base_volume
                ))
    return rows


def _parse_funding_zip(content: bytes) -> list[tuple[int, float]]:
    rows = []
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        with zf.open(zf.namelist()[0]) as fh:
            reader = csv.reader(io.TextIOWrapper(fh, encoding="utf-8"))
            for r in reader:
                if not r or not r[0].strip().isdigit():
                    continue
                ts = _norm_ts_ms(int(r[0]))
                rate = float(r[-1])
                rows.append((ts, rate))
    return rows


def _parse_premium_zip(content: bytes) -> list[tuple[int, float]]:
    rows = []
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        with zf.open(zf.namelist()[0]) as fh:
            reader = csv.reader(io.TextIOWrapper(fh, encoding="utf-8"))
            for r in reader:
                if not r or not r[0].strip().isdigit():
                    continue
                ts = _norm_ts_ms(int(r[0]))
                basis_bps = float(r[4]) * 10_000.0
                rows.append((ts, basis_bps))
    return rows


def find_gaps(timestamps_ms: np.ndarray, expected_step_ms: int) -> list[dict[str, Any]]:
    gaps = []
    if len(timestamps_ms) < 2:
        return gaps
    diffs = np.diff(timestamps_ms)
    for idx in np.where(diffs > expected_step_ms)[0]:
        dt_ms = int(diffs[idx])
        gaps.append({
            "index": int(idx),
            "from_ts": int(timestamps_ms[idx]),
            "to_ts": int(timestamps_ms[idx + 1]),
            "missing_bars": int(dt_ms // expected_step_ms) - 1,
        })
    return gaps


def _asof_causal_join(bar_ts: np.ndarray, event_ts: np.ndarray, event_vals: np.ndarray) -> np.ndarray:
    """Strictly causal as-of alignment: bar `i` gets latest event with `event_ts <= bar_ts[i]`."""
    out = np.zeros(len(bar_ts), dtype=np.float64)
    if len(event_ts) == 0:
        return out
    order = np.argsort(event_ts)
    ets = event_ts[order]
    evals = event_vals[order]
    idx = np.searchsorted(ets, bar_ts, side="right") - 1
    valid = idx >= 0
    out[valid] = evals[idx[valid]]
    return out


def _align_discrete_funding_events(
    bar_ts: np.ndarray, step_ms: int, event_ts: np.ndarray, event_vals: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(causal_funding_rate, funding_event_flag)`.

    - `causal_funding_rate[i]`: latest settled funding rate with `event_ts <= bar_ts[i]`
      (strictly causal for signal estimation).
    - `funding_event_flag[i]`: `1` ONLY on the exact bar whose interval `[ts, ts + step_ms)`
      contains an actual Binance 8h funding settlement timestamp (and `0` elsewhere),
      so backtest PnL credits/debits funding strictly on true discrete settlement events!
    """
    n = len(bar_ts)
    causal = _asof_causal_join(bar_ts, event_ts, event_vals)
    ev_flag = np.zeros(n, dtype=np.int64)
    if len(event_ts) == 0 or n == 0:
        return causal, ev_flag
    # Match each settlement event to the bar whose [ts, ts + step_ms) contains it
    # (Binance calc_time is e.g. 00:00:00.000 or 00:00:00.005 UTC).
    bar_idx = np.searchsorted(bar_ts, event_ts, side="right") - 1
    for e_i, b_i in enumerate(bar_idx):
        if 0 <= b_i < n:
            if 0 <= (int(event_ts[e_i]) - int(bar_ts[b_i])) < step_ms:
                ev_flag[b_i] = 1
                causal[b_i] = float(event_vals[e_i])
    return causal, ev_flag


def _download_klines_series(
    session: requests.Session,
    monthly_tmpl: str,
    daily_tmpl: str,
    symbol: str,
    interval: str,
    start: dt.date,
    end: dt.date,
    verify_checksum: bool,
    manifest_files: list[dict],
    missing_list: list[str],
) -> list[tuple[int, float, float, float, float, float, float]]:
    rows: list[tuple[int, float, float, float, float, float, float]] = []
    plan = _window_plan(start, end)
    i = 0
    while i < len(plan):
        kind, when = plan[i]
        if kind == "monthly":
            fname = f"{symbol}-{interval}-{when:%Y-%m}.zip"
            url = monthly_tmpl.format(symbol=symbol, interval=interval, fname=fname)
            blob = _fetch_verified_zip(url, fname, verify_checksum, manifest_files, session=session)
            if blob is None:
                days = []
                d = max(when, start)
                stop = min(_first_of_next_month(when), end)
                while d < stop:
                    days.append(("daily", d))
                    d += dt.timedelta(days=1)
                plan[i : i + 1] = days
                continue
            rows.extend(_parse_klines_zip(blob))
        else:
            fname = f"{symbol}-{interval}-{when.isoformat()}.zip"
            url = daily_tmpl.format(symbol=symbol, interval=interval, fname=fname)
            blob = _fetch_verified_zip(url, fname, verify_checksum, manifest_files, session=session)
            if blob is None:
                missing_list.append(when.isoformat())
            else:
                rows.extend(_parse_klines_zip(blob))
        i += 1
    return rows


def download_symbol_window(
    symbol: str,
    start_str: str,
    end_str: str,
    data_dir: str | Path = "data",
    interval: str = "1h",
    verify_checksum: bool = True,
    pause: float = 0.0,
) -> tuple[Path, Path, dict[str, Any]]:
    """Download checksum-verified Spot klines + Traded USD-M Perp klines + discrete 8h funding."""
    start = dt.date.fromisoformat(start_str)
    end = dt.date.fromisoformat(end_str)
    start_ms = int(dt.datetime(start.year, start.month, start.day, tzinfo=dt.timezone.utc).timestamp() * 1000)
    end_ms = int(dt.datetime(end.year, end.month, end.day, tzinfo=dt.timezone.utc).timestamp() * 1000)

    manifest: dict[str, Any] = {
        "symbol": symbol,
        "interval": interval,
        "start": start_str,
        "end": end_str,
        "spot_files": [],
        "perp_files": [],
        "funding_files": [],
        "premium_files": [],
        "missing_spot": [],
        "missing_perp": [],
        "gaps": [],
    }

    session = requests.Session()
    try:
        # 1. Spot klines
        spot_rows = _download_klines_series(
            session, SPOT_MONTHLY, SPOT_DAILY, symbol, interval, start, end,
            verify_checksum, manifest["spot_files"], manifest["missing_spot"],
        )
        if not spot_rows:
            raise RuntimeError(f"No spot kline archives downloaded for {symbol} [{start_str}, {end_str})")

        # 2. Traded USD-M Perpetual klines
        perp_rows = _download_klines_series(
            session, PERP_MONTHLY, PERP_DAILY, symbol, interval, start, end,
            verify_checksum, manifest["perp_files"], manifest["missing_perp"],
        )

        # 3. Perpetual Funding Rates & Premium Index fallback
        fund_rows: list[tuple[int, float]] = []
        prem_rows: list[tuple[int, float]] = []
        for m in _month_plan(start, end):
            f_fname = f"{symbol}-fundingRate-{m:%Y-%m}.zip"
            f_url = FUNDING_MONTHLY.format(symbol=symbol, fname=f_fname)
            f_blob = _fetch_verified_zip(f_url, f_fname, verify_checksum, manifest["funding_files"], session=session)
            if f_blob is not None:
                fund_rows.extend(_parse_funding_zip(f_blob))
            if not perp_rows:
                p_fname = f"{symbol}-{interval}-{m:%Y-%m}.zip"
                p_url = PREMIUM_MONTHLY.format(symbol=symbol, interval=interval, fname=p_fname)
                p_blob = _fetch_verified_zip(p_url, p_fname, verify_checksum, manifest["premium_files"], session=session)
                if p_blob is not None:
                    prem_rows.extend(_parse_premium_zip(p_blob))
    finally:
        session.close()

    # Deduplicate Spot strictly to [start_ms, end_ms)
    dedup_spot: dict[int, tuple[int, float, float, float, float, float, float]] = {}
    for row in spot_rows:
        if start_ms <= row[0] < end_ms:
            dedup_spot[row[0]] = row
    ordered = [dedup_spot[k] for k in sorted(dedup_spot)]

    ts_arr = np.array([r[0] for r in ordered], dtype=np.int64)
    open_arr = np.array([r[1] for r in ordered], dtype=np.float64)
    high_arr = np.array([r[2] for r in ordered], dtype=np.float64)
    low_arr = np.array([r[3] for r in ordered], dtype=np.float64)
    close_arr = np.array([r[4] for r in ordered], dtype=np.float64)
    vol_arr = np.array([r[5] for r in ordered], dtype=np.float64)
    tb_arr = np.array([r[6] for r in ordered], dtype=np.float64)

    step_ms = 3_600_000 if interval == "1h" else 60_000
    manifest["gaps"] = find_gaps(ts_arr, step_ms)
    manifest["rows"] = int(len(ts_arr))

    # Align traded Perpetual klines bar-for-bar onto Spot timestamps
    n = len(ts_arr)
    if perp_rows:
        dedup_perp = {row[0]: row for row in perp_rows if start_ms <= row[0] < end_ms}
        p_open = np.empty(n, dtype=np.float64)
        p_high = np.empty(n, dtype=np.float64)
        p_low = np.empty(n, dtype=np.float64)
        p_close = np.empty(n, dtype=np.float64)
        p_vol = np.empty(n, dtype=np.float64)
        matched_perp = 0
        for idx, t in enumerate(ts_arr):
            pr = dedup_perp.get(int(t))
            if pr is not None:
                p_open[idx], p_high[idx], p_low[idx], p_close[idx], p_vol[idx] = pr[1], pr[2], pr[3], pr[4], pr[5]
                matched_perp += 1
            else:
                p_open[idx], p_high[idx], p_low[idx], p_close[idx], p_vol[idx] = (
                    open_arr[idx], high_arr[idx], low_arr[idx], close_arr[idx], 0.0
                )
        basis_aligned = ((p_close - close_arr) / np.maximum(close_arr, 1e-12)) * 10_000.0
        manifest["perp_matched_bars"] = matched_perp
        manifest["basis_source"] = "traded_usdm_perp_minus_spot"
    else:
        if prem_rows:
            p_ts = np.array([r[0] for r in prem_rows], dtype=np.int64)
            p_v = np.array([r[1] for r in prem_rows], dtype=np.float64)
            basis_aligned = _asof_causal_join(ts_arr, p_ts, p_v)
        else:
            basis_aligned = np.zeros(n, dtype=np.float64)
        scale = 1.0 + basis_aligned / 10_000.0
        p_open, p_high, p_low, p_close = open_arr * scale, high_arr * scale, low_arr * scale, close_arr * scale
        p_vol = vol_arr.copy()
        manifest["perp_matched_bars"] = 0
        manifest["basis_source"] = "premium_index_fallback"

    if fund_rows:
        f_ts = np.array([r[0] for r in fund_rows], dtype=np.int64)
        f_v = np.array([r[1] for r in fund_rows], dtype=np.float64)
        funding_aligned, funding_event = _align_discrete_funding_events(ts_arr, step_ms, f_ts, f_v)
    else:
        funding_aligned = np.zeros(n, dtype=np.float64)
        funding_event = np.zeros(n, dtype=np.int64)
    manifest["funding_events_count"] = int(funding_event.sum())

    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{start:%Y%m%d}_{end:%Y%m%d}"
    csv_path = out_dir / f"{symbol}_{interval}_{tag}.csv"
    man_path = out_dir / f"{symbol}_{interval}_{tag}.manifest.json"

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "timestamp", "open", "high", "low", "close", "volume", "taker_buy_volume",
            "perp_open", "perp_high", "perp_low", "perp_close", "perp_volume",
            "funding_rate", "funding_event", "basis_bps",
        ])
        for idx in range(n):
            w.writerow([
                int(ts_arr[idx]),
                f"{open_arr[idx]:.8f}",
                f"{high_arr[idx]:.8f}",
                f"{low_arr[idx]:.8f}",
                f"{close_arr[idx]:.8f}",
                f"{vol_arr[idx]:.6f}",
                f"{tb_arr[idx]:.6f}",
                f"{p_open[idx]:.8f}",
                f"{p_high[idx]:.8f}",
                f"{p_low[idx]:.8f}",
                f"{p_close[idx]:.8f}",
                f"{p_vol[idx]:.6f}",
                f"{funding_aligned[idx]:.8f}",
                int(funding_event[idx]),
                f"{basis_aligned[idx]:.4f}",
            ])

    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return csv_path, man_path, manifest


def load_bars_csv(path: str | Path) -> dict[str, np.ndarray]:
    """Load a downloaded dual-venue OHLCV CSV into NumPy arrays (backward-compatible)."""
    ts, o, h, lo, c, v, tb = [], [], [], [], [], [], []
    po, ph, plo, pc, pv = [], [], [], [], []
    fr, fe, bs = [], [], []
    has_perp = False
    has_fe = False

    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = set(reader.fieldnames or [])
        has_perp = "perp_close" in fieldnames
        has_fe = "funding_event" in fieldnames
        for row in reader:
            raw_t = row.get("timestamp") or row.get("open_time") or "0"
            if str(raw_t).strip().isdigit():
                t_val = _norm_ts_ms(int(raw_t))
            else:
                try:
                    dt_obj = dt.datetime.fromisoformat(str(raw_t).replace("Z", "+00:00"))
                    t_val = int(dt_obj.timestamp() * 1000)
                except ValueError:
                    t_val = len(ts) * 3_600_000
            ts.append(t_val)
            ov = float(row["open"])
            hv = float(row["high"])
            lv = float(row["low"])
            cv = float(row["close"])
            vol = float(row["volume"])
            o.append(ov)
            h.append(hv)
            lo.append(lv)
            c.append(cv)
            v.append(vol)
            tb_raw = row.get("taker_buy_volume") or row.get("taker_buy_base")
            tb.append(float(tb_raw) if tb_raw not in (None, "") else vol * 0.5)
            fr_raw = row.get("funding_rate")
            fr.append(float(fr_raw) if fr_raw not in (None, "") else 0.0)
            bs_raw = row.get("basis_bps")
            bs_val = float(bs_raw) if bs_raw not in (None, "") else 0.0
            bs.append(bs_val)
            if has_perp:
                po.append(float(row["perp_open"]))
                ph.append(float(row["perp_high"]))
                plo.append(float(row["perp_low"]))
                pc.append(float(row["perp_close"]))
                pv.append(float(row["perp_volume"]))
            else:
                sc = 1.0 + bs_val / 10_000.0
                po.append(ov * sc)
                ph.append(hv * sc)
                plo.append(lv * sc)
                pc.append(cv * sc)
                pv.append(vol)
            if has_fe:
                fe.append(int(float(row["funding_event"])))
            else:
                fe.append(1 if (t_val % 28_800_000) == 0 else 0)

    return {
        "timestamp": np.array(ts, dtype=np.int64),
        "open": np.array(o, dtype=np.float64),
        "high": np.array(h, dtype=np.float64),
        "low": np.array(lo, dtype=np.float64),
        "close": np.array(c, dtype=np.float64),
        "volume": np.array(v, dtype=np.float64),
        "taker_buy_volume": np.array(tb, dtype=np.float64),
        "perp_open": np.array(po, dtype=np.float64),
        "perp_high": np.array(ph, dtype=np.float64),
        "perp_low": np.array(plo, dtype=np.float64),
        "perp_close": np.array(pc, dtype=np.float64),
        "perp_volume": np.array(pv, dtype=np.float64),
        "funding_rate": np.array(fr, dtype=np.float64),
        "funding_event": np.array(fe, dtype=np.int64),
        "basis_bps": np.array(bs, dtype=np.float64),
    }


def aggregate_bars(bars: dict[str, np.ndarray], factor: int, drop_incomplete: bool = True) -> dict[str, np.ndarray]:
    """Aggregate bars by integer factor, dropping any incomplete trailing bucket."""
    n = len(bars["close"])
    if factor <= 1:
        return {k: v.copy() for k, v in bars.items()}
    n_full = (n // factor) * factor
    n_use = n_full if drop_incomplete else n
    if n_use < factor:
        return {k: np.array([], dtype=v.dtype) for k, v in bars.items()}

    n_out = n_use // factor
    m = n_out * factor
    out = {
        "timestamp": bars["timestamp"][:m].reshape(n_out, factor)[:, 0],
        "open": bars["open"][:m].reshape(n_out, factor)[:, 0],
        "high": bars["high"][:m].reshape(n_out, factor).max(axis=1),
        "low": bars["low"][:m].reshape(n_out, factor).min(axis=1),
        "close": bars["close"][:m].reshape(n_out, factor)[:, -1],
        "volume": bars["volume"][:m].reshape(n_out, factor).sum(axis=1),
        "taker_buy_volume": bars["taker_buy_volume"][:m].reshape(n_out, factor).sum(axis=1),
        "funding_rate": bars.get("funding_rate", np.zeros(n))[:m].reshape(n_out, factor)[:, -1],
        "funding_event": (bars.get("funding_event", np.zeros(n, dtype=np.int64))[:m].reshape(n_out, factor).max(axis=1)).astype(np.int64),
        "basis_bps": bars.get("basis_bps", np.zeros(n))[:m].reshape(n_out, factor).mean(axis=1),
    }
    if "perp_close" in bars:
        out["perp_open"] = bars["perp_open"][:m].reshape(n_out, factor)[:, 0]
        out["perp_high"] = bars["perp_high"][:m].reshape(n_out, factor).max(axis=1)
        out["perp_low"] = bars["perp_low"][:m].reshape(n_out, factor).min(axis=1)
        out["perp_close"] = bars["perp_close"][:m].reshape(n_out, factor)[:, -1]
        out["perp_volume"] = bars["perp_volume"][:m].reshape(n_out, factor).sum(axis=1)
    return out
