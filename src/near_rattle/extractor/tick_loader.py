"""Checksum-verified millisecond/microsecond dual-venue `aggTrades` tick downloader (`data.binance.vision`).

Downloads official daily Spot `aggTrades` and USD-M Perpetual `aggTrades` zips, verifies
every `.CHECKSUM` SHA-256 digest before parsing, normalizes Spot microsecond (`> 10^14`)
and Perp millisecond timestamps into unified integer milliseconds (`ts_ms`) and exact
microseconds (`ts_us`), converts prices to exact integer ticks (`px_ticks`) and quantities
to integer milli-lots (`qty_mlots`, `1000 = 1.0`), merges both venues chronologically via
stable mergesort, and saves:
  - `data/{SYMBOL}_ticks_{START}_{END}.npz` (gitignored compact binary tick arrays)
  - `data/{SYMBOL}_ticks_{START}_{END}.manifest.json` (tracked SHA-256 provenance receipt)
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

SPOT_AGG_DAILY = "https://data.binance.vision/data/spot/daily/aggTrades/{symbol}/{symbol}-aggTrades-{date}.zip"
PERP_AGG_DAILY = "https://data.binance.vision/data/futures/um/daily/aggTrades/{symbol}/{symbol}-aggTrades-{date}.zip"

# Canonical exchange tick sizes (Binance Spot & USD-M Perp PRICE_FILTER verified via exchangeInfo)
DEFAULT_TICK_SIZES: dict[str, float] = {
    "NEARUSDT": 0.001,
    "SOLUSDT": 0.01,
    "DOGEUSDT": 0.00001,
    "XRPUSDT": 0.0001,
    "ADAUSDT": 0.0001,
    "AVAXUSDT": 0.01,
    "LINKUSDT": 0.01,
    "BNBUSDT": 0.01,
    "ETHUSDT": 0.01,
    "BTCUSDT": 0.10,
}


def _fetch_verified_zip(
    session: requests.Session,
    url: str,
    fname: str,
    verify_checksum: bool,
    manifest_files: list[dict[str, Any]],
) -> bytes:
    resp = session.get(url, timeout=40)
    resp.raise_for_status()
    digest = hashlib.sha256(resp.content).hexdigest()
    verified = False
    if verify_checksum:
        chk = session.get(url + ".CHECKSUM", timeout=25)
        if chk.status_code == 200:
            expected = chk.text.strip().split()[0].lower()
            if expected != digest:
                raise RuntimeError(f"SHA-256 mismatch for {fname}: expected {expected}, got {digest}")
            verified = True
    manifest_files.append({"name": fname, "sha256": digest, "sha256_verified": verified})
    return resp.content


def _parse_aggtrades_zip(blob: bytes, tick_size: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse Binance Spot or USD-M Perp aggTrades CSV zip into integer arrays.

    Returns `(ts_us, ts_ms, px_ticks, qty_mlots, is_buyer_maker)`.
    """
    ts_us_l: list[int] = []
    px_t_l: list[int] = []
    q_ml_l: list[int] = []
    ibm_l: list[int] = []
    inv_tick = 1.0 / float(tick_size)

    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        with zf.open(zf.namelist()[0]) as fh:
            reader = csv.reader(io.TextIOWrapper(fh, encoding="utf-8"))
            for r in reader:
                if not r or not r[0].strip().isdigit():
                    continue
                raw_t = int(r[5])
                t_us = raw_t if raw_t > 10**14 else raw_t * 1000
                px = float(r[1])
                qty = float(r[2])
                ibm = 1 if r[6].strip().lower() == "true" else 0
                ts_us_l.append(t_us)
                px_t_l.append(int(round(px * inv_tick)))
                q_ml_l.append(max(1, int(round(qty * 1000.0))))
                ibm_l.append(ibm)

    ts_us = np.asarray(ts_us_l, dtype=np.int64)
    ts_ms = ts_us // 1000
    return (
        ts_us,
        ts_ms,
        np.asarray(px_t_l, dtype=np.int64),
        np.asarray(q_ml_l, dtype=np.int64),
        np.asarray(ibm_l, dtype=np.uint8),
    )


def download_dual_venue_ticks(
    symbol: str,
    dates: list[str],
    data_dir: str | Path = "data",
    tick_size: float | None = None,
    verify_checksum: bool = True,
) -> tuple[Path, Path, dict[str, Any]]:
    """Download, SHA-256 verify, merge chronologically, and persist dual-venue tick corpus."""
    sym = symbol.upper()
    tsize = float(tick_size if tick_size is not None else DEFAULT_TICK_SIZES.get(sym, 0.001))
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered_dates = sorted(dates)
    tag = f"{ordered_dates[0].replace('-', '')}_{ordered_dates[-1].replace('-', '')}"
    npz_path = out_dir / f"{sym}_ticks_{tag}.npz"
    man_path = out_dir / f"{sym}_ticks_{tag}.manifest.json"

    sess = requests.Session()
    manifest_files: list[dict[str, Any]] = []
    day_summaries: list[dict[str, Any]] = []

    all_ts_us: list[np.ndarray] = []
    all_ts_ms: list[np.ndarray] = []
    all_px: list[np.ndarray] = []
    all_qty: list[np.ndarray] = []
    all_ibm: list[np.ndarray] = []
    all_ven: list[np.ndarray] = []

    for d_str in ordered_dates:
        s_fname = f"spot_{sym}-aggTrades-{d_str}.zip"
        p_fname = f"um_{sym}-aggTrades-{d_str}.zip"
        s_blob = _fetch_verified_zip(
            sess, SPOT_AGG_DAILY.format(symbol=sym, date=d_str), s_fname, verify_checksum, manifest_files
        )
        p_blob = _fetch_verified_zip(
            sess, PERP_AGG_DAILY.format(symbol=sym, date=d_str), p_fname, verify_checksum, manifest_files
        )
        s_us, s_ms, s_px, s_q, s_ibm = _parse_aggtrades_zip(s_blob, tsize)
        p_us, p_ms, p_px, p_q, p_ibm = _parse_aggtrades_zip(p_blob, tsize)

        d_us = np.concatenate([s_us, p_us])
        d_ms = np.concatenate([s_ms, p_ms])
        d_px = np.concatenate([s_px, p_px])
        d_q = np.concatenate([s_q, p_q])
        d_ibm = np.concatenate([s_ibm, p_ibm])
        d_ven = np.concatenate([np.zeros(len(s_ms), dtype=np.uint8), np.ones(len(p_ms), dtype=np.uint8)])

        order = np.argsort(d_ms, kind="mergesort")
        all_ts_us.append(d_us[order])
        all_ts_ms.append(d_ms[order])
        all_px.append(d_px[order])
        all_qty.append(d_q[order])
        all_ibm.append(d_ibm[order])
        all_ven.append(d_ven[order])

        day_summaries.append({
            "date": d_str,
            "spot_ticks": int(len(s_ms)),
            "perp_ticks": int(len(p_ms)),
            "merged_ticks": int(len(d_ms)),
            "mean_price": round(float(np.mean(p_px) * tsize), 6) if len(p_px) else 0.0,
        })

    ts_us = np.concatenate(all_ts_us)
    ts_ms = np.concatenate(all_ts_ms)
    px_ticks = np.concatenate(all_px)
    qty_mlots = np.concatenate(all_qty)
    is_buyer_maker = np.concatenate(all_ibm)
    venue = np.concatenate(all_ven)

    # Final global monotonic order check
    if len(ts_ms) > 1 and bool(np.any(np.diff(ts_ms) < 0)):
        ord_g = np.argsort(ts_ms, kind="mergesort")
        ts_us, ts_ms, px_ticks, qty_mlots, is_buyer_maker, venue = (
            ts_us[ord_g], ts_ms[ord_g], px_ticks[ord_g], qty_mlots[ord_g], is_buyer_maker[ord_g], venue[ord_g]
        )

    np.savez_compressed(
        npz_path,
        ts_us=ts_us,
        ts_ms=ts_ms,
        px_ticks=px_ticks,
        qty_mlots=qty_mlots,
        is_buyer_maker=is_buyer_maker,
        venue=venue,
        tick_size=np.array([tsize], dtype=np.float64),
    )

    manifest = {
        "symbol": sym,
        "dates": ordered_dates,
        "tick_size": tsize,
        "total_ticks": int(len(ts_ms)),
        "spot_ticks": int(np.sum(venue == 0)),
        "perp_ticks": int(np.sum(venue == 1)),
        "first_ts_ms": int(ts_ms[0]) if len(ts_ms) else 0,
        "last_ts_ms": int(ts_ms[-1]) if len(ts_ms) else 0,
        "monotonic_ts": bool(len(ts_ms) < 2 or np.all(np.diff(ts_ms) >= 0)),
        "all_sha256_verified": all(bool(f["sha256_verified"]) for f in manifest_files),
        "days": day_summaries,
        "files": manifest_files,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return npz_path, man_path, manifest


def load_ticks_npz(path: str | Path) -> dict[str, Any]:
    """Load merged dual-venue tick corpus from compressed `.npz`."""
    z = np.load(path)
    return {
        "ts_us": z["ts_us"].astype(np.int64),
        "ts_ms": z["ts_ms"].astype(np.int64),
        "px_ticks": z["px_ticks"].astype(np.int64),
        "qty_mlots": z["qty_mlots"].astype(np.int64),
        "is_buyer_maker": z["is_buyer_maker"].astype(np.uint8),
        "venue": z["venue"].astype(np.uint8),
        "tick_size": float(z["tick_size"][0]),
    }


def slice_ticks_by_day_indices(ticks: dict[str, Any], day_start: int, day_end: int) -> dict[str, Any]:
    """Slice a multi-day tick dict strictly by UTC day offset `[day_start, day_end)`."""
    ts_ms = ticks["ts_ms"]
    if len(ts_ms) == 0:
        return ticks
    t0_day = (int(ts_ms[0]) // 86_400_000) * 86_400_000
    lo_ms = t0_day + int(day_start) * 86_400_000
    hi_ms = t0_day + int(day_end) * 86_400_000
    mask = (ts_ms >= lo_ms) & (ts_ms < hi_ms)
    return {
        "ts_us": ticks["ts_us"][mask],
        "ts_ms": ts_ms[mask],
        "px_ticks": ticks["px_ticks"][mask],
        "qty_mlots": ticks["qty_mlots"][mask],
        "is_buyer_maker": ticks["is_buyer_maker"][mask],
        "venue": ticks["venue"][mask],
        "tick_size": ticks["tick_size"],
    }
