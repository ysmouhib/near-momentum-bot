"""Deterministic synthetic market fixtures for offline pytest suites."""

from __future__ import annotations

import numpy as np
import pytest


def make_synthetic_bars(n: int = 900, seed: int = 42, drift_scale: float = 0.0012) -> dict[str, np.ndarray]:
    """Generate deterministic multi-regime OHLCV + taker_buy + funding + basis arrays."""
    rng = np.random.default_rng(seed)
    ts = np.arange(n, dtype=np.int64) * 3_600_000 + 1_740_000_000_000
    close = np.empty(n, dtype=np.float64)
    open_ = np.empty(n, dtype=np.float64)
    high = np.empty(n, dtype=np.float64)
    low = np.empty(n, dtype=np.float64)
    volume = np.empty(n, dtype=np.float64)
    taker_buy = np.empty(n, dtype=np.float64)
    funding = np.empty(n, dtype=np.float64)
    basis = np.empty(n, dtype=np.float64)

    px = 4.0
    for i in range(n):
        block = (i // 120) % 3
        if block == 0:
            mu, sig, buy_bias, fr = drift_scale, 0.009, 0.56, 0.0001
        elif block == 1:
            mu, sig, buy_bias, fr = 0.0, 0.011, 0.50, 0.0003
        else:
            mu, sig, buy_bias, fr = -drift_scale * 0.7, 0.012, 0.44, -0.0001
        r = mu + sig * rng.standard_normal()
        o = px
        c = max(0.1, o * np.exp(r))
        span = abs(c - o) + abs(rng.standard_normal()) * sig * o * 0.6
        h = max(o, c) + span * 0.5
        lo = max(0.05, min(o, c) - span * 0.5)
        vol = float(200_000.0 * np.exp(0.35 * rng.standard_normal()))
        br = float(np.clip(buy_bias + 0.08 * rng.standard_normal(), 0.1, 0.9))

        open_[i] = o
        high[i] = h
        low[i] = lo
        close[i] = c
        volume[i] = vol
        taker_buy[i] = vol * br
        funding[i] = fr + 0.00005 * rng.standard_normal()
        basis[i] = fr * 10_000.0 * 1.5 + rng.standard_normal() * 1.5
        px = c

    return {
        "timestamp": ts,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "taker_buy_volume": taker_buy,
        "funding_rate": funding,
        "basis_bps": basis,
    }


@pytest.fixture
def synth_pair():
    btc = make_synthetic_bars(n=850, seed=101, drift_scale=0.0008)
    near = make_synthetic_bars(n=850, seed=202, drift_scale=0.0014)
    # Correlate NEAR partially with BTC
    btc_ret = np.diff(np.log(btc["close"]), prepend=np.log(btc["close"][0]))
    near_ret = np.diff(np.log(near["close"]), prepend=np.log(near["close"][0]))
    blended = 0.55 * btc_ret + 0.75 * near_ret
    near["close"] = 4.0 * np.exp(np.cumsum(blended))
    near["open"] = np.roll(near["close"], 1)
    near["open"][0] = 4.0
    near["high"] = np.maximum(near["open"], near["close"]) * 1.005
    near["low"] = np.minimum(near["open"], near["close"]) * 0.995
    return near, btc
