"""Strictly causal, pure-NumPy SOTA quantitative indicators.

Every function computes index `t` exclusively from indices `<= t` (zero look-ahead).
Upgrades over near-momentum-bot v2:
  1. Yang-Zhang (2000) OHLC range volatility (5-8x more efficient than close-to-close std)
     plus Parkinson volatility and volatility-of-volatility shock ratio.
  2. Multi-horizon continuous TSMOM across geometric horizons (12h, 36h, 120h, 336h).
  3. Causal rolling BTC-orthogonalized residual momentum (OLS beta lagged 1 bar) to
     separate idiosyncratic NEAR alpha from passive BTC market beta.
  4. Structural Order-Flow Imbalance (OFI z-score) + Bulk Volume Classification (BVC)
     VPIN toxicity gauge + Abdi-Ranaldo (2017) causal OHLC effective spread estimator.
  5. Causal as-of perpetual funding-rate & spot-perp basis z-score (crowding/short-squeeze).
  6. Continuous soft regime gate (Kaufman ER sigmoid * Variance-Ratio * VPIN crash guard).
"""

from __future__ import annotations

import math

import numpy as np


def bars_per_year(bar_minutes: int) -> float:
    return 365.0 * 24.0 * 60.0 / float(bar_minutes)


def _rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    if w <= 0 or n < w:
        return out
    finite = np.isfinite(x)
    clean = np.where(finite, x, 0.0)
    cs = np.concatenate(([0.0], np.cumsum(clean)))
    cnt = np.concatenate(([0], np.cumsum(finite.astype(np.int64))))
    sums = cs[w:] - cs[:-w]
    counts = cnt[w:] - cnt[:-w]
    valid = counts == w
    out[w - 1 :] = np.where(valid, sums / w, np.nan)
    return out


def _rolling_std(x: np.ndarray, w: int, ddof: int = 1) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    if w <= ddof or n < w:
        return out
    finite = np.isfinite(x)
    clean = np.where(finite, x, 0.0)
    cs1 = np.concatenate(([0.0], np.cumsum(clean)))
    cs2 = np.concatenate(([0.0], np.cumsum(clean * clean)))
    cnt = np.concatenate(([0], np.cumsum(finite.astype(np.int64))))
    s1 = cs1[w:] - cs1[:-w]
    s2 = cs2[w:] - cs2[:-w]
    counts = cnt[w:] - cnt[:-w]
    valid = counts == w
    mean = s1 / w
    var = np.maximum(0.0, (s2 - w * mean * mean) / max(1, w - ddof))
    out[w - 1 :] = np.where(valid, np.sqrt(var), np.nan)
    return out


def _rolling_max(x: np.ndarray, w: int) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    if w <= 0 or n < w:
        return out
    # Fast sliding window view (O(n*w) small w <= 48, exact NaN handling)
    win = np.lib.stride_tricks.sliding_window_view(x, w)
    all_fin = np.all(np.isfinite(win), axis=1)
    out[w - 1 :] = np.where(all_fin, np.max(np.where(np.isfinite(win), win, -np.inf), axis=1), np.nan)
    return out


def _rolling_min(x: np.ndarray, w: int) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    if w <= 0 or n < w:
        return out
    win = np.lib.stride_tricks.sliding_window_view(x, w)
    all_fin = np.all(np.isfinite(win), axis=1)
    out[w - 1 :] = np.where(all_fin, np.min(np.where(np.isfinite(win), win, np.inf), axis=1), np.nan)
    return out


def ema(x: np.ndarray, span: int) -> np.ndarray:
    """Causal exponential moving average (adjust=False, min_periods=span)."""
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    if span <= 0 or n == 0:
        return out
    alpha = 2.0 / (span + 1.0)
    val = np.nan
    seen = 0
    for i in range(n):
        xi = float(x[i])
        if not math.isfinite(xi):
            continue
        seen += 1
        if not math.isfinite(val):
            val = xi
        else:
            val = alpha * xi + (1.0 - alpha) * val
        if seen >= span:
            out[i] = val
    return out


def sma(x: np.ndarray, period: int) -> np.ndarray:
    return _rolling_mean(np.asarray(x, dtype=np.float64), period)


def log_returns(close: np.ndarray) -> np.ndarray:
    c = np.asarray(close, dtype=np.float64)
    out = np.full(len(c), np.nan, dtype=np.float64)
    if len(c) > 1:
        valid = (c[1:] > 0.0) & (c[:-1] > 0.0)
        out[1:] = np.where(valid, np.log(np.where(valid, c[1:] / np.where(valid, c[:-1], 1.0), 1.0)), np.nan)
    return out


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    h = np.asarray(high, dtype=np.float64)
    lo = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    tr = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return tr
    tr[0] = h[0] - lo[0]
    if n > 1:
        pc = c[:-1]
        tr[1:] = np.maximum(h[1:] - lo[1:], np.maximum(np.abs(h[1:] - pc), np.abs(lo[1:] - pc)))
    out = np.full(n, np.nan, dtype=np.float64)
    alpha = 1.0 / float(period)
    val = tr[0]
    for i in range(n):
        if i > 0:
            val = alpha * tr[i] + (1.0 - alpha) * val
        if i + 1 >= period:
            out[i] = val
    return out


def parkinson_vol(high: np.ndarray, low: np.ndarray, window: int) -> np.ndarray:
    h = np.asarray(high, dtype=np.float64)
    lo = np.asarray(low, dtype=np.float64)
    valid = (h > 0.0) & (lo > 0.0) & (h >= lo)
    hl = np.where(valid, np.log(np.where(valid, h / np.where(valid, lo, 1.0), 1.0)), np.nan)
    pk_var = (hl * hl) / (4.0 * math.log(2.0))
    return np.sqrt(np.maximum(0.0, _rolling_mean(pk_var, window)))


def yang_zhang_vol(
    open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int
) -> np.ndarray:
    """Causal Yang-Zhang (2000) OHLC range volatility estimator per bar."""
    o = np.asarray(open_, dtype=np.float64)
    h = np.asarray(high, dtype=np.float64)
    lo = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    if n < window + 2 or window < 2:
        return np.full(n, np.nan, dtype=np.float64)

    prev_c = np.empty(n, dtype=np.float64)
    prev_c[0] = np.nan
    prev_c[1:] = c[:-1]

    valid = (o > 0) & (h > 0) & (lo > 0) & (c > 0) & (prev_c > 0)
    oc = np.where(valid, np.log(np.where(valid, o / np.where(valid, prev_c, 1.0), 1.0)), np.nan)
    co = np.where(valid, np.log(np.where(valid, c / np.where(valid, o, 1.0), 1.0)), np.nan)
    ho = np.where(valid, np.log(np.where(valid, h / np.where(valid, o, 1.0), 1.0)), np.nan)
    lo_o = np.where(valid, np.log(np.where(valid, lo / np.where(valid, o, 1.0), 1.0)), np.nan)
    hc = np.where(valid, np.log(np.where(valid, h / np.where(valid, c, 1.0), 1.0)), np.nan)
    lc = np.where(valid, np.log(np.where(valid, lo / np.where(valid, c, 1.0), 1.0)), np.nan)

    # Rogers-Satchell variance component per bar
    rs = ho * hc + lo_o * lc
    sigma_o2 = _rolling_std(oc, window, ddof=1) ** 2
    sigma_c2 = _rolling_std(co, window, ddof=1) ** 2
    sigma_rs2 = _rolling_mean(rs, window)

    k = 0.34 / (1.34 + (window + 1.0) / max(1.0, window - 1.0))
    yz_var = sigma_o2 + k * sigma_c2 + (1.0 - k) * sigma_rs2
    return np.sqrt(np.maximum(0.0, yz_var))


def realized_vol(close: np.ndarray, window: int) -> np.ndarray:
    return _rolling_std(log_returns(close), window, ddof=1)


def tsmom(close: np.ndarray, lookback: int, vol: np.ndarray) -> np.ndarray:
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= lookback:
        return out
    ret = c[lookback:] / c[:-lookback] - 1.0
    denom = vol[lookback:] * math.sqrt(float(lookback))
    valid = np.isfinite(ret) & np.isfinite(denom) & (denom > 1e-12)
    out[lookback:] = np.where(valid, ret / np.where(valid, denom, 1.0), np.nan)
    return out


def multi_horizon_tsmom(
    close: np.ndarray,
    vol: np.ndarray,
    horizons: tuple[int, ...] = (12, 36, 120, 336),
    weights: tuple[float, ...] = (0.15, 0.30, 0.35, 0.20),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (fast_mom, med_mom, slow_mom) in [-1, 1] via tanh scaling."""
    signals = [np.tanh(tsmom(close, h, vol)) for h in horizons]
    fast = signals[0]
    med = 0.5 * signals[1] + 0.5 * signals[min(2, len(signals) - 1)]
    slow = signals[-1]
    w_sum = sum(weights) or 1.0
    blended = np.zeros(len(close), dtype=np.float64)
    valid = np.ones(len(close), dtype=bool)
    for sig, w in zip(signals, weights):
        valid &= np.isfinite(sig)
        blended += (w / w_sum) * np.where(np.isfinite(sig), sig, 0.0)
    blended = np.where(valid, blended, np.nan)
    return fast, med, slow, blended


def btc_residual_momentum(
    asset_close: np.ndarray,
    btc_close: np.ndarray | None,
    vol: np.ndarray,
    beta_window: int = 168,
    lookbacks: tuple[int, ...] = (24, 96),
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal BTC-orthogonalized residual momentum.

    At bar t, beta_{t-1} is estimated over [t-beta_window .. t-1] (strictly lagged!)
    so residual return r_perp[t] = r_asset[t] - beta_{t-1} * r_btc[t] is 100% causal.
    Returns (resid_score in [-1, 1], rolling_beta).
    """
    n = len(asset_close)
    if btc_close is None or len(btc_close) != n:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)

    ra = log_returns(asset_close)
    rb = log_returns(btc_close)
    mean_a = _rolling_mean(ra, beta_window)
    mean_b = _rolling_mean(rb, beta_window)
    mean_ab = _rolling_mean(ra * rb, beta_window)
    mean_bb = _rolling_mean(rb * rb, beta_window)
    cov = mean_ab - mean_a * mean_b
    var_b = np.maximum(0.0, mean_bb - mean_b * mean_b)

    raw_beta = np.where(np.isfinite(cov) & (var_b > 1e-12), cov / np.where(var_b > 1e-12, var_b, 1.0), np.nan)
    raw_beta = np.clip(raw_beta, -0.5, 3.0)
    # Lag beta by 1 bar so beta applied to bar t depends strictly on <= t-1
    beta_lag = np.empty(n, dtype=np.float64)
    beta_lag[0] = np.nan
    beta_lag[1:] = raw_beta[:-1]

    resid_ret = ra - beta_lag * rb
    # Cumulative residual log-returns over each lookback, vol-normalized
    parts = []
    cs_res = np.concatenate(([0.0], np.cumsum(np.where(np.isfinite(resid_ret), resid_ret, 0.0))))
    fin_cnt = np.concatenate(([0], np.cumsum(np.isfinite(resid_ret).astype(np.int64))))
    for lb in lookbacks:
        sig = np.full(n, np.nan, dtype=np.float64)
        if n > lb:
            cum = cs_res[lb:] - cs_res[:-lb]
            cnt = fin_cnt[lb:] - fin_cnt[:-lb]
            denom = vol[lb - 1 :] * math.sqrt(float(lb))
            ok = (cnt == lb) & np.isfinite(denom) & (denom > 1e-12)
            sig[lb - 1 :] = np.where(ok, np.tanh(cum / np.where(ok, denom, 1.0)), np.nan)
        parts.append(sig)

    score = np.full(n, np.nan, dtype=np.float64)
    ok_all = np.ones(n, dtype=bool)
    acc = np.zeros(n, dtype=np.float64)
    for p in parts:
        ok_all &= np.isfinite(p)
        acc += np.where(np.isfinite(p), p, 0.0)
    score = np.where(ok_all, acc / max(1, len(parts)), np.nan)
    return score, beta_lag


def donchian_position(high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int) -> np.ndarray:
    hh = _rolling_max(np.asarray(high, dtype=np.float64), window)
    ll = _rolling_min(np.asarray(low, dtype=np.float64), window)
    span = hh - ll
    valid = np.isfinite(span) & (span > 1e-12)
    return np.where(valid, np.clip(2.0 * (close - ll) / np.where(valid, span, 1.0) - 1.0, -1.0, 1.0), np.nan)


def efficiency_ratio(close: np.ndarray, window: int) -> np.ndarray:
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= window:
        return out
    net = np.abs(c[window:] - c[:-window])
    diffs = np.abs(np.diff(c))
    cs = np.concatenate(([0.0], np.cumsum(diffs)))
    path = cs[window:] - cs[:-window]
    valid = np.isfinite(net) & np.isfinite(path) & (path > 1e-12)
    out[window:] = np.where(valid, np.clip(net / np.where(valid, path, 1.0), 0.0, 1.0), np.nan)
    return out


def variance_ratio_persistence(close: np.ndarray, window: int = 48, q: int = 4) -> np.ndarray:
    """Lo-MacKinlay Variance Ratio VR(q) = Var(r_q) / (q * Var(r_1)).

    VR > 1 indicates positive serial correlation (trending); VR < 1 mean reversion.
    """
    r1 = log_returns(close)
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    rq = np.full(n, np.nan, dtype=np.float64)
    if n > q:
        valid = (c[q:] > 0) & (c[:-q] > 0)
        rq[q:] = np.where(valid, np.log(np.where(valid, c[q:] / np.where(valid, c[:-q], 1.0), 1.0)), np.nan)
    v1 = _rolling_std(r1, window, ddof=1) ** 2
    vq = _rolling_std(rq, window, ddof=1) ** 2
    ok = np.isfinite(v1) & np.isfinite(vq) & (v1 > 1e-12)
    return np.where(ok, np.clip(vq / np.where(ok, q * v1, 1.0), 0.1, 3.0), np.nan)


def structural_ofi_and_vpin(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    volume: np.ndarray,
    taker_buy_vol: np.ndarray,
    ofi_window: int = 24,
    vpin_window: int = 36,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (ofi_z in [-3, 3], vpin_toxicity in [0, 1])."""
    v = np.asarray(volume, dtype=np.float64)
    tb = np.asarray(taker_buy_vol, dtype=np.float64)
    valid_v = np.isfinite(v) & (v > 1e-12) & np.isfinite(tb)
    buy_ratio = np.where(valid_v, np.clip(tb / np.where(valid_v, v, 1.0), 0.0, 1.0), 0.5)
    ofi = np.clip(2.0 * buy_ratio - 1.0, -1.0, 1.0)
    smooth = ema(ofi, ofi_window)
    disp = _rolling_std(ofi, ofi_window, ddof=1)
    ok_z = np.isfinite(smooth) & np.isfinite(disp) & (disp > 1e-12)
    ofi_z = np.where(ok_z, np.clip(smooth / np.where(ok_z, disp, 1.0), -3.0, 3.0), np.nan)

    # VPIN toxicity: rolling volume-weighted |buy_vol - sell_vol| / total_vol
    imbalance_vol = np.abs(2.0 * tb - v)
    num = _rolling_mean(np.where(valid_v, imbalance_vol, np.nan), vpin_window)
    den = _rolling_mean(np.where(valid_v, v, np.nan), vpin_window)
    ok_vp = np.isfinite(num) & np.isfinite(den) & (den > 1e-12)
    vpin = np.where(ok_vp, np.clip(num / np.where(ok_vp, den, 1.0), 0.0, 1.0), np.nan)
    return ofi_z, vpin


def abdi_ranaldo_spread_bps(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int = 24, floor_bps: float = 2.0
) -> np.ndarray:
    """Causal Abdi-Ranaldo (2017) close-high-low half-spread estimator in bps.

    s^2 = 4 * E[(c_t - eta_t)(c_t - eta_{t+1})] shifted causally so index t uses
    (c_{t-1} - eta_{t-1})(c_{t-1} - eta_t), using ONLY data <= t.
    Returns half-spread in bps, floored at `floor_bps`.
    """
    h = np.asarray(high, dtype=np.float64)
    lo = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    out = np.full(n, floor_bps, dtype=np.float64)
    if n < 3:
        return out
    valid = (h > 0) & (lo > 0) & (c > 0)
    eta = np.where(valid, 0.5 * (np.log(np.where(valid, h, 1.0)) + np.log(np.where(valid, lo, 1.0))), np.nan)
    lc = np.where(valid, np.log(np.where(valid, c, 1.0)), np.nan)
    prod = np.full(n, np.nan, dtype=np.float64)
    prod[1:] = (lc[:-1] - eta[:-1]) * (lc[:-1] - eta[1:])
    est_var = 4.0 * _rolling_mean(prod, window)
    half_spread = 0.5 * np.sqrt(np.maximum(0.0, np.where(np.isfinite(est_var), est_var, 0.0))) * 10_000.0
    out = np.maximum(floor_bps, np.minimum(half_spread, 50.0))
    return out


def funding_and_basis_features(
    funding_rate_bar: np.ndarray | None,
    basis_bps_bar: np.ndarray | None,
    window: int = 42,
    crowding_z_start: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal funding-rate z-score, crowding/disbelief tilt in [-1, 1], and basis bps."""
    if funding_rate_bar is None:
        return np.array([]), np.array([]), np.array([])
    fr = np.asarray(funding_rate_bar, dtype=np.float64)
    n = len(fr)
    bs = (
        np.asarray(basis_bps_bar, dtype=np.float64)
        if basis_bps_bar is not None and len(basis_bps_bar) == n
        else np.zeros(n, dtype=np.float64)
    )
    mu = _rolling_mean(fr, window)
    sd = _rolling_std(fr, window, ddof=1)
    ok = np.isfinite(fr) & np.isfinite(mu) & np.isfinite(sd) & (sd > 1e-10)
    fz = np.where(ok, np.clip((fr - mu) / np.where(ok, sd, 1.0), -4.0, 4.0), 0.0)

    # Contrarian crowding & disbelief tilt:
    # - Extreme positive funding (fz > crowding_z_start) penalizes crowded long euphoria
    # - Negative funding (fz < 0) provides disbelief short-squeeze tailwind
    crowd_pen = np.where(fz > crowding_z_start, -np.tanh(0.6 * (fz - crowding_z_start)), 0.0)
    squeeze_boost = np.where(fz < 0.0, np.tanh(-0.5 * fz), 0.0)
    basis_tilt = -0.25 * np.tanh(bs / 30.0)
    tilt = np.clip(crowd_pen + 0.7 * squeeze_boost + basis_tilt, -1.0, 1.0)
    return fz, tilt, bs


def soft_regime_gate(
    close: np.ndarray,
    er: np.ndarray,
    vr: np.ndarray,
    vpin: np.ndarray,
    trend_ma: np.ndarray,
    er_center: float = 0.18,
    er_slope: float = 12.0,
    vpin_crash_threshold: float = 0.72,
    long_only: bool = True,
) -> np.ndarray:
    """Continuous differentiable regime gate in [0, 1] replacing v2's cliff-edge zeroing."""
    # Smooth Kaufman ER sigmoid
    er_clean = np.where(np.isfinite(er), er, 0.0)
    g_er = 1.0 / (1.0 + np.exp(-er_slope * (er_clean - er_center)))
    # Smooth Variance-Ratio persistence boost (1.0 when VR>=1, damped in strong mean-reversion)
    vr_clean = np.where(np.isfinite(vr), vr, 1.0)
    g_vr = 0.45 + 0.55 / (1.0 + np.exp(-4.0 * (vr_clean - 0.90)))
    # VPIN toxic-flow crash damper
    vp_clean = np.where(np.isfinite(vpin), vpin, 0.3)
    g_vpin = np.where(vp_clean > vpin_crash_threshold, np.maximum(0.15, 1.0 - 2.5 * (vp_clean - vpin_crash_threshold)), 1.0)

    if long_only:
        # Smooth trend filter around 200-bar SMA instead of discontinuous cliff
        ratio = np.where(np.isfinite(trend_ma) & (trend_ma > 0), (close - trend_ma) / np.where(trend_ma > 0, trend_ma, 1.0), -1.0)
        g_trend = 1.0 / (1.0 + np.exp(-25.0 * ratio))
    else:
        g_trend = np.ones(len(close), dtype=np.float64)

    warm = np.isfinite(er) & np.isfinite(trend_ma)
    gate = g_er * g_vr * g_vpin * g_trend
    return np.where(warm, np.clip(gate, 0.0, 1.0), np.nan)


def compute_all_features(
    bars: dict[str, np.ndarray],
    alpha_p,
    btc_close: np.ndarray | None = None,
    long_only: bool = True,
    min_half_spread_bps: float = 2.0,
) -> dict[str, np.ndarray]:
    """Compute full causal indicator bundle from OHLCV + taker_buy + optional funding/basis arrays."""
    o = np.asarray(bars["open"], dtype=np.float64)
    h = np.asarray(bars["high"], dtype=np.float64)
    lo = np.asarray(bars["low"], dtype=np.float64)
    c = np.asarray(bars["close"], dtype=np.float64)
    v = np.asarray(bars["volume"], dtype=np.float64)
    tb = np.asarray(bars.get("taker_buy_volume", v * 0.5), dtype=np.float64)
    n = len(c)

    yz_vol = yang_zhang_vol(o, h, lo, c, alpha_p.yz_vol_window)
    cc_vol = realized_vol(c, alpha_p.yz_vol_window)
    # Fallback to cc_vol where yz_vol is zero/nan
    vol_bar = np.where(np.isfinite(yz_vol) & (yz_vol > 1e-8), yz_vol, cc_vol)
    vol_of_vol = _rolling_std(vol_bar, alpha_p.yz_vol_window, ddof=1)

    mom_fast, mom_med, mom_slow, mom_blend = multi_horizon_tsmom(
        c, vol_bar, alpha_p.mom_horizons, alpha_p.mom_horizon_weights
    )
    resid_mom, btc_beta = btc_residual_momentum(
        c, btc_close, vol_bar, alpha_p.btc_beta_window, alpha_p.resid_horizons
    )
    bo = donchian_position(h, lo, c, 48)
    ofi_z, vpin = structural_ofi_and_vpin(c, h, lo, v, tb, alpha_p.ofi_window, alpha_p.vpin_window)
    er = efficiency_ratio(c, alpha_p.er_window)
    vr = variance_ratio_persistence(c, alpha_p.vr_window)
    trend_ma = sma(c, alpha_p.trend_window)
    atr_arr = atr(h, lo, c, 14)

    measured_spread = bars.get("half_spread_bps")
    if measured_spread is not None and len(measured_spread) == n:
        half_spread = np.maximum(min_half_spread_bps, np.asarray(measured_spread, dtype=np.float64))
    else:
        half_spread = abdi_ranaldo_spread_bps(h, lo, c, 24, floor_bps=min_half_spread_bps)

    fr = bars.get("funding_rate")
    bs = bars.get("basis_bps")
    if fr is not None and len(fr) == n:
        fund_z, fund_tilt, basis_bps = funding_and_basis_features(
            fr, bs, alpha_p.funding_window, alpha_p.crowding_z_start
        )
    else:
        fund_z = np.zeros(n, dtype=np.float64)
        fund_tilt = np.zeros(n, dtype=np.float64)
        basis_bps = np.zeros(n, dtype=np.float64)

    gate = soft_regime_gate(
        c,
        er,
        vr,
        vpin,
        trend_ma,
        er_center=alpha_p.er_center,
        er_slope=alpha_p.er_slope,
        vpin_crash_threshold=alpha_p.vpin_crash_threshold,
        long_only=long_only,
    )
    dollar_vol = np.maximum(1.0, c * v)
    adv_usd = _rolling_mean(dollar_vol, 24)
    adv_usd = np.where(np.isfinite(adv_usd) & (adv_usd > 1.0), adv_usd, dollar_vol)

    return {
        "vol_bar": vol_bar,
        "cc_vol": cc_vol,
        "vol_of_vol": vol_of_vol,
        "mom_fast": mom_fast,
        "mom_med": mom_med,
        "mom_slow": mom_slow,
        "mom_blend": mom_blend,
        "resid_mom": resid_mom,
        "btc_beta": btc_beta,
        "breakout": bo,
        "ofi_z": ofi_z,
        "vpin": vpin,
        "er": er,
        "vr": vr,
        "trend_ma": trend_ma,
        "atr": atr_arr,
        "half_spread_bps": half_spread,
        "funding_z": fund_z,
        "funding_tilt": fund_tilt,
        "basis_bps": basis_bps,
        "regime_gate": gate,
        "adv_usd": adv_usd,
    }


def warmup_bars(alpha_p) -> int:
    return max(
        alpha_p.trend_window,
        max(alpha_p.mom_horizons),
        alpha_p.btc_beta_window + max(alpha_p.resid_horizons),
        alpha_p.yz_vol_window,
        alpha_p.er_window,
    ) + 4
