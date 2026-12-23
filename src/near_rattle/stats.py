"""Statistical honesty instruments: Circular Block Bootstrap CIs, Independent Decision
Clustering (N_eff), Bailey-Lopez de Prado Deflated Sharpe Ratio (DSR), Wilson Score CIs,
Probability of Backtest Overfitting (PBO), and Anytime-Valid E-Value Martingale Monitor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np

_NORM = NormalDist()
_EULER = 0.5772156649015329

# Cumulative trials ledger carrying over near-momentum-bot v2's 219 trials honestly
# + v3 trend pre-registered grid/ablation (20) + v4 market-neutral OU/GLFT grid & ablation (25)
# + v5 HF millisecond microstructure & 10-asset Unified PM experiments (22) = 286 trials.
V2_PRIOR_TRIALS = 219
V3_PRE_REGISTERED_TRIALS = 20
V4_ARB_PRE_REGISTERED_TRIALS = 25
V5_HF_AND_PORTFOLIO_TRIALS = 22
TRIALS_TRIED = V2_PRIOR_TRIALS + V3_PRE_REGISTERED_TRIALS + V4_ARB_PRE_REGISTERED_TRIALS + V5_HF_AND_PORTFOLIO_TRIALS


def skewness(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 3:
        return 0.0
    sd = float(x.std())
    if sd <= 1e-12:
        return 0.0
    m = float(x.mean())
    return float(((x - m) ** 3).mean() / (sd**3))


def kurtosis(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 4:
        return 3.0
    sd = float(x.std())
    if sd <= 1e-12:
        return 3.0
    m = float(x.mean())
    return float(((x - m) ** 4).mean() / (sd**4))


def _block_resample(x: np.ndarray, block: int, rng: np.random.Generator) -> np.ndarray:
    n = len(x)
    block = max(1, min(block, n))
    k = -(-n // block)
    starts = rng.integers(0, n, size=k)
    idx = (starts[:, None] + np.arange(block)).ravel()[:n] % n
    return x[idx]


def bootstrap_ci(
    x: np.ndarray,
    stat_fn,
    n_boot: int = 2000,
    block: int = 168,
    seed: int = 7,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return (0.0, 0.0, 0.0)
    point = float(stat_fn(x))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        boots[b] = float(stat_fn(_block_resample(x, block, rng)))
    lo, hi = np.percentile(boots, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return (point, float(lo), float(hi))


def sharpe_stat(bar_minutes: int):
    bpy = 365.0 * 24.0 * 60.0 / float(bar_minutes)
    s_bpy = math.sqrt(bpy)

    def _f(x: np.ndarray) -> float:
        sd = float(x.std())
        return float(x.mean() / sd * s_bpy) if sd > 1e-12 else 0.0

    return _f


def ann_return_stat(bar_minutes: int):
    bpy = 365.0 * 24.0 * 60.0 / float(bar_minutes)

    def _f(x: np.ndarray) -> float:
        if len(x) == 0:
            return 0.0
        clipped = np.clip(x, -0.999999, 10.0)
        return float(math.expm1(float(np.log1p(clipped).sum()) * bpy / len(x)))

    return _f


def max_drawdown_stat(x: np.ndarray) -> float:
    if len(x) == 0:
        return 0.0
    eq = np.cumprod(1.0 + x)
    return float((eq / np.maximum(np.maximum.accumulate(eq), 1e-12) - 1.0).min())


def wilson_ci(k: float, n: float, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval — never collapses to zero width on tiny samples."""
    if n <= 0:
        return (0.0, 1.0)
    z = _NORM.inv_cdf(1.0 - alpha / 2.0)
    phat = max(0.0, min(1.0, k / n))
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def expected_max_sharpe(n_trials: int, var_sharpe: float) -> float:
    """Bailey & Lopez de Prado (2014) eq. (5): E[max SR] under null."""
    if n_trials < 2 or var_sharpe <= 0.0:
        return 0.0
    n = float(n_trials)
    return math.sqrt(var_sharpe) * (
        (1.0 - _EULER) * _NORM.inv_cdf(1.0 - 1.0 / n)
        + _EULER * _NORM.inv_cdf(1.0 - 1.0 / (n * math.e))
    )


def deflated_sharpe(
    sr: float,
    n_obs: int,
    trial_sharpes,
    skew: float | None = None,
    kurt: float | None = None,
    n_trials: int | None = None,
) -> dict[str, float | int]:
    arr = np.asarray(list(trial_sharpes), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    nt = max(n_trials or 0, len(arr), 2)
    var_sh = float(arr.var(ddof=1)) if len(arr) > 1 else 0.0
    sr_star = expected_max_sharpe(nt, var_sh)
    if n_obs < 2:
        return {"dsr": 0.0, "sr_star": sr_star, "n_trials": nt, "var_sharpe": var_sh}
    g3 = 0.0 if skew is None else float(skew)
    g4 = 3.0 if kurt is None else float(kurt)
    denom = math.sqrt(max(1e-12, 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * (sr**2)))
    dsr = _NORM.cdf((sr - sr_star) * math.sqrt(n_obs - 1) / denom)
    return {
        "dsr": float(dsr),
        "sr_star": float(sr_star),
        "n_trials": int(nt),
        "var_sharpe": float(var_sh),
    }


def compute_pbo(is_scores: np.ndarray, oos_scores: np.ndarray) -> dict[str, float | list[float]]:
    """Probability of Backtest Overfitting (Bailey et al. 2017).

    `is_scores` and `oos_scores` have shape (n_splits, n_configs).
    For each split s, finds c* = argmax_c is_scores[s, c], computes relative OOS rank
    w_bar in (0, 1), logit lambda = log(w_bar / (1 - w_bar)), and PBO = P(lambda <= 0).
    """
    is_m = np.asarray(is_scores, dtype=np.float64)
    oos_m = np.asarray(oos_scores, dtype=np.float64)
    if is_m.ndim != 2 or is_m.shape[0] == 0 or is_m.shape[1] < 2:
        return {"pbo": 1.0, "median_logit": 0.0, "logits": [], "n_splits": 0}
    n_splits, n_cfg = is_m.shape
    logits: list[float] = []
    under_median = 0
    for s in range(n_splits):
        best_c = int(np.argmax(is_m[s]))
        oos_row = oos_m[s]
        # Rank of best_c among n_cfg OOS scores (1-indexed, tie-averaged)
        less = float(np.sum(oos_row < oos_row[best_c]))
        eq = float(np.sum(oos_row == oos_row[best_c]))
        rank = less + 0.5 * eq
        w_bar = (rank + 0.5) / (n_cfg + 1.0)
        w_bar = max(1e-6, min(1.0 - 1e-6, w_bar))
        lam = math.log(w_bar / (1.0 - w_bar))
        logits.append(lam)
        if lam <= 0.0:
            under_median += 1
    pbo = under_median / float(n_splits)
    return {
        "pbo": float(pbo),
        "median_logit": float(np.median(logits)),
        "logits": [round(x, 4) for x in logits],
        "n_splits": int(n_splits),
    }


def evalue_monitor(returns: np.ndarray, mu0: float = 0.0, max_bet: float = 0.5) -> dict[str, float | list[float]]:
    """Anytime-valid sequential betting-martingale e-process (Ramdas et al. 2023).

    Tests H0: E[r_t] <= mu0 with valid Type-I error <= 1 / E_t at ANY stopping time.
    Uses causal predictable plug-in Kelly bet fraction lambda_t based strictly on past data.
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return {"e_value": 1.0, "max_e_value": 1.0, "reject_05": False, "path": [1.0]}

    e_val = 1.0
    max_e = 1.0
    path = [1.0]
    sum_x = 0.0
    sum_x2 = 0.0
    for idx, val in enumerate(r):
        x = float(val - mu0)
        # Predictable bet fraction using strictly past observations [0..idx-1]
        if idx >= 5 and sum_x2 > 1e-12:
            lam = max(0.0, min(max_bet, (sum_x / idx) / (sum_x2 / idx + 1e-6)))
        else:
            lam = 0.0
        # Bounded factor so wealth stays positive
        step = max(0.05, 1.0 + lam * max(-0.95, min(0.95, x * 20.0)))
        e_val *= step
        max_e = max(max_e, e_val)
        path.append(round(e_val, 4))
        sum_x += x
        sum_x2 += x * x

    return {
        "e_value": float(e_val),
        "max_e_value": float(max_e),
        "reject_05": bool(max_e >= 20.0),  # Ville's inequality: P(sup E_t >= 1/alpha) <= alpha
        "path": path[-200:],
    }


@dataclass
class DecisionClusters:
    clusters: list[list] = field(default_factory=list)

    @property
    def n_eff(self) -> int:
        return len(self.clusters)

    def cluster_pnls(self, scale: float = 1.0) -> np.ndarray:
        return np.array([sum(t.weighted_net for t in c) * scale for c in self.clusters], dtype=np.float64)


def decision_clusters(trades) -> DecisionClusters:
    ordered = sorted(trades, key=lambda t: (t.entry_ts, t.exit_ts))
    clusters: list[list] = []
    for t in ordered:
        if clusters and t.entry_ts <= max(u.exit_ts for u in clusters[-1]):
            clusters[-1].append(t)
        else:
            clusters.append([t])
    return DecisionClusters(clusters)
