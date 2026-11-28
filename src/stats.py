"""Statistics with the locked definitions.

Loss for every test, ratio, interval, ranking and confidence set: the squared h-day return error
    e2 = (r_true - r_hat)^2        (= squared price error divided by the squared origin price)
Price-space metrics (MAE, RMSE, sMAPE, MAPE) are descriptive only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import config as C

# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------


def sq_err(r_true, r_hat) -> np.ndarray:
    return (np.asarray(r_true, dtype=float) - np.asarray(r_hat, dtype=float)) ** 2


def price_metrics(p_origin, p_target, r_hat) -> dict:
    p_origin, p_target, r_hat = (np.asarray(a, dtype=float) for a in (p_origin, p_target, r_hat))
    pred = p_origin * (1.0 + r_hat)
    e = p_target - pred
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "sMAPE": float(100.0 * np.mean(2.0 * np.abs(e) / (np.abs(p_target) + np.abs(pred)))),
            "MAPE": float(100.0 * np.mean(np.abs(e) / np.abs(p_target)))}


# ---------------------------------------------------------------------------------------------
# Long-run variance, Diebold-Mariano (HLN), Clark-West
# ---------------------------------------------------------------------------------------------
def _autocov(dc: np.ndarray, k: int) -> float:
    T = len(dc)
    return float(np.dot(dc[k:], dc[:T - k]) / T)


def long_run_var(x: np.ndarray, lags: int) -> tuple[float, bool]:
    """Variance of sqrt(T) * mean(x) with `lags` autocovariances beyond lag 0 (rectangular window); if that is
    not positive, the Bartlett window is used instead (always non-negative). Returns (value, bartlett_used)."""
    xc = x - x.mean()
    g = [_autocov(xc, k) for k in range(lags + 1)]
    v = g[0] + 2.0 * sum(g[1:])
    if v > 0:
        return v, False
    vb = g[0] + 2.0 * sum((1.0 - k / (lags + 1.0)) * g[k] for k in range(1, lags + 1))
    return vb, True


def dm_hln(loss_a, loss_b, h: int) -> dict:
    """One-sided Diebold-Mariano test with the Harvey-Leybourne-Newbold correction.
    H0: equal expected loss.  H1: A has LOWER expected loss than B (so a small p-value supports A).
    Long-run variance at lag h-1, correction factor sqrt((T+1-2h+h(h-1)/T)/T), critical values from t(T-1)."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    T = len(d)
    dbar = float(d.mean())
    lrv, fallback = long_run_var(d, h - 1)
    if not np.isfinite(lrv) or lrv <= 0:
        return {"stat": np.nan, "p": np.nan, "dbar": dbar, "n": T, "bartlett": fallback}
    dm = dbar / np.sqrt(lrv / T)
    stat = dm * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return {"stat": float(stat), "p": float(sps.t.cdf(stat, df=T - 1)), "dbar": dbar, "n": T, "bartlett": fallback}


def clark_west(r_true, r_small, r_large, h: int) -> dict:
    """Clark-West (2007) test for nested information sets: model `large` uses everything model `small` uses.
    f = e_small^2 - e_large^2 + (r_small - r_large)^2 ; H1: mean(f) > 0 (the larger information set helps).
    Standard normal reference, long-run variance at lag h-1. Supplementary check, not a decision rule."""
    y, a, b = (np.asarray(v, dtype=float) for v in (r_true, r_small, r_large))
    f = (y - a) ** 2 - (y - b) ** 2 + (a - b) ** 2
    T = len(f)
    lrv, fallback = long_run_var(f, h - 1)
    if not np.isfinite(lrv) or lrv <= 0:
        return {"stat": np.nan, "p": np.nan, "n": T}
    stat = float(f.mean() / np.sqrt(lrv / T))
    return {"stat": stat, "p": float(1.0 - sps.norm.cdf(stat)), "n": T, "bartlett": fallback}


# ---------------------------------------------------------------------------------------------
# Benjamini-Hochberg
# ---------------------------------------------------------------------------------------------
def bh(p, q: float = C.BH_Q) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg step-up. NaN p-values count as 1 (never rejected) but stay in the family size.
    Returns (reject, adjusted p-values / q-values)."""
    p = np.asarray(p, dtype=float).copy()
    p[~np.isfinite(p)] = 1.0
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    below = ranked <= q * (np.arange(1, m + 1) / m)
    k = int(np.max(np.where(below)[0])) + 1 if below.any() else 0
    reject = np.zeros(m, dtype=bool)
    reject[order[:k]] = True
    adj_sorted = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.minimum(adj_sorted, 1.0)
    return reject, adj


# ---------------------------------------------------------------------------------------------
# Moving-block bootstrap: one set of resamples per (n, block), shared by every cell
# ---------------------------------------------------------------------------------------------
_W_CACHE: dict = {}


def block_weights(n: int, block: int, B: int | None = None, seed: int = 20260101) -> np.ndarray:
    """B x n matrix of bootstrap weights (counts / n; every row sums to 1). Moving blocks of length `block`
    (overlapping, uniform start), ceil(n/block) blocks, truncated to n observations. The SAME matrix is used
    for every model, design and statistic that shares the test dates, so differences between cells are
    bootstrapped on identical resamples."""
    B = C.BOOT_B if B is None else int(B)
    key = (n, block, B, seed)
    if key in _W_CACHE:
        return _W_CACHE[key]
    block = max(1, min(int(block), n))
    rng = np.random.default_rng(seed + 1000 * block + n)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n]
    flat = (np.arange(B)[:, None] * n + idx).ravel()
    W = np.bincount(flat, minlength=B * n).reshape(B, n).astype(np.float64) / n
    if len(_W_CACHE) > 12:
        _W_CACHE.clear()
    _W_CACHE[key] = W
    return W


def block_len(h: int) -> int:
    return max(int(h), C.BLOCK_MIN)


def percentile_ci(x, level: float = 0.95) -> tuple[float, float]:
    a = (1.0 - level) / 2.0
    lo, hi = np.nanquantile(np.asarray(x, dtype=float), [a, 1.0 - a])
    return float(lo), float(hi)


def ratio_with_ci(loss_num, loss_den, W) -> dict:
    """MSE ratio (num / den) with a 95 % block-bootstrap interval."""
    num, den = np.asarray(loss_num, dtype=float), np.asarray(loss_den, dtype=float)
    est = float(num.mean() / den.mean())
    bs = (W @ num) / (W @ den)
    lo, hi = percentile_ci(bs)
    return {"ratio": est, "lo": lo, "hi": hi}


def median_ratio_with_ci(L_num: np.ndarray, L_den: np.ndarray, W) -> dict:
    """L_num, L_den: n x k loss matrices of the same k models. Median across models of the MSE ratios, with a
    95 % block-bootstrap interval (the same resample is applied to every model, then the median is taken)."""
    est = float(np.median(L_num.mean(axis=0) / L_den.mean(axis=0)))
    bs = np.median((W @ L_num) / (W @ L_den), axis=1)
    lo, hi = percentile_ci(bs)
    return {"median_ratio": est, "lo": lo, "hi": hi}


# ---------------------------------------------------------------------------------------------
# Model Confidence Set (Hansen, Lunde and Nason, 2011), Tmax statistic
# ---------------------------------------------------------------------------------------------
def mcs_tmax(L: np.ndarray, names: list, W: np.ndarray, alpha: float = C.MCS_ALPHA) -> dict:
    """L: n x m matrix of losses. W: B x n block-bootstrap weights. Sequential elimination of the model with the
    largest standardised excess loss until the equal-predictive-ability hypothesis is no longer rejected.
    Returns the surviving set and an MCS p-value for every model (running maximum along the elimination path)."""
    L = np.asarray(L, dtype=float)
    n, m = L.shape
    Lbar = L.mean(axis=0)
    Mb = W @ L                                              # B x m bootstrap means
    active = list(range(m))
    pvals = np.full(m, np.nan)
    running = 0.0
    order = []
    while True:
        k = len(active)
        if k == 1:
            pvals[active[0]] = 1.0
            break
        a = np.array(active)
        d = Lbar[a] - Lbar[a].mean()
        db = Mb[:, a] - Mb[:, a].mean(axis=1, keepdims=True)
        sd = db.std(axis=0, ddof=1)
        sd[sd < 1e-300] = 1e-300
        t = d / sd
        tmax = t.max()
        tstar = ((db - d[None, :]) / sd[None, :]).max(axis=1)
        p = float(np.mean(tstar >= tmax))
        running = max(running, p)
        if p < alpha:
            worst = a[int(np.argmax(t))]
            pvals[worst] = running
            order.append(names[worst])
            active.remove(worst)
        else:
            for i in active:
                pvals[i] = running
            break
    return {"members": [names[i] for i in active], "size": len(active), "pvalues": dict(zip(names, pvals)),
            "eliminated_in_order": order}


# ---------------------------------------------------------------------------------------------
# Two-way ANOVA without interaction on log MSE
# ---------------------------------------------------------------------------------------------
def anova_shares(Y: np.ndarray) -> dict:
    """Y: a x b matrix (a designs x b models) of log MSE (or a batch: ... x a x b). Sums of squares of the two main
    effects and the remainder (interaction + noise, not separable without replication), as shares of the total."""
    Y = np.asarray(Y, dtype=float)
    a, b = Y.shape[-2:]
    g = Y.mean(axis=(-2, -1), keepdims=True)
    row = Y.mean(axis=-1, keepdims=True)
    col = Y.mean(axis=-2, keepdims=True)
    ss_d = b * ((row - g) ** 2).sum(axis=(-2, -1))
    ss_m = a * ((col - g) ** 2).sum(axis=(-2, -1))
    ss_t = ((Y - g) ** 2).sum(axis=(-2, -1))
    return {"design": ss_d / ss_t, "model": ss_m / ss_t, "residual": 1.0 - (ss_d + ss_m) / ss_t,
            "ss_design": ss_d, "ss_model": ss_m, "ss_total": ss_t}


def anova_shares_ci(L: np.ndarray, a: int, b: int, W: np.ndarray) -> dict:
    """L: n x (a*b) loss matrix ordered design-major (design 1 models 1..b, design 2 models 1..b, ...).
    Point estimate on the full test sample, 95 % interval from the block bootstrap of the test dates."""
    est = anova_shares(np.log(L.mean(axis=0)).reshape(a, b))
    Mb = W @ L
    bs = anova_shares(np.log(Mb).reshape(-1, a, b))
    out = {}
    for k in ("design", "model", "residual"):
        lo, hi = percentile_ci(bs[k])
        out[k] = {"share": float(est[k]), "lo": lo, "hi": hi}
    return out


# ---------------------------------------------------------------------------------------------
# Ranking helpers
# ---------------------------------------------------------------------------------------------
def ranks(values: pd.Series) -> pd.Series:
    """1 = smallest value (best); ties share the average rank."""
    return values.rank(method="average", ascending=True)


def spearman(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(sps.spearmanr(a, b).statistic)
