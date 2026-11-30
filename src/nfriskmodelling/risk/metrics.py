"""Risk measures and backtesting utilities.

Conventions
-----------
Returns ``r`` are simple/log returns. Loss is ``-r``. VaR at level ``alpha``
is the ``alpha``-quantile of the loss distribution, reported as a positive
number. A violation occurs when the realized return falls below ``-VaR``.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _as_1d(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        msg = "empty input"
        raise ValueError(msg)
    return arr


def value_at_risk(samples: np.ndarray, alpha: float = 0.05) -> float:
    """VaR at level alpha, reported as a positive loss number.

    VaR_alpha = -quantile(returns, alpha) = quantile(losses, 1 - alpha).
    """
    if not 0.0 < alpha < 1.0:
        msg = "alpha must be in (0, 1)"
        raise ValueError(msg)
    losses = -_as_1d(samples)
    return float(np.quantile(losses, 1.0 - alpha))


def expected_shortfall(samples: np.ndarray, alpha: float = 0.05) -> float:
    """ES: expected loss given that the loss exceeds VaR."""
    if not 0.0 < alpha < 1.0:
        msg = "alpha must be in (0, 1)"
        raise ValueError(msg)
    losses = -_as_1d(samples)
    var = np.quantile(losses, 1.0 - alpha)
    tail = losses[losses >= var]
    if tail.size == 0:
        return float(var)
    return float(tail.mean())


def violation_rate(
    returns: np.ndarray, var_forecasts: np.ndarray, alpha: float = 0.05
) -> float:
    """Empirical fraction of returns below -VaR (target: alpha)."""
    r = _as_1d(returns)
    v = _as_1d(var_forecasts)
    if r.size != v.size:
        msg = "returns and var_forecasts must have equal length"
        raise ValueError(msg)
    return float(np.mean(r < -v))


def kupiec_test(
    returns: np.ndarray, var_forecasts: np.ndarray, alpha: float = 0.05
) -> dict[str, float]:
    """Kupiec proportion-of-failures (POF) likelihood-ratio test.

    H0: violation rate equals alpha. Returns the LR statistic and two-sided p-value.
    """
    r = _as_1d(returns)
    v = _as_1d(var_forecasts)
    if r.size != v.size:
        msg = "returns and var_forecasts must have equal length"
        raise ValueError(msg)
    n = r.size
    x = int(np.sum(r < -v))
    p = x / n if n else 0.0
    if x == 0 or x == n:
        # LR undefined at the boundary; report statistic as +inf with p-value 0/1.
        lr = float("inf")
        pval = 0.0 if (x == n and alpha < 0.5) or (x == 0 and alpha > 0.5) else 1.0
        return {
            "n": float(n),
            "violations": float(x),
            "rate": p,
            "lr_stat": lr,
            "p_value": pval,
        }
    ll_null = x * np.log(alpha) + (n - x) * np.log(1.0 - alpha)
    ll_alt = x * np.log(p) + (n - x) * np.log(1.0 - p)
    lr = -2.0 * (ll_null - ll_alt)
    pval = float(stats.chi2.sf(lr, df=1))
    return {
        "n": float(n),
        "violations": float(x),
        "rate": p,
        "lr_stat": float(lr),
        "p_value": pval,
    }


def christoffersen_test(
    returns: np.ndarray, var_forecasts: np.ndarray
) -> dict[str, float]:
    """Christoffersen independence test on the violation sequence (H0: no clustering)."""
    r = _as_1d(returns)
    v = _as_1d(var_forecasts)
    if r.size != v.size:
        msg = "returns and var_forecasts must have equal length"
        raise ValueError(msg)
    exc = (r < -v).astype(int)
    n = exc.size
    if n < 2:
        msg = "need at least 2 observations"
        raise ValueError(msg)
    n00 = int(np.sum((exc[:-1] == 0) & (exc[1:] == 0)))
    n01 = int(np.sum((exc[:-1] == 0) & (exc[1:] == 1)))
    n10 = int(np.sum((exc[:-1] == 1) & (exc[1:] == 0)))
    n11 = int(np.sum((exc[:-1] == 1) & (exc[1:] == 1)))
    denom = (n00 + n01) * (n01 + n11) * (n00 + n10) * (n10 + n11)
    if denom == 0 or (n01 + n11) == 0 or (n10 + n11) == 0:
        return {"lr_stat": float("nan"), "p_value": float("nan")}
    p01 = n01 / (n00 + n01)
    p11 = n11 / (n10 + n11)
    p = (n01 + n11) / (n - 1)

    def _xlogy(x: float, q: float) -> float:
        # 0 * log(0) := 0 by convention
        return x * np.log(q) if x > 0 and q > 0 else 0.0

    ll_ind = _xlogy(n00 + n10, 1 - p) + _xlogy(n01 + n11, p)
    ll_alt = (
        _xlogy(n00, 1 - p01)
        + _xlogy(n01, p01)
        + _xlogy(n10, 1 - p11)
        + _xlogy(n11, p11)
    )
    lr = -2.0 * (ll_ind - ll_alt)
    pval = float(stats.chi2.sf(lr, df=1))
    return {"lr_stat": float(lr), "p_value": pval}
