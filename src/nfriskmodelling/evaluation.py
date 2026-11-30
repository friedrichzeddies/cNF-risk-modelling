"""Evaluation: likelihood comparison and rolling VaR/ES backtesting."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nfriskmodelling.models.protocols import ConditionalDensity, UnconditionalDensity
from nfriskmodelling.risk.metrics import (
    christoffersen_test,
    kupiec_test,
    violation_rate,
)


def mean_log_likelihood(model: UnconditionalDensity, returns: np.ndarray) -> float:
    """Mean pointwise log-likelihood of returns under an unconditional model."""
    ll = np.asarray(model.log_prob(returns), dtype=np.float64).reshape(-1)
    return float(ll.mean())


def compare_unconditional(
    models: dict[str, UnconditionalDensity],
    returns: np.ndarray,
) -> pd.DataFrame:
    """Table of mean log-likelihood per model (higher is better)."""
    rows = [
        {"model": name, "mean_log_likelihood": mean_log_likelihood(m, returns)}
        for name, m in models.items()
    ]
    df = pd.DataFrame(rows).sort_values("mean_log_likelihood", ascending=False)
    return df.reset_index(drop=True)


def make_windows(
    returns: np.ndarray, window_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sliding context windows and next-step targets from a raw return series."""
    arr = np.asarray(returns, dtype=np.float64).reshape(-1)
    if arr.size <= window_size:
        msg = "not enough data for window"
        raise ValueError(msg)
    contexts = np.stack(
        [arr[i : i + window_size] for i in range(arr.size - window_size)]
    )
    targets = arr[window_size:]
    return contexts, targets


@dataclass
class RollingRiskResult:
    """Per-model rolling VaR/ES forecasts and realized returns."""

    index: np.ndarray
    realized: np.ndarray
    forecasts: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)


def rolling_risk_evaluation(
    models: dict[str, ConditionalDensity],
    returns: np.ndarray,
    *,
    alpha: float = 0.05,
    n_samples: int = 2000,
    seed: int | None = 0,
) -> RollingRiskResult:
    """One-step-ahead rolling VaR/ES for each conditional model.

    For every t >= window_size, each model samples the predictive distribution
    of r_{t+1} given the trailing window and we record VaR/ES at level alpha.
    """
    returns = np.asarray(returns, dtype=np.float64).reshape(-1)
    if seed is not None:
        np.random.seed(seed)  # reproducibility for numpy-based baselines
        try:
            import torch

            torch.manual_seed(seed)
        except ImportError:  # pragma: no cover - torch ships with normflows
            pass
    windows = {name: m.window_size for name, m in models.items()}
    max_window = max(windows.values())
    contexts, targets = make_windows(returns, max_window)

    # Align all models on the largest window: truncate contexts per model.
    realized = targets
    idx = np.arange(max_window, returns.size)

    forecasts: dict[str, dict[str, np.ndarray]] = {}
    for name, model in models.items():
        w = windows[name]
        ctx = np.stack(
            [returns[i : i + w] for i in range(max_window - w, returns.size - w)]
        )
        samples = np.asarray(model.sample(ctx, n_samples_per_context=n_samples))
        samples = samples.reshape(ctx.shape[0], n_samples)
        losses = -samples
        var = np.quantile(losses, 1.0 - alpha, axis=1)
        tail_mask = losses >= var[:, None]
        tail = np.where(tail_mask, losses, np.nan)
        es = np.nanmean(tail, axis=1)
        es = np.where(np.isnan(es), var, es)
        forecasts[name] = {"var": var, "es": es}
    return RollingRiskResult(index=idx, realized=realized, forecasts=forecasts)


def backtest_summary(
    result: RollingRiskResult,
    *,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Violation rate, Kupiec and Christoffersen tests per model."""
    rows = []
    for name, fc in result.forecasts.items():
        var = fc["var"]
        rows.append(
            {
                "model": name,
                "alpha": alpha,
                "violation_rate": violation_rate(result.realized, var, alpha),
                **kupiec_test(result.realized, var, alpha),
                **{
                    f"christoffersen_{k}": v
                    for k, v in christoffersen_test(result.realized, var).items()
                },
            }
        )
    return pd.DataFrame(rows)


def per_day_frame(result: RollingRiskResult, model_name: str) -> pd.DataFrame:
    """Day-by-day realized returns, VaR/ES and violation flags for one model."""
    if model_name not in result.forecasts:
        msg = f"unknown model {model_name!r}; have {list(result.forecasts)}"
        raise KeyError(msg)
    fc = result.forecasts[model_name]
    return pd.DataFrame(
        {
            "realized": result.realized,
            "var": fc["var"],
            "es": fc["es"],
            "violation": result.realized < -fc["var"],
        },
        index=pd.Index(result.index, name="t"),
    )
