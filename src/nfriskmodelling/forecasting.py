"""Multi-step-ahead simulation from a conditional density model.

The model predicts one step ahead, p(r_{t+1} | window). To simulate H steps
into the future we iteratively sample a return and slide it into the context
window (a "plug-in" simulation). Note this propagates sampling noise, so paths
quickly revert toward the marginal distribution — the honest use case is
uncertainty quantification (fan charts), not directional prediction.
"""

from __future__ import annotations

import numpy as np

from nfriskmodelling.models.protocols import ConditionalDensity


def simulate_return_paths(
    model: ConditionalDensity,
    context: np.ndarray,
    *,
    horizon: int,
    n_paths: int,
    seed: int | None = 0,
) -> np.ndarray:
    """Simulate ``n_paths`` trajectories of ``horizon`` future returns.

    Parameters
    ----------
    model : conditional density with attribute ``window_size``
    context : trailing returns, at least ``window_size`` long (uses the last
        ``window_size`` values)
    horizon : number of steps to simulate
    n_paths : number of trajectories
    seed : if not None, seeds torch's RNG (flow sampling) for reproducibility

    Returns
    -------
    np.ndarray of shape (n_paths, horizon) with simulated log returns.
    """
    if horizon < 1 or n_paths < 1:
        msg = "horizon and n_paths must be >= 1"
        raise ValueError(msg)
    w = model.window_size
    ctx = np.asarray(context, dtype=np.float64).reshape(-1)
    if ctx.size < w:
        msg = f"context must contain at least window_size={w} values"
        raise ValueError(msg)

    if seed is not None:
        np.random.seed(seed)  # reproducibility for numpy-based baselines
        try:
            import torch

            torch.manual_seed(seed)
        except ImportError:  # pragma: no cover - torch ships with normflows
            pass

    current = np.repeat(ctx[-w:][None, :], n_paths, axis=0)  # (n_paths, w)
    paths = np.empty((n_paths, horizon), dtype=np.float64)
    for h in range(horizon):
        drawn = np.asarray(
            model.sample(current, n_samples_per_context=1), dtype=np.float64
        )
        drawn = drawn.reshape(current.shape[0], -1)[:, 0]
        paths[:, h] = drawn
        current = np.roll(current, -1, axis=1)
        current[:, -1] = drawn
    return paths


def price_paths_from_returns(
    start_price: float, return_paths: np.ndarray
) -> np.ndarray:
    """Convert simulated log-return paths to price paths.

    Returns an array of shape (n_paths, horizon + 1) whose first column is
    ``start_price`` and column h is the price after h steps.
    """
    rp = np.asarray(return_paths, dtype=np.float64)
    if rp.ndim != 2:
        msg = "return_paths must be 2D (n_paths, horizon)"
        raise ValueError(msg)
    if start_price <= 0:
        msg = "start_price must be positive"
        raise ValueError(msg)
    cum = np.concatenate([np.zeros((rp.shape[0], 1)), np.cumsum(rp, axis=1)], axis=1)
    return start_price * np.exp(cum)
