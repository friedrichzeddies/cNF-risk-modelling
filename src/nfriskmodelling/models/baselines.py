"""Classical baseline density models for comparison against normalizing flows.

All baselines operate in the original return scale and expose the same
interface as the flow wrappers, so evaluation code can treat them uniformly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from sklearn.mixture import GaussianMixture


def _as_1d(returns: np.ndarray) -> np.ndarray:
    arr = np.asarray(returns, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(arr)):
        msg = "returns must be finite"
        raise ValueError(msg)
    return arr


@dataclass
class GaussianBaseline:
    """Single Gaussian fitted by maximum likelihood."""

    mean: float = 0.0
    std: float = 1.0

    def fit(self, returns: np.ndarray) -> GaussianBaseline:
        arr = _as_1d(returns)
        self.mean = float(arr.mean())
        self.std = float(arr.std(ddof=1))
        if self.std < 1e-12:
            msg = "degenerate returns: zero variance"
            raise ValueError(msg)
        return self

    def log_prob(self, returns: np.ndarray) -> np.ndarray:
        arr = _as_1d(returns)
        return stats.norm.logpdf(arr, loc=self.mean, scale=self.std)

    def sample(self, n_samples: int) -> np.ndarray:
        # Legacy global RNG so np.random.seed(...) makes sampling reproducible.
        return np.random.normal(self.mean, self.std, size=n_samples)


@dataclass
class GMMBaseline:
    """Gaussian mixture model with a configurable number of components."""

    n_components: int = 3
    _gmm: GaussianMixture | None = None

    def fit(self, returns: np.ndarray) -> GMMBaseline:
        arr = _as_1d(returns).reshape(-1, 1)
        gmm = GaussianMixture(
            n_components=self.n_components,
            covariance_type="full",
            reg_covar=1e-6,
            max_iter=500,
            random_state=0,
        )
        gmm.fit(arr)
        self._gmm = gmm
        return self

    def _check_fitted(self) -> GaussianMixture:
        if self._gmm is None:
            msg = "GMMBaseline must be fitted before use"
            raise RuntimeError(msg)
        return self._gmm

    def log_prob(self, returns: np.ndarray) -> np.ndarray:
        arr = _as_1d(returns).reshape(-1, 1)
        return self._check_fitted().score_samples(arr)

    def sample(self, n_samples: int) -> np.ndarray:
        samples, _ = self._check_fitted().sample(n_samples)
        return samples.reshape(-1)


@dataclass
class HistoricalSimulationBaseline:
    """Empirical distribution of the training returns (bootstrap)."""

    _returns: np.ndarray | None = None

    def fit(self, returns: np.ndarray) -> HistoricalSimulationBaseline:
        self._returns = _as_1d(returns)
        return self

    def log_prob(self, returns: np.ndarray) -> np.ndarray:
        """Kernel-smoothed empirical log-density (Gaussian KDE)."""
        train = self._train()
        arr = _as_1d(returns)
        kde = stats.gaussian_kde(train)
        return kde.logpdf(arr)

    def sample(self, n_samples: int) -> np.ndarray:
        train = self._train()
        idx = np.random.randint(0, train.size, size=n_samples)
        return train[idx]

    def _train(self) -> np.ndarray:
        if self._returns is None:
            msg = "HistoricalSimulationBaseline must be fitted before use"
            raise RuntimeError(msg)
        return self._returns


@dataclass
class RollingHistoricalBaseline:
    """Conditional baseline: empirical quantiles of the trailing window."""

    window_size: int = 20

    def fit(self, returns: np.ndarray) -> RollingHistoricalBaseline:
        if _as_1d(returns).size <= self.window_size:
            msg = "not enough data for the rolling window"
            raise ValueError(msg)
        return self

    def log_prob(self, returns: np.ndarray, contexts: np.ndarray) -> np.ndarray:
        """Gaussian KDE over each context window, evaluated at the target."""
        targets = _as_1d(returns)
        ctx = np.atleast_2d(np.asarray(contexts, dtype=np.float64))
        if targets.size != ctx.shape[0]:
            msg = "returns and contexts must align"
            raise ValueError(msg)
        out = np.empty(targets.size, dtype=np.float64)
        for i, (c, y) in enumerate(zip(ctx, targets)):
            kde = stats.gaussian_kde(c)
            out[i] = kde.logpdf(y)[0]
        return out

    def sample(
        self, contexts: np.ndarray, n_samples_per_context: int = 1
    ) -> np.ndarray:
        ctx = np.atleast_2d(np.asarray(contexts, dtype=np.float64))
        out = np.empty((ctx.shape[0], n_samples_per_context), dtype=np.float64)
        for i, c in enumerate(ctx):
            idx = np.random.randint(0, c.size, size=n_samples_per_context)
            out[i] = c[idx]
        return out


@dataclass
class RollingGaussianBaseline:
    """Conditional Gaussian: mean/std estimated from the trailing window."""

    window_size: int = 20

    def fit(self, returns: np.ndarray) -> RollingGaussianBaseline:
        if _as_1d(returns).size <= self.window_size:
            msg = "not enough data for the rolling window"
            raise ValueError(msg)
        return self

    def _params(self, contexts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ctx = np.atleast_2d(np.asarray(contexts, dtype=np.float64))
        mean = ctx.mean(axis=1)
        std = ctx.std(axis=1, ddof=1)
        std = np.where(std < 1e-12, 1e-12, std)
        return mean, std

    def log_prob(self, returns: np.ndarray, contexts: np.ndarray) -> np.ndarray:
        targets = _as_1d(returns)
        mean, std = self._params(contexts)
        if targets.size != mean.size:
            msg = "returns and contexts must align"
            raise ValueError(msg)
        return stats.norm.logpdf(targets, loc=mean, scale=std)

    def sample(
        self, contexts: np.ndarray, n_samples_per_context: int = 1
    ) -> np.ndarray:
        mean, std = self._params(contexts)
        return np.random.normal(
            mean[:, None], std[:, None], size=(mean.size, n_samples_per_context)
        )
