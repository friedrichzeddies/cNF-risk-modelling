"""Common interfaces so flow models and classical baselines are interchangeable."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class UnconditionalDensity(Protocol):
    """A model of the marginal return distribution p(r)."""

    def log_prob(self, returns: np.ndarray) -> np.ndarray:
        """Pointwise log-density of returns (original scale)."""
        ...

    def sample(self, n_samples: int) -> np.ndarray:
        """Draw samples from the distribution (original scale)."""
        ...


@runtime_checkable
class ConditionalDensity(Protocol):
    """A model of p(r_{t+1} | context) with a fixed context window."""

    window_size: int

    def log_prob(self, returns: np.ndarray, contexts: np.ndarray) -> np.ndarray:
        """Pointwise conditional log-density (original scale)."""
        ...

    def sample(
        self, contexts: np.ndarray, n_samples_per_context: int = 1
    ) -> np.ndarray:
        """Sample next returns; returns shape (n_contexts, n_samples_per_context)."""
        ...
