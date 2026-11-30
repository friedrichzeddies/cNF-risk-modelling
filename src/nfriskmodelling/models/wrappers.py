"""Adapters that expose trained flow artifacts through the baseline protocols."""

from __future__ import annotations

import numpy as np
import torch

from nfriskmodelling.models.conditional_flow import (
    ConditionalFlowArtifacts,
    conditional_log_likelihood,
    sample_next_returns,
)
from nfriskmodelling.models.unconditional_flow import (
    UnconditionalFlowArtifacts,
    log_likelihood,
    sample_returns,
)


class FlowDensity:
    """UnconditionalDensity adapter around a trained unconditional flow."""

    def __init__(
        self, artifacts: UnconditionalFlowArtifacts, device: str | torch.device = "cpu"
    ) -> None:
        self.artifacts = artifacts
        self.device = device

    def log_prob(self, returns: np.ndarray) -> np.ndarray:
        return log_likelihood(
            self.artifacts.model,
            returns,
            mean=self.artifacts.mean,
            std=self.artifacts.std,
            device=self.device,
        )

    def sample(self, n_samples: int) -> np.ndarray:
        return sample_returns(
            self.artifacts.model,
            n_samples,
            mean=self.artifacts.mean,
            std=self.artifacts.std,
            device=self.device,
        )


class ConditionalFlowDensity:
    """ConditionalDensity adapter around a trained conditional flow."""

    def __init__(
        self, artifacts: ConditionalFlowArtifacts, device: str | torch.device = "cpu"
    ) -> None:
        self.artifacts = artifacts
        self.device = device
        self.window_size = artifacts.window_size

    def log_prob(self, returns: np.ndarray, contexts: np.ndarray) -> np.ndarray:
        arr = np.asarray(returns, dtype=np.float32).reshape(-1)
        # Rebuild aligned pairs from a combined series is the caller's job;
        # here we evaluate pointwise given aligned targets/contexts.
        ctx = np.asarray(contexts, dtype=np.float32)
        if ctx.ndim == 1:
            ctx = ctx.reshape(1, -1)
        targets_std = (arr - self.artifacts.mean) / self.artifacts.std
        ctx_std = (ctx - self.artifacts.mean) / self.artifacts.std
        x = torch.from_numpy(targets_std).unsqueeze(1).to(self.device)
        c = torch.from_numpy(ctx_std).to(self.device)
        model = self.artifacts.model.to(self.device)
        with torch.no_grad():
            logp = model.log_prob(x, context=c).cpu().numpy().reshape(-1)
        return logp - np.log(self.artifacts.std)

    def sample(
        self, contexts: np.ndarray, n_samples_per_context: int = 1
    ) -> np.ndarray:
        ctx = np.asarray(contexts, dtype=np.float32)
        if ctx.ndim == 1:
            ctx = ctx.reshape(1, -1)
        return sample_next_returns(
            self.artifacts.model,
            ctx,
            n_samples=int(n_samples_per_context),
            mean=self.artifacts.mean,
            std=self.artifacts.std,
            device=self.device,
        )


def conditional_log_likelihood_series(
    artifacts: ConditionalFlowArtifacts,
    returns: np.ndarray,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Convenience wrapper: NLL series over a raw return series."""
    return conditional_log_likelihood(
        artifacts.model,
        returns,
        window_size=artifacts.window_size,
        mean=artifacts.mean,
        std=artifacts.std,
        device=device,
    )
