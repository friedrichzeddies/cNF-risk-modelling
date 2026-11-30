"""Unconditional normalizing flow for 1D return modelling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import normflows as nf
import numpy as np
import torch
from tqdm.auto import tqdm


@dataclass
class UnconditionalFlowArtifacts:
    """Container for trained model plus preprocessing statistics."""

    model: nf.NormalizingFlow
    mean: float
    std: float
    training_losses: list[float]


def _clean_returns(returns: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(returns), dtype=np.float32).reshape(-1)
    finite_mask = np.isfinite(arr)
    arr = arr[finite_mask]
    if arr.size == 0:
        msg = "No finite returns available after cleaning input data."
        raise ValueError(msg)
    return arr


def prepare_returns_tensor(
    returns: Iterable[float],
    *,
    standardize: bool = True,
) -> tuple[torch.Tensor, float, float]:
    """Convert returns into a (N, 1) float tensor for flow training."""
    arr = _clean_returns(returns)
    mean = float(arr.mean())
    std = float(arr.std())

    if standardize:
        # Stabilize optimization by fitting the flow on roughly unit-scale data.
        if std < 1e-8:
            msg = "Return standard deviation is too small for standardization."
            raise ValueError(msg)
        arr = (arr - mean) / std
    else:
        mean = 0.0
        std = 1.0

    x = torch.from_numpy(arr).unsqueeze(1)
    return x, mean, std


def build_unconditional_flow(
    *,
    num_layers: int = 12,
    hidden_features: int = 128,
    num_blocks: int = 3,
    num_bins: int = 16,
    tail_bound: float = 4.0,
) -> nf.NormalizingFlow:
    """Build a 1D unconditional flow using autoregressive spline transforms."""
    base_dist = nf.distributions.base.DiagGaussian(1)
    flows: list[torch.nn.Module] = []

    for i in range(num_layers):
        flows.append(
            nf.flows.AutoregressiveRationalQuadraticSpline(
                num_input_channels=1,
                num_blocks=num_blocks,
                num_hidden_channels=hidden_features,
                num_bins=num_bins,
                tail_bound=tail_bound,
                permute_mask=bool(i % 2),
                init_identity=True,
            )
        )

    return nf.NormalizingFlow(base_dist, flows)


def train_unconditional_flow(
    model: nf.NormalizingFlow,
    x_train: torch.Tensor,
    *,
    epochs: int = 1600,
    batch_size: int = 256,
    lr: float = 7e-4,
    weight_decay: float = 1e-5,
    grad_clip_norm: float = 5.0,
    seed: int = 7,
    device: str | torch.device = "cpu",
    show_progress: bool = True,
) -> list[float]:
    """Train model by minimizing negative log-likelihood on return samples."""
    torch.manual_seed(seed)
    model = model.to(device)
    x_train = x_train.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    losses: list[float] = []

    epoch_iterator = tqdm(
        range(epochs),
        desc="Training unconditional flow",
        unit="epoch",
        disable=not show_progress,
    )

    for _ in epoch_iterator:
        permutation = torch.randperm(x_train.size(0), device=device)
        epoch_loss = 0.0

        for start in range(0, x_train.size(0), batch_size):
            idx = permutation[start : start + batch_size]
            batch = x_train[idx]

            optimizer.zero_grad(set_to_none=True)
            loss = -model.log_prob(batch).mean()
            loss.backward()
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

            epoch_loss += float(loss.detach().cpu()) * batch.size(0)

        avg_epoch_loss = epoch_loss / x_train.size(0)
        losses.append(avg_epoch_loss)
        if show_progress:
            epoch_iterator.set_postfix(nll=f"{avg_epoch_loss:.4f}")

    return losses


def fit_unconditional_flow(
    returns: Iterable[float],
    *,
    standardize: bool = True,
    num_layers: int = 12,
    hidden_features: int = 128,
    num_blocks: int = 3,
    num_bins: int = 16,
    tail_bound: float = 4.0,
    epochs: int = 1600,
    batch_size: int = 256,
    lr: float = 7e-4,
    weight_decay: float = 1e-5,
    grad_clip_norm: float = 5.0,
    seed: int = 7,
    device: str | torch.device = "cpu",
    show_progress: bool = True,
) -> UnconditionalFlowArtifacts:
    """Build and train an unconditional flow directly from raw return values."""
    x_train, mean, std = prepare_returns_tensor(returns, standardize=standardize)
    model = build_unconditional_flow(
        num_layers=num_layers,
        hidden_features=hidden_features,
        num_blocks=num_blocks,
        num_bins=num_bins,
        tail_bound=tail_bound,
    )
    losses = train_unconditional_flow(
        model,
        x_train,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        grad_clip_norm=grad_clip_norm,
        seed=seed,
        device=device,
        show_progress=show_progress,
    )
    return UnconditionalFlowArtifacts(
        model=model, mean=mean, std=std, training_losses=losses
    )


@torch.no_grad()
def log_likelihood(
    model: nf.NormalizingFlow,
    returns: Iterable[float],
    *,
    mean: float = 0.0,
    std: float = 1.0,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Compute pointwise log-likelihood for returns under trained flow."""
    arr = _clean_returns(returns)
    arr = (arr - mean) / std
    x = torch.from_numpy(arr).unsqueeze(1).to(device)
    model = model.to(device)
    logp_std_space = model.log_prob(x).cpu().numpy()
    # If standardized before training, map density back to original return scale.
    return logp_std_space - np.log(std)


@torch.no_grad()
def sample_returns(
    model: nf.NormalizingFlow,
    n_samples: int,
    *,
    mean: float = 0.0,
    std: float = 1.0,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Sample synthetic returns from trained flow in original return scale."""
    model = model.to(device)
    sampled = model.sample(int(n_samples))
    samples = sampled[0] if isinstance(sampled, tuple) else sampled
    samples = samples.cpu().numpy().reshape(-1)
    return samples * std + mean
