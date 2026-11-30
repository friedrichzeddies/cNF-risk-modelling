"""Conditional normalizing flow for one-step-ahead return modelling."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Iterable

import normflows as nf
import numpy as np
import torch
from tqdm.auto import tqdm


@dataclass
class ConditionalFlowArtifacts:
    """Container for conditional flow and preprocessing metadata."""

    model: nf.ConditionalNormalizingFlow
    window_size: int
    mean: float
    std: float
    training_losses: list[float]
    validation_losses: list[float] | None = None
    best_epoch: int | None = None
    best_validation_loss: float | None = None


def _clean_returns(returns: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(returns), dtype=np.float32).reshape(-1)
    finite_mask = np.isfinite(arr)
    arr = arr[finite_mask]
    if arr.size == 0:
        msg = "No finite returns available after cleaning input data."
        raise ValueError(msg)
    return arr


def _build_pairs_from_clean_returns(
    clean_returns: np.ndarray,
    window_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    if window_size < 1:
        msg = "window_size must be at least 1."
        raise ValueError(msg)
    if clean_returns.size <= window_size:
        msg = "Not enough return observations for the requested window_size."
        raise ValueError(msg)

    n_pairs = clean_returns.size - window_size
    contexts = np.stack(
        [clean_returns[i : i + window_size] for i in range(n_pairs)],
        axis=0,
    )
    targets = clean_returns[window_size:]
    return contexts.astype(np.float32), targets.astype(np.float32)


def build_context_target_pairs(
    returns: Iterable[float],
    *,
    window_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create context windows and next-step targets from return series."""
    arr = _clean_returns(returns)
    return _build_pairs_from_clean_returns(arr, window_size)


def _split_train_validation_tensors(
    x_train: torch.Tensor,
    context_train: torch.Tensor,
    *,
    validation_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not 0.0 < validation_fraction < 1.0:
        msg = "validation_fraction must be between 0 and 1."
        raise ValueError(msg)

    if x_train.size(0) != context_train.size(0):
        msg = "x_train and context_train must have matching first dimension."
        raise ValueError(msg)

    validation_size = int(round(x_train.size(0) * validation_fraction))
    validation_size = max(1, min(validation_size, x_train.size(0) - 1))
    split_idx = x_train.size(0) - validation_size

    return (
        x_train[:split_idx],
        context_train[:split_idx],
        x_train[split_idx:],
        context_train[split_idx:],
    )


def prepare_conditional_tensors(
    returns: Iterable[float],
    *,
    window_size: int,
    standardize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Create model-ready tensors for conditional density training."""
    arr = _clean_returns(returns)
    contexts, targets = _build_pairs_from_clean_returns(arr, window_size)

    mean = float(arr.mean())
    std = float(arr.std())

    if standardize:
        if std < 1e-8:
            msg = "Return standard deviation is too small for standardization."
            raise ValueError(msg)
        contexts = (contexts - mean) / std
        targets = (targets - mean) / std
    else:
        mean = 0.0
        std = 1.0

    x = torch.from_numpy(targets).unsqueeze(1)
    c = torch.from_numpy(contexts)
    return x, c, mean, std


def build_conditional_flow(
    *,
    window_size: int,
    num_layers: int = 12,
    hidden_features: int = 128,
    num_blocks: int = 3,
    num_bins: int = 16,
    tail_bound: float = 4.0,
) -> nf.ConditionalNormalizingFlow:
    """Build a conditional flow p(r_t | r_{t-1}, ..., r_{t-k})."""
    base_dist = nf.distributions.base.DiagGaussian(1)
    flows: list[torch.nn.Module] = []

    for i in range(num_layers):
        flows.append(
            nf.flows.AutoregressiveRationalQuadraticSpline(
                num_input_channels=1,
                num_blocks=num_blocks,
                num_hidden_channels=hidden_features,
                num_context_channels=window_size,
                num_bins=num_bins,
                tail_bound=tail_bound,
                permute_mask=bool(i % 2),
                init_identity=True,
            )
        )

    return nf.ConditionalNormalizingFlow(base_dist, flows)


def train_conditional_flow(
    model: nf.ConditionalNormalizingFlow,
    x_train: torch.Tensor,
    context_train: torch.Tensor,
    *,
    epochs: int = 1600,
    batch_size: int = 256,
    lr: float = 7e-4,
    weight_decay: float = 1e-5,
    grad_clip_norm: float = 5.0,
    x_val: torch.Tensor | None = None,
    context_val: torch.Tensor | None = None,
    patience: int = 120,
    min_delta: float = 1e-4,
    restore_best_state: bool = True,
    seed: int = 7,
    device: str | torch.device = "cpu",
    show_progress: bool = True,
) -> tuple[list[float], list[float] | None, int | None, float | None]:
    """Train conditional flow by minimizing conditional NLL."""
    if x_train.size(0) != context_train.size(0):
        msg = "x_train and context_train must have matching first dimension."
        raise ValueError(msg)

    if (x_val is None) != (context_val is None):
        msg = "x_val and context_val must either both be provided or both be omitted."
        raise ValueError(msg)

    if (
        x_val is not None
        and context_val is not None
        and x_val.size(0) != context_val.size(0)
    ):
        msg = "x_val and context_val must have matching first dimension."
        raise ValueError(msg)

    use_validation = x_val is not None and context_val is not None
    if use_validation and patience < 1:
        msg = "patience must be at least 1 when validation is enabled."
        raise ValueError(msg)

    torch.manual_seed(seed)
    model = model.to(device)
    x_train = x_train.to(device)
    context_train = context_train.to(device)
    if use_validation:
        assert x_val is not None and context_val is not None
        x_val = x_val.to(device)
        context_val = context_val.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    losses: list[float] = []
    validation_losses: list[float] | None = [] if use_validation else None
    best_state: dict[str, torch.Tensor] | None = None
    best_validation_loss: float | None = None
    best_epoch: int | None = None
    epochs_without_improvement = 0

    epoch_iterator = tqdm(
        range(epochs),
        desc="Training conditional flow",
        unit="epoch",
        disable=not show_progress,
    )

    for _ in epoch_iterator:
        permutation = torch.randperm(x_train.size(0), device=device)
        epoch_loss = 0.0

        for start in range(0, x_train.size(0), batch_size):
            idx = permutation[start : start + batch_size]
            x_batch = x_train[idx]
            c_batch = context_train[idx]

            optimizer.zero_grad(set_to_none=True)
            loss = -model.log_prob(x_batch, context=c_batch).mean()
            loss.backward()
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

            epoch_loss += float(loss.detach().cpu()) * x_batch.size(0)

        avg_epoch_loss = epoch_loss / x_train.size(0)
        losses.append(avg_epoch_loss)

        current_validation_loss: float | None = None
        if use_validation and x_val is not None and context_val is not None:
            model.eval()
            with torch.no_grad():
                current_validation_loss = float(
                    (-model.log_prob(x_val, context=context_val).mean()).detach().cpu()
                )
            model.train()
            assert validation_losses is not None
            validation_losses.append(current_validation_loss)

            if (
                best_validation_loss is None
                or current_validation_loss < best_validation_loss - min_delta
            ):
                best_validation_loss = current_validation_loss
                best_epoch = len(losses)
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    if show_progress:
                        epoch_iterator.set_postfix(
                            nll=f"{avg_epoch_loss:.4f}",
                            val_nll=f"{current_validation_loss:.4f}",
                            best=f"{best_validation_loss:.4f}",
                        )
                    break

        if show_progress:
            if current_validation_loss is None:
                epoch_iterator.set_postfix(nll=f"{avg_epoch_loss:.4f}")
            else:
                epoch_iterator.set_postfix(
                    nll=f"{avg_epoch_loss:.4f}",
                    val_nll=f"{current_validation_loss:.4f}",
                    best=f"{best_validation_loss:.4f}"
                    if best_validation_loss is not None
                    else "-",
                )

    if use_validation and restore_best_state and best_state is not None:
        model.load_state_dict(best_state)

    return losses, validation_losses, best_epoch, best_validation_loss


def fit_conditional_flow(
    returns: Iterable[float],
    *,
    window_size: int = 20,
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
    validation_fraction: float = 0.2,
    patience: int = 120,
    min_delta: float = 1e-4,
    restore_best_state: bool = True,
    seed: int = 7,
    device: str | torch.device = "cpu",
    show_progress: bool = True,
) -> ConditionalFlowArtifacts:
    """Fit conditional flow directly from a univariate return series."""
    x_train, context_train, mean, std = prepare_conditional_tensors(
        returns,
        window_size=window_size,
        standardize=standardize,
    )
    model = build_conditional_flow(
        window_size=window_size,
        num_layers=num_layers,
        hidden_features=hidden_features,
        num_blocks=num_blocks,
        num_bins=num_bins,
        tail_bound=tail_bound,
    )

    x_val: torch.Tensor | None = None
    context_val: torch.Tensor | None = None
    if validation_fraction > 0:
        x_train, context_train, x_val, context_val = _split_train_validation_tensors(
            x_train,
            context_train,
            validation_fraction=validation_fraction,
        )

    losses, validation_losses, best_epoch, best_validation_loss = (
        train_conditional_flow(
            model,
            x_train,
            context_train,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            grad_clip_norm=grad_clip_norm,
            x_val=x_val,
            context_val=context_val,
            patience=patience,
            min_delta=min_delta,
            restore_best_state=restore_best_state,
            seed=seed,
            device=device,
            show_progress=show_progress,
        )
    )
    return ConditionalFlowArtifacts(
        model=model,
        window_size=window_size,
        mean=mean,
        std=std,
        training_losses=losses,
        validation_losses=validation_losses,
        best_epoch=best_epoch,
        best_validation_loss=best_validation_loss,
    )


@torch.no_grad()
def conditional_log_likelihood(
    model: nf.ConditionalNormalizingFlow,
    returns: Iterable[float],
    *,
    window_size: int,
    mean: float = 0.0,
    std: float = 1.0,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Compute pointwise conditional log-likelihood for one-step targets."""
    arr = _clean_returns(returns)
    contexts, targets = _build_pairs_from_clean_returns(arr, window_size)

    contexts = (contexts - mean) / std
    targets = (targets - mean) / std

    x = torch.from_numpy(targets).unsqueeze(1).to(device)
    c = torch.from_numpy(contexts).to(device)
    model = model.to(device)

    logp_std_space = model.log_prob(x, context=c).cpu().numpy()
    return logp_std_space - np.log(std)


@torch.no_grad()
def sample_next_returns(
    model: nf.ConditionalNormalizingFlow,
    context_window: np.ndarray | Iterable[float] | Iterable[Iterable[float]],
    *,
    n_samples: int = 1,
    mean: float = 0.0,
    std: float = 1.0,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Sample one-step-ahead returns conditioned on one or more context windows."""
    context_arr = np.asarray(context_window, dtype=np.float32)
    if context_arr.ndim == 1:
        context_arr = context_arr.reshape(1, -1)
    if context_arr.ndim != 2:
        msg = "context_window must be 1D or 2D."
        raise ValueError(msg)

    if n_samples < 1:
        msg = "n_samples must be at least 1."
        raise ValueError(msg)

    context_std = (context_arr - mean) / std
    c = torch.from_numpy(context_std).to(device)

    repeated_context = c.repeat_interleave(int(n_samples), dim=0)
    model = model.to(device)
    sampled = model.sample(
        num_samples=repeated_context.size(0), context=repeated_context
    )
    samples = sampled[0] if isinstance(sampled, tuple) else sampled
    samples = samples.cpu().numpy().reshape(-1)
    samples = samples * std + mean

    if n_samples == 1:
        return samples.reshape(-1)
    return samples.reshape(context_arr.shape[0], int(n_samples))
