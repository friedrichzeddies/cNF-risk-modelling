"""Save and load trained model artifacts with a single call."""

from __future__ import annotations

from pathlib import Path

import torch

from nfriskmodelling.models.conditional_flow import (
    ConditionalFlowArtifacts,
    build_conditional_flow,
)
from nfriskmodelling.models.unconditional_flow import (
    UnconditionalFlowArtifacts,
    build_unconditional_flow,
)


def save_unconditional(
    artifacts: UnconditionalFlowArtifacts, path: str | Path, config: dict | None = None
) -> None:
    """Persist an unconditional flow: weights + preprocessing stats + config."""
    payload = {
        "kind": "unconditional",
        "state_dict": artifacts.model.state_dict(),
        "mean": artifacts.mean,
        "std": artifacts.std,
        "training_losses": artifacts.training_losses,
        "config": config or {},
    }
    torch.save(payload, Path(path))


def load_unconditional(
    path: str | Path, config: dict | None = None
) -> UnconditionalFlowArtifacts:
    """Rebuild an unconditional flow artifact from disk."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("kind") != "unconditional":
        msg = f"not an unconditional artifact: {payload.get('kind')}"
        raise ValueError(msg)
    cfg = {**payload.get("config", {}), **(config or {})}
    model = build_unconditional_flow(
        num_layers=cfg.get("num_layers", 12),
        hidden_features=cfg.get("hidden_features", 128),
        num_blocks=cfg.get("num_blocks", 3),
        num_bins=cfg.get("num_bins", 16),
        tail_bound=cfg.get("tail_bound", 4.0),
    )
    model.load_state_dict(payload["state_dict"])
    return UnconditionalFlowArtifacts(
        model=model,
        mean=float(payload["mean"]),
        std=float(payload["std"]),
        training_losses=list(payload.get("training_losses", [])),
    )


def save_conditional(
    artifacts: ConditionalFlowArtifacts, path: str | Path, config: dict | None = None
) -> None:
    """Persist a conditional flow: weights + preprocessing stats + config."""
    payload = {
        "kind": "conditional",
        "state_dict": artifacts.model.state_dict(),
        "window_size": artifacts.window_size,
        "mean": artifacts.mean,
        "std": artifacts.std,
        "training_losses": artifacts.training_losses,
        "validation_losses": artifacts.validation_losses,
        "best_epoch": artifacts.best_epoch,
        "best_validation_loss": artifacts.best_validation_loss,
        "config": config or {},
    }
    torch.save(payload, Path(path))


def load_conditional(
    path: str | Path, config: dict | None = None
) -> ConditionalFlowArtifacts:
    """Rebuild a conditional flow artifact from disk."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("kind") != "conditional":
        msg = f"not a conditional artifact: {payload.get('kind')}"
        raise ValueError(msg)
    cfg = {**payload.get("config", {}), **(config or {})}
    window_size = int(payload["window_size"])
    model = build_conditional_flow(
        window_size=window_size,
        num_layers=cfg.get("num_layers", 12),
        hidden_features=cfg.get("hidden_features", 128),
        num_blocks=cfg.get("num_blocks", 3),
        num_bins=cfg.get("num_bins", 16),
        tail_bound=cfg.get("tail_bound", 4.0),
    )
    model.load_state_dict(payload["state_dict"])
    return ConditionalFlowArtifacts(
        model=model,
        window_size=window_size,
        mean=float(payload["mean"]),
        std=float(payload["std"]),
        training_losses=list(payload.get("training_losses", [])),
        validation_losses=payload.get("validation_losses"),
        best_epoch=payload.get("best_epoch"),
        best_validation_loss=payload.get("best_validation_loss"),
    )
