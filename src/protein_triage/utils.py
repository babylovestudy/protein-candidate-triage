"""Shared utilities — device detection, seed setting, checkpoint I/O."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch


def get_device(prefer: str | None = None) -> torch.device:
    """Resolve torch device."""
    if prefer:
        return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    val_metrics: dict[str, float],
    path: str | Path,
    **extra,
) -> None:
    """Save a training checkpoint."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "val_metrics": val_metrics,
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    payload.update(extra)
    torch.save(payload, out)


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str = "cpu",
) -> dict:
    """Load a training checkpoint. Returns the checkpoint dict."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    return checkpoint


def count_parameters(model: torch.nn.Module) -> int:
    """Return total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
