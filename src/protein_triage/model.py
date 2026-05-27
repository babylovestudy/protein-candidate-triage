"""Backward-compatible model module. Re-exports from models subpackage."""

from __future__ import annotations

import torch
from torch import nn

from .models.fusion import BiophysicalMLP, MultiTaskFusionModel, SingleModalMLP
from .models.gnn import ProteinGNN

# Backward-compatible alias
DevelopabilityMLP = SingleModalMLP


def predict_scores(model: nn.Module, features: torch.Tensor) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(features))
