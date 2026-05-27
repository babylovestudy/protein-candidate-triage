"""Multi-task fusion model combining ESM embeddings, biophysical features,
and optional GNN residue-graph embeddings.

Architecture:
  ESM-embedding ──► MLP ──┐
  Biophysical   ──► MLP ──┼──► Fusion MLP ──► Task Heads
  (optional) GNN embed ───┘
"""

from __future__ import annotations

import torch
from torch import nn


class MLPBlock(nn.Module):
    """A configurable MLP block with dropout."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.2,
        activation: type[nn.Module] = nn.ReLU,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in (hidden_dims or [out_dim]):
            layers.append(nn.Linear(prev, h))
            layers.append(activation())
            if dropout:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiTaskFusionModel(nn.Module):
    """Multi-modal, multi-task model for protein property prediction.

    Parameters
    ----------
    esm_dim : int
        ESM-2 embedding dimension.
    biophysical_dim : int
        Number of interpretable biophysical features.
    n_tasks : int
        Number of binary classification tasks.
    hidden_dims : list[int]
        Hidden layer dimensions for the fusion MLP.
    dropout : float
        Dropout rate.
    use_biophysical : bool
        If False, only ESM embeddings are used.
    """

    def __init__(
        self,
        esm_dim: int = 320,
        biophysical_dim: int = 34,
        n_tasks: int = 3,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.2,
        use_biophysical: bool = True,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]
        self.use_biophysical = use_biophysical

        # ESM embedding projector
        self.esm_proj = MLPBlock(
            esm_dim, 128, hidden_dims=[256, 192], dropout=dropout
        )

        # Biophysical feature projector
        if use_biophysical:
            self.phys_proj = MLPBlock(
                biophysical_dim, 64, hidden_dims=[128, 96], dropout=dropout
            )

        # Fusion MLP
        fusion_in = 128 + (64 if use_biophysical else 0)
        self.fusion = MLPBlock(
            fusion_in, 128, hidden_dims=hidden_dims, dropout=dropout
        )

        # Multi-task heads: one linear per task
        self.task_heads = nn.ModuleList(
            [nn.Linear(128, 1) for _ in range(n_tasks)]
        )

        self._n_tasks = n_tasks

    @property
    def n_tasks(self) -> int:
        return self._n_tasks

    def forward(
        self,
        esm_embedding: torch.Tensor,
        biophysical: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            esm_embedding: (B, esm_dim)
            biophysical: (B, biophysical_dim) or None

        Returns:
            logits: (B, n_tasks) — raw logits per task
        """
        esm_out = self.esm_proj(esm_embedding)  # (B, 128)

        if self.use_biophysical and biophysical is not None:
            phys_out = self.phys_proj(biophysical)  # (B, 64)
            fused = torch.cat([esm_out, phys_out], dim=-1)
        else:
            fused = esm_out

        fused_out = self.fusion(fused)  # (B, 128)

        # Multi-task logits
        task_logits = torch.stack(
            [head(fused_out).squeeze(-1) for head in self.task_heads], dim=-1
        )  # (B, n_tasks)
        return task_logits

    @torch.no_grad()
    def predict(self, esm_embedding: torch.Tensor, biophysical: torch.Tensor | None = None) -> torch.Tensor:
        """Return probability scores (0-1) per task."""
        self.eval()
        logits = self.forward(esm_embedding, biophysical)
        return torch.sigmoid(logits)


class SingleModalMLP(nn.Module):
    """Single-modality baseline: MLP on ESM embeddings only."""

    def __init__(
        self,
        input_dim: int = 320,
        n_tasks: int = 3,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.2,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]
        self.trunk = MLPBlock(input_dim, 128, hidden_dims=hidden_dims, dropout=dropout)
        self.task_heads = nn.ModuleList([nn.Linear(128, 1) for _ in range(n_tasks)])
        self._n_tasks = n_tasks

    @property
    def n_tasks(self) -> int:
        return self._n_tasks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        return torch.stack([head(h).squeeze(-1) for head in self.task_heads], dim=-1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return torch.sigmoid(self.forward(x))


class BiophysicalMLP(nn.Module):
    """Baseline: MLP on biophysical features only."""

    def __init__(
        self,
        input_dim: int = 34,
        n_tasks: int = 3,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.2,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64, 32]
        self.trunk = MLPBlock(input_dim, 64, hidden_dims=hidden_dims, dropout=dropout)
        self.task_heads = nn.ModuleList([nn.Linear(64, 1) for _ in range(n_tasks)])
        self._n_tasks = n_tasks

    @property
    def n_tasks(self) -> int:
        return self._n_tasks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        return torch.stack([head(h).squeeze(-1) for head in self.task_heads], dim=-1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return torch.sigmoid(self.forward(x))
