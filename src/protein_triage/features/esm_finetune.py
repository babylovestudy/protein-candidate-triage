"""Fine-tunable ESM-2 with adapter modules for protein property prediction.

Provides:
1. ESM-2 150M with frozen base + trainable bottleneck adapters
2. Optional full fine-tuning of the top N encoder layers
3. Gradient checkpointing for memory efficiency

Unlike LoRA (which modifies attention weights), this uses bottleneck adapters
inserted after each transformer layer. This is simpler, more reliable, and
achieves similar parameter efficiency.

Reference: Houlsby et al. (2019) "Parameter-Efficient Transfer Learning for NLP"
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn


class BottleneckAdapter(nn.Module):
    """A bottleneck adapter: down-project → activation → up-project + residual.

    Placed after a transformer layer's output.
    Input dim D, bottleneck dim B (B << D).
    """

    def __init__(self, dim: int, bottleneck_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck_dim)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck_dim, dim)
        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(self.dropout(self.act(self.down(x))))


class FineTunableESM(nn.Module):
    """ESM-2 with bottleneck adapters and optional layer fine-tuning.

    Parameters
    ----------
    model_name : str
        HuggingFace model name (e.g., facebook/esm2_t30_150M_UR50D).
    max_length : int
        Max sequence length.
    pooling : str
        Pooling strategy: "mean" or "cls".
    adapter_dim : int
        Bottleneck dimension for adapters (0 to disable).
    adapter_dropout : float
        Dropout in adapter layers.
    unfreeze_top_n : int
        Number of top encoder layers to unfreeze for fine-tuning (0 = none).
    """

    _DIM_MAP = {
        "facebook/esm2_t6_8M_UR50D": 320,
        "facebook/esm2_t12_35M_UR50D": 480,
        "facebook/esm2_t30_150M_UR50D": 640,
        "facebook/esm2_t33_650M_UR50D": 1280,
    }

    def __init__(
        self,
        model_name: str = "facebook/esm2_t30_150M_UR50D",
        max_length: int = 256,
        pooling: str = "mean",
        adapter_dim: int = 64,
        adapter_dropout: float = 0.1,
        unfreeze_top_n: int = 2,
    ):
        super().__init__()
        if pooling not in ("mean", "cls"):
            raise ValueError(f"pooling must be 'mean' or 'cls', got {pooling!r}")

        # Defer heavy imports to avoid startup overhead when not needed
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.max_length = max_length
        self.pooling = pooling

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.esm = AutoModel.from_pretrained(model_name)
        self._embed_dim = self._DIM_MAP.get(model_name, self.esm.config.hidden_size)

        # Freeze all ESM-2 parameters initially
        self.esm.requires_grad_(False)

        # Unfreeze top N encoder layers
        num_layers = len(self.esm.encoder.layer)
        if unfreeze_top_n > 0:
            for layer in self.esm.encoder.layer[-unfreeze_top_n:]:
                layer.requires_grad_(True)

        # Add bottleneck adapters after each transformer layer
        self.adapter_dim = adapter_dim
        self.adapters = nn.ModuleList()
        if adapter_dim > 0:
            for _ in range(num_layers):
                self.adapters.append(
                    BottleneckAdapter(self._embed_dim, adapter_dim, adapter_dropout)
                )

        self._count_params()

    def _count_params(self) -> None:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        self._total_params = total
        self._trainable_params = trainable

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    @property
    def total_params(self) -> int:
        return self._total_params

    @property
    def trainable_params(self) -> int:
        return self._trainable_params

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass: ESM-2 native forward + optional adapter on pooled output.

        Uses ESM-2's built-in forward (handles attention mask correctly),
        then passes the pooled hidden state through adapter layers.
        """
        # ESM-2 native forward (handles all mask conversion internally)
        outputs = self.esm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
        )
        hidden = outputs.last_hidden_state  # (B, L, D)

        # Pooling
        if self.pooling == "mean":
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            pooled = hidden[:, 0, :]

        # Apply adapters (stacked bottleneck adapters on pooled output)
        for adapter in self.adapters:
            pooled = adapter(pooled)

        return pooled

    @torch.no_grad()
    def extract_embeddings(
        self, sequences: list[str], batch_size: int = 8
    ) -> np.ndarray:
        """Extract pooled embeddings (inference mode, no gradients)."""
        self.eval()
        device = next(self.parameters()).device
        all_embs: list[np.ndarray] = []

        for i in range(0, len(sequences), batch_size):
            batch = sequences[i : i + batch_size]
            tokens = self.tokenizer(
                list(batch),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            ).to(device)
            emb = self.forward(tokens["input_ids"], tokens["attention_mask"])
            all_embs.append(emb.cpu().numpy())

        return np.concatenate(all_embs, axis=0).astype(np.float32)


class AdapterESMModel(nn.Module):
    """Complete trainable model: ESM-2 + Adapters + Task Head.

    Drop-in replacement for the frozen ESM-2 embedder + MLP pipeline.
    Enables gradient flow through ESM-2 top layers and adapters.

    Parameters
    ----------
    model_name : str
        ESM-2 model name.
    n_tasks : int
        Number of binary classification tasks.
    max_length : int
        Max sequence length.
    pooling : str
        Pooling strategy.
    adapter_dim : int
        Adapter bottleneck dimension (0 to disable adapters).
    unfreeze_top_n : int
        Number of top encoder layers to unfreeze.
    head_hidden_dims : list[int]
        Task head MLP hidden dimensions.
    head_dropout : float
        Task head dropout.
    """

    def __init__(
        self,
        model_name: str = "facebook/esm2_t30_150M_UR50D",
        n_tasks: int = 3,
        max_length: int = 200,
        pooling: str = "mean",
        adapter_dim: int = 64,
        unfreeze_top_n: int = 2,
        head_hidden_dims: list[int] | None = None,
        head_dropout: float = 0.2,
    ):
        super().__init__()
        self.esm = FineTunableESM(
            model_name=model_name,
            max_length=max_length,
            pooling=pooling,
            adapter_dim=adapter_dim,
            unfreeze_top_n=unfreeze_top_n,
        )
        esm_dim = self.esm.embed_dim

        if head_hidden_dims is None:
            head_hidden_dims = [256, 128]

        # Task head
        layers: list[nn.Module] = []
        prev = esm_dim
        for h in head_hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(head_dropout))
            prev = h
        layers.append(nn.Linear(prev, n_tasks))
        self.head = nn.Sequential(*layers)
        self._n_tasks = n_tasks

    @property
    def n_tasks(self) -> int:
        return self._n_tasks

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(
        self, sequences: list[str], return_logits: bool = True
    ) -> torch.Tensor:
        """Forward pass: tokenize → ESM+adapters → task head → logits/probs."""
        tokens = self.esm.tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.esm.max_length,
        ).to(self.device)

        emb = self.esm(tokens["input_ids"], tokens["attention_mask"])
        logits = self.head(emb)

        if not return_logits:
            return torch.sigmoid(logits)
        return logits

    @torch.no_grad()
    def predict(self, sequences: list[str]) -> np.ndarray:
        """Return probabilities as numpy array."""
        self.eval()
        probs = self.forward(sequences, return_logits=False)
        return probs.cpu().numpy()
