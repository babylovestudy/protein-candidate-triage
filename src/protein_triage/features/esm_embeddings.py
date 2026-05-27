"""ESM-2 protein language model embedding extraction.

Uses Meta's ESM-2 models via HuggingFace transformers to extract
per-residue and pooled sequence embeddings, with disk caching.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


class ESMEmbedder:
    """Extract ESM-2 embeddings for protein sequences.

    Parameters
    ----------
    model_name : str
        HuggingFace model name, e.g. "facebook/esm2_t6_8M_UR50D".
        Options: t6_8M (dim=320), t12_35M (dim=480), t30_150M (dim=640),
        t33_650M (dim=1280).
    max_length : int
        Max sequence length for tokenization (longer sequences truncated).
    pooling : str
        Pooling strategy: "mean" (average over residues), "cls" (BOS token),
        or "attention" (learned attention pooling).
    cache_dir : str or None
        Directory to cache embeddings. None disables caching.
    device : str or None
        Device override. Auto-detected if None.
    """

    _DIM_MAP = {
        "facebook/esm2_t6_8M_UR50D": 320,
        "facebook/esm2_t12_35M_UR50D": 480,
        "facebook/esm2_t30_150M_UR50D": 640,
        "facebook/esm2_t33_650M_UR50D": 1280,
    }

    def __init__(
        self,
        model_name: str = "facebook/esm2_t6_8M_UR50D",
        max_length: int = 256,
        pooling: str = "mean",
        cache_dir: str | None = None,
        device: str | None = None,
    ):
        if pooling not in ("mean", "cls"):
            raise ValueError(f"pooling must be 'mean' or 'cls', got {pooling!r}")
        self.model_name = model_name
        self.max_length = max_length
        self.pooling = pooling
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._device = device
        self._tokenizer = None
        self._model = None
        self._embed_dim = self._DIM_MAP.get(model_name, None)

    @property
    def embed_dim(self) -> int:
        if self._embed_dim is None:
            cfg = self.model.config
            self._embed_dim = getattr(cfg, "hidden_size", cfg.embed_dim)
        return self._embed_dim

    @property
    def device(self) -> torch.device:
        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        return torch.device(self._device)

    def _load(self) -> None:
        if self._model is not None:
            return
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name).to(self.device)
        self._model.eval()

    @property
    def model(self) -> torch.nn.Module:
        self._load()
        return self._model

    @property
    def tokenizer(self):
        self._load()
        return self._tokenizer

    def _cache_path(self, sequences: list[str]) -> Path | None:
        if self.cache_dir is None:
            return None
        key = hashlib.sha256(
            json.dumps([self.model_name, self.pooling, self.max_length, sequences]).encode()
        ).hexdigest()[:16]
        return self.cache_dir / f"{key}.npz"

    def _load_cache(self, cache_path: Path) -> np.ndarray | None:
        if cache_path.exists():
            data = np.load(cache_path)
            return data["embeddings"]
        return None

    def _save_cache(self, cache_path: Path, embeddings: np.ndarray) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, embeddings=embeddings)

    @torch.no_grad()
    def embed(self, sequences: list[str], batch_size: int = 16) -> np.ndarray:
        """Extract pooled embeddings for a list of sequences."""
        cache_path = self._cache_path(sequences)
        if cache_path is not None:
            cached = self._load_cache(cache_path)
            if cached is not None:
                return cached

        all_embeddings: list[np.ndarray] = []
        for i in range(0, len(sequences), batch_size):
            batch = sequences[i : i + batch_size]
            tokens = self.tokenizer(
                list(batch),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            ).to(self.device)
            outputs = self.model(**tokens)
            last_hidden = outputs.last_hidden_state  # (B, L, D)

            if self.pooling == "mean":
                mask = tokens["attention_mask"].unsqueeze(-1).float()
                pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1)
            else:
                pooled = last_hidden[:, 0, :]  # CLS / BOS token

            all_embeddings.append(pooled.cpu().numpy())

        result = np.concatenate(all_embeddings, axis=0).astype(np.float32)

        if cache_path is not None:
            self._save_cache(cache_path, result)

        return result

    @torch.no_grad()
    def embed_per_residue(
        self, sequences: list[str], batch_size: int = 8
    ) -> list[np.ndarray]:
        """Extract per-residue embeddings (variable length)."""
        results: list[np.ndarray] = []
        for i in range(0, len(sequences), batch_size):
            batch = sequences[i : i + batch_size]
            tokens = self.tokenizer(
                list(batch),
                return_tensors="pt",
                padding=False,
                truncation=True,
                max_length=self.max_length,
            )
            for j in range(len(batch)):
                single = {k: v[j : j + 1].to(self.device) for k, v in tokens.items()}
                outputs = self.model(**single)
                seq_len = single["attention_mask"].sum().item()
                # Remove BOS/EOS tokens
                emb = outputs.last_hidden_state[0, 1 : seq_len - 1].cpu().numpy()
                results.append(emb.astype(np.float32))
        return results
