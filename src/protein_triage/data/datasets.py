"""PyTorch Dataset and DataLoader utilities for multi-task property prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


class PropertyDataset(Dataset):
    """PyTorch Dataset for multi-task protein property prediction.

    Each sample is a dict with:
        esm_embedding: (D,) float32 tensor — pooled ESM-2 embedding
        biophysical:   (B,) float32 tensor — interpretable biophysical features
        labels:        (T,) float32 tensor — multi-task binary labels
        seq_id:        str — sequence identifier
    """

    def __init__(
        self,
        esm_embeddings: np.ndarray,
        biophysical_features: np.ndarray,
        labels: np.ndarray,
        seq_ids: list[str],
    ):
        self.esm = torch.tensor(esm_embeddings, dtype=torch.float32)
        self.phys = torch.tensor(biophysical_features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.seq_ids = seq_ids

    def __len__(self) -> int:
        return len(self.esm)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        return {
            "esm_embedding": self.esm[idx],
            "biophysical": self.phys[idx],
            "labels": self.labels[idx],
            "seq_id": self.seq_ids[idx],
        }

    @property
    def esm_dim(self) -> int:
        return self.esm.shape[1]

    @property
    def phys_dim(self) -> int:
        return self.phys.shape[1]

    @property
    def n_tasks(self) -> int:
        return self.labels.shape[1]


def make_splits(
    df: pd.DataFrame,
    esm_embeddings: np.ndarray,
    biophysical_features: np.ndarray,
    task_columns: list[str],
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> tuple[PropertyDataset, PropertyDataset, PropertyDataset]:
    """Create train/val/test PropertyDataset splits with stratification.

    Stratification uses the first task column.
    """
    labels = df[task_columns].to_numpy(dtype=np.float32)
    seq_ids = df["sequence_id"].tolist()

    stratify = labels[:, 0] if labels.shape[1] > 0 else None
    if stratify is not None and min(stratify.sum(), len(stratify) - stratify.sum()) < 2:
        stratify = None

    idx_all = np.arange(len(df))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        idx_all, labels, test_size=val_size + test_size,
        stratify=stratify, random_state=seed,
    )

    temp_labels = labels[idx_temp]
    temp_stratify = temp_labels[:, 0] if temp_labels.shape[1] > 0 else None
    if temp_stratify is not None and min(temp_stratify.sum(), len(temp_stratify) - temp_stratify.sum()) < 2:
        temp_stratify = None

    val_frac = val_size / (val_size + test_size)
    idx_val, idx_test = train_test_split(
        np.arange(len(idx_temp)), test_size=1 - val_frac,
        stratify=temp_stratify, random_state=seed,
    )

    def _make(idx: np.ndarray) -> PropertyDataset:
        return PropertyDataset(
            esm_embeddings=esm_embeddings[idx],
            biophysical_features=biophysical_features[idx],
            labels=labels[idx],
            seq_ids=[seq_ids[i] for i in idx],
        )

    return _make(idx_train), _make(idx_val), _make(idx_test)


def build_dataloaders(
    train_ds: PropertyDataset,
    val_ds: PropertyDataset,
    test_ds: PropertyDataset | None = None,
    batch_size: int = 32,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    """Create DataLoader dict for training."""
    loaders: dict[str, DataLoader] = {
        "train": DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=False,
        ),
        "val": DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=False,
        ),
    }
    if test_ds is not None:
        loaders["test"] = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=False,
        )
    return loaders
