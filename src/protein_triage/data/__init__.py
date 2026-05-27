"""Data loading and processing."""

from pathlib import Path

import pandas as pd

from .curated import load_curated_dataset
from .datasets import PropertyDataset, build_dataloaders, make_splits


def write_dataframe(df: pd.DataFrame, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)


def read_sequences(path: str | Path) -> pd.DataFrame:
    from ..features.biophysical import BiophysicalExtractor

    df = pd.read_csv(path)
    required = {"sequence_id", "sequence"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    df = df.copy()
    df["sequence"] = df["sequence"].map(BiophysicalExtractor.normalize)
    return df


__all__ = [
    "PropertyDataset",
    "build_dataloaders",
    "make_splits",
    "load_curated_dataset",
    "write_dataframe",
    "read_sequences",
]
