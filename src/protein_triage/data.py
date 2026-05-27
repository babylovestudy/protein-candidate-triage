from __future__ import annotations

from pathlib import Path

import pandas as pd

from .features import normalize_sequence


def read_sequences(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"sequence_id", "sequence"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    df = df.copy()
    df["sequence"] = df["sequence"].map(normalize_sequence)
    return df


def read_training_data(path: str | Path) -> pd.DataFrame:
    df = read_sequences(path)
    if "developability_label" not in df.columns:
        raise ValueError("training data must include developability_label")
    df["developability_label"] = df["developability_label"].astype(float)
    return df


def write_dataframe(df: pd.DataFrame, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

