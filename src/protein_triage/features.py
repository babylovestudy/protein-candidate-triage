"""Backward-compatible features module. Re-exports from features subpackage."""

from __future__ import annotations

import numpy as np

from .features.biophysical import (
    AMINO_ACIDS,
    AROMATIC,
    CHARGED,
    FEATURE_SPEC,
    HYDROPHOBIC,
    NEGATIVE,
    POSITIVE,
    BiophysicalExtractor,
    extract_biophysical_features,
)

# Backward-compatible aliases
FEATURE_NAMES = FEATURE_SPEC.all_names
FeatureSpec = FEATURE_SPEC


def normalize_sequence(sequence: str) -> str:
    return BiophysicalExtractor.normalize(sequence)


def repeated_residue_fraction(seq: str) -> float:
    return BiophysicalExtractor.repeated_residue_fraction(seq)


def instability_proxy(seq: str) -> float:
    return BiophysicalExtractor.instability_proxy(seq)


def extract_features(sequence: str) -> np.ndarray:
    return BiophysicalExtractor.extract(sequence)


def feature_matrix(sequences: list[str]) -> np.ndarray:
    return extract_biophysical_features(sequences)


def risk_flags(sequence: str) -> list[str]:
    return BiophysicalExtractor.risk_flags(sequence)
