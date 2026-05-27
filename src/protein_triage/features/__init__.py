"""Feature extraction — biophysical features and ESM-2 embeddings.

Re-exports backward-compatible names from the old flat module.
"""

from .biophysical import (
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
from .esm_embeddings import ESMEmbedder
from .esm_finetune import AdapterESMModel, FineTunableESM
from .contact_prediction import ContactPredictor, extract_contact_features

# Backward-compatible aliases
FEATURE_NAMES = FEATURE_SPEC.all_names
FeatureSpec = FEATURE_SPEC


def normalize_sequence(sequence: str) -> str:
    return BiophysicalExtractor.normalize(sequence)


def repeated_residue_fraction(seq: str) -> float:
    return BiophysicalExtractor.repeated_residue_fraction(seq)


def instability_proxy(seq: str) -> float:
    return BiophysicalExtractor.instability_proxy(seq)


def extract_features(sequence: str):
    return BiophysicalExtractor.extract(sequence)


def feature_matrix(sequences: list[str]):
    return extract_biophysical_features(sequences)


def risk_flags(sequence: str) -> list[str]:
    return BiophysicalExtractor.risk_flags(sequence)


__all__ = [
    "ESMEmbedder",
    "BiophysicalExtractor",
    "extract_biophysical_features",
    "extract_features",
    "feature_matrix",
    "risk_flags",
    "normalize_sequence",
    "repeated_residue_fraction",
    "instability_proxy",
    "AMINO_ACIDS",
    "HYDROPHOBIC",
    "CHARGED",
    "POSITIVE",
    "NEGATIVE",
    "AROMATIC",
    "FEATURE_SPEC",
    "FEATURE_NAMES",
    "FeatureSpec",
]
