"""Interpretable biophysical features for protein/peptide sequences.

Extracts sequence-level features that are commonly used in developability
assessment: length, amino acid composition, hydrophobicity, charge,
aromatic content, repeat propensity, and instability proxy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# Canonical 20 amino acids
AMINO_ACIDS = sorted("ACDEFGHIKLMNPQRSTVWY")

# Physicochemical groupings
HYDROPHOBIC = set("AILMFWVY")
CHARGED = set("DEKRH")
POSITIVE = set("KRH")
NEGATIVE = set("DE")
AROMATIC = set("FWY")
SMALL = set("AGST")
FLEXIBLE = set("GP")

# Kyte-Doolittle hydrophobicity scale (normalized)
KD_HYDROPHOBICITY = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}


@dataclass(frozen=True)
class BiophysicalSpec:
    """Names of all biophysical features (31 dimensions)."""

    base_names: list[str]
    aa_names: list[str]

    @property
    def all_names(self) -> list[str]:
        return self.base_names + self.aa_names

    @property
    def total_dim(self) -> int:
        return len(self.base_names) + len(self.aa_names)


FEATURE_SPEC = BiophysicalSpec(
    base_names=[
        "length_scaled",
        "hydrophobic_fraction",
        "charged_fraction",
        "positive_fraction",
        "negative_fraction",
        "cys_fraction",
        "pro_fraction",
        "gly_fraction",
        "aromatic_fraction",
        "repeat_fraction",
        "instability_proxy",
        "kd_hydrophobicity_mean",
        "small_fraction",
        "flexible_fraction",
    ],
    aa_names=[f"aa_{aa}" for aa in AMINO_ACIDS],
)

FEATURE_DIM = FEATURE_SPEC.total_dim  # 34


class BiophysicalExtractor:
    """Extract interpretable biophysical features from sequences."""

    @staticmethod
    def normalize(sequence: str) -> str:
        seq = str(sequence).strip().upper()
        if not seq:
            raise ValueError("sequence must not be empty")
        invalid = sorted(set(seq) - set(AMINO_ACIDS))
        if invalid:
            raise ValueError(
                f"non-canonical amino acids in sequence: {''.join(invalid)}"
            )
        return seq

    @staticmethod
    def repeated_residue_fraction(seq: str) -> float:
        """Fraction of consecutive identical residues."""
        if len(seq) <= 1:
            return 0.0
        repeats = sum(1 for a, b in zip(seq, seq[1:]) if a == b)
        return repeats / (len(seq) - 1)

    @staticmethod
    def instability_proxy(seq: str) -> float:
        """A toy developability risk proxy (not the biochemical instability index)."""
        n = len(seq)
        cys = seq.count("C") / n
        pro = seq.count("P") / n
        gly = seq.count("G") / n
        hydrophobic = sum(1 for aa in seq if aa in HYDROPHOBIC) / n
        repeat = BiophysicalExtractor.repeated_residue_fraction(seq)
        return min(
            1.0,
            1.8 * cys
            + 0.7 * pro
            + 0.5 * gly
            + 0.5 * max(0.0, hydrophobic - 0.45)
            + repeat,
        )

    @staticmethod
    def extract(sequence: str) -> np.ndarray:
        """Extract biophysical features for a single sequence -> (34,) float32."""
        seq = BiophysicalExtractor.normalize(sequence)
        L = len(seq)
        aa_counts = {aa: seq.count(aa) for aa in AMINO_ACIDS}

        base = [
            min(L / 150.0, 1.5),
            sum(1 for aa in seq if aa in HYDROPHOBIC) / L,
            sum(1 for aa in seq if aa in CHARGED) / L,
            sum(1 for aa in seq if aa in POSITIVE) / L,
            sum(1 for aa in seq if aa in NEGATIVE) / L,
            aa_counts["C"] / L,
            aa_counts["P"] / L,
            aa_counts["G"] / L,
            sum(1 for aa in seq if aa in AROMATIC) / L,
            BiophysicalExtractor.repeated_residue_fraction(seq),
            BiophysicalExtractor.instability_proxy(seq),
            sum(KD_HYDROPHOBICITY[aa] for aa in seq) / L,
            sum(1 for aa in seq if aa in SMALL) / L,
            sum(1 for aa in seq if aa in FLEXIBLE) / L,
        ]
        composition = [aa_counts[aa] / L for aa in AMINO_ACIDS]
        return np.array(base + composition, dtype=np.float32)

    @staticmethod
    def extract_batch(sequences: list[str]) -> np.ndarray:
        return np.vstack(
            [BiophysicalExtractor.extract(seq) for seq in sequences]
        ).astype(np.float32)

    @staticmethod
    def risk_flags(sequence: str) -> list[str]:
        """Return human-readable risk flags for a sequence."""
        seq = BiophysicalExtractor.normalize(sequence)
        L = len(seq)
        feats = BiophysicalExtractor.extract(seq)
        flags: list[str] = []

        if L < 8 or L > 140:
            flags.append("length_out_of_range")
        if feats[1] > 0.48:
            flags.append("high_hydrophobicity")
        if feats[2] < 0.08 or feats[2] > 0.38:
            flags.append("charge_imbalance")
        if feats[5] > 0.08:
            flags.append("too_many_cys")
        if feats[9] > 0.14:
            flags.append("repeat_risk")
        if feats[10] > 0.33:
            flags.append("instability_proxy_high")
        return flags or ["none"]


# Convenience function
def extract_biophysical_features(sequences: list[str]) -> np.ndarray:
    return BiophysicalExtractor.extract_batch(sequences)
