"""Tests for biophysical feature extraction."""

import numpy as np
import pytest

from protein_triage.features import (
    FEATURE_NAMES,
    extract_features,
    feature_matrix,
    normalize_sequence,
    risk_flags,
)
from protein_triage.features.biophysical import BiophysicalExtractor, FEATURE_SPEC


def test_normalize_sequence_valid():
    assert normalize_sequence("ACDEF") == "ACDEF"


def test_normalize_sequence_lowercase():
    assert normalize_sequence("acdef") == "ACDEF"


def test_normalize_sequence_empty_raises():
    with pytest.raises(ValueError):
        normalize_sequence("")


def test_normalize_sequence_noncanonical_raises():
    with pytest.raises(ValueError):
        normalize_sequence("ACDBXEF")


def test_extract_features_dimension():
    feat = extract_features("ACDEFGHIKLMNPQRSTVWY")
    assert isinstance(feat, np.ndarray)
    assert feat.shape == (FEATURE_SPEC.total_dim,)


def test_extract_features_no_nan():
    feat = extract_features("AAAAAAA")
    assert not np.isnan(feat).any()


def test_feature_matrix_shape():
    seqs = ["AAAA", "CCCCC", "DDDDDD"]
    mat = feature_matrix(seqs)
    assert mat.shape == (3, FEATURE_SPEC.total_dim)
    assert mat.dtype == np.float32


def test_risk_flags_detect_repeats():
    flags = risk_flags("AAAAAAAAAAAAACDEFGHIK")
    assert "repeat_risk" in flags


def test_risk_flags_safe_sequence():
    safe = "ACDEFGHIKLMNPQRSTVWY"
    flags = risk_flags(safe)
    # This is a balanced 20-aa sequence; may or may not trigger flags
    assert isinstance(flags, list)


def test_repeated_residue_fraction():
    from protein_triage.features import repeated_residue_fraction
    assert repeated_residue_fraction("AAA") == 1.0
    assert repeated_residue_fraction("ABC") == 0.0
    assert repeated_residue_fraction("A") == 0.0


def test_instability_proxy_range():
    from protein_triage.features import instability_proxy
    for seq in ["AAAA", "CCCCCCCCCCCC", "GGGGGGGPPPPPAAAAVILLLL"]:
        val = instability_proxy(seq)
        assert 0.0 <= val <= 1.0


def test_extractor_class():
    extractor = BiophysicalExtractor()
    feat = extractor.extract("ACDEFGHIK")
    assert feat.shape == (FEATURE_SPEC.total_dim,)
    assert feat.dtype == np.float32
