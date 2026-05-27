"""Tests for contact prediction module."""

import numpy as np
import pytest
import torch
from transformers import AutoModel, AutoTokenizer

from protein_triage.features.contact_prediction import (
    ContactPredictor,
    extract_contact_features,
)


@pytest.fixture(scope="module")
def contact_predictor():
    """Load ESM-2 8M model once for all contact tests."""
    model_name = "facebook/esm2_t6_8M_UR50D"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, output_attentions=True)
    return ContactPredictor(model, tokenizer, threshold=0.5, device="cpu")


def test_contact_predictor_returns_dict(contact_predictor):
    result = contact_predictor.predict_contacts("ACDEFGHIKLMNPQRSTVWY")
    assert isinstance(result, dict)
    assert "contact_probs" in result
    assert "contact_map" in result
    assert "contact_density" in result
    assert "long_range_frac" in result


def test_contact_probs_shape(contact_predictor):
    seq = "ACDEFGHIKL"
    L = len(seq)
    result = contact_predictor.predict_contacts(seq)
    assert result["contact_probs"].shape == (L, L)


def test_contact_map_binary(contact_predictor):
    result = contact_predictor.predict_contacts("ACDEFGHIKLMNPQRSTVWY")
    cmap = result["contact_map"]
    assert cmap.dtype == bool
    assert cmap.shape[0] == cmap.shape[1]


def test_contact_density_in_range(contact_predictor):
    result = contact_predictor.predict_contacts("ACDEFGHIKLMNPQRSTVWY")
    assert 0.0 <= result["contact_density"] <= 1.0


def test_long_range_frac_in_range(contact_predictor):
    result = contact_predictor.predict_contacts("ACDEFGHIKLMNPQRSTVWY")
    assert 0.0 <= result["long_range_frac"] <= 1.0


def test_extract_contact_features_shape(contact_predictor):
    result = contact_predictor.predict_contacts("ACDEFGHIKLMNPQRSTVWY")
    feats = extract_contact_features(result)
    assert isinstance(feats, np.ndarray)
    assert feats.shape == (6,)
    assert feats.dtype == np.float32


def test_short_sequence(contact_predictor):
    """Very short sequences should not crash."""
    result = contact_predictor.predict_contacts("AAAA")
    assert result["contact_probs"].shape == (4, 4)


def test_apc_correction():
    """APC correction should reduce background in attention maps."""
    attn = np.random.rand(20, 20).astype(np.float64)
    corrected = ContactPredictor._apc_correction(attn)
    assert corrected.shape == attn.shape
    assert corrected.min() >= 0.0
    assert corrected.max() <= 1.0
