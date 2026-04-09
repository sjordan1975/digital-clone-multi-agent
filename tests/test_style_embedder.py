"""Tests for agents/style/embedder.py.

TDD=Yes (fully deterministic after rewrite): the embedder is pure numpy —
no SentenceTransformer, no mocking needed. Feature scaling and L2
normalization are deterministic given the same input.

Design: features → min-max scale to [0, 1] → L2 normalize → embedding
The feature vector IS the embedding (classical stylometry approach).
"""

import math

import numpy as np
import pytest

from agents.style.embedder import (
    FEATURE_KEYS,
    FEATURE_RANGES,
    STYLE_EMBEDDING_DIM,
    _scale_features,
    embed_style_features,
)
from tests.conftest import build_valid_style_profile

# ──────────────────────────────────────────────
# Shared test data
# ──────────────────────────────────────────────

VALID_FEATURES = build_valid_style_profile().style_features

ZERO_FEATURES = {k: 0.0 for k in FEATURE_KEYS}

# Features at the maximum of their defined ranges
MAX_FEATURES = {
    "avg_sentence_length":    50.0,
    "vocabulary_richness":    1.0,
    "formality_score":        1.0,
    "punctuation_density":    1.0,
    "capitalization_rate":    1.0,
    "response_length_mean":   500.0,
    "question_frequency":     5.0,
    "exclamation_frequency":  5.0,
    "greeting_frequency":     1.0,
    "closing_frequency":      1.0,
    "technical_term_density": 1.0,
}


# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

class TestConstants:
    """FEATURE_KEYS and FEATURE_RANGES define the embedding contract."""

    def test_feature_keys_has_11_entries(self):
        assert len(FEATURE_KEYS) == 11

    def test_feature_ranges_covers_all_keys(self):
        assert set(FEATURE_RANGES.keys()) == set(FEATURE_KEYS)

    def test_style_embedding_dim_matches_feature_count(self):
        assert STYLE_EMBEDDING_DIM == len(FEATURE_KEYS)

    def test_all_ranges_valid(self):
        """Each range must be (lo, hi) with lo < hi."""
        for key, (lo, hi) in FEATURE_RANGES.items():
            assert lo < hi, f"{key}: lo={lo} must be less than hi={hi}"


# ──────────────────────────────────────────────
# _scale_features
# ──────────────────────────────────────────────

class TestScaleFeatures:
    """Min-max scaling maps features to [0, 1]."""

    def test_returns_numpy_array(self):
        result = _scale_features(VALID_FEATURES)
        assert isinstance(result, np.ndarray)

    def test_returns_correct_length(self):
        result = _scale_features(VALID_FEATURES)
        assert len(result) == STYLE_EMBEDDING_DIM

    def test_all_values_in_unit_interval(self):
        result = _scale_features(VALID_FEATURES)
        assert np.all(result >= 0.0) and np.all(result <= 1.0)

    def test_min_value_scales_to_zero(self):
        """Feature at range minimum → scaled value = 0.0."""
        features = {k: 0.0 for k in FEATURE_KEYS}  # all at min
        result = _scale_features(features)
        assert np.all(result == pytest.approx(0.0))

    def test_max_value_scales_to_one(self):
        """Feature at range maximum → scaled value = 1.0."""
        result = _scale_features(MAX_FEATURES)
        assert np.all(result == pytest.approx(1.0))

    def test_out_of_range_clipped(self):
        """Values outside defined range are clipped to [0, 1]."""
        extreme = {k: 9999.0 for k in FEATURE_KEYS}
        result = _scale_features(extreme)
        assert np.all(result == pytest.approx(1.0))

    def test_missing_keys_default_to_zero(self):
        """Missing feature keys default to 0.0 (lower bound → 0.0 scaled)."""
        result = _scale_features({})
        assert np.all(result == pytest.approx(0.0))

    def test_consistent_ordering(self):
        """Output position matches FEATURE_KEYS order."""
        features = {k: 0.0 for k in FEATURE_KEYS}
        # Set only response_length_mean to max → only its position should be 1.0
        features["response_length_mean"] = 500.0
        result = _scale_features(features)
        idx = FEATURE_KEYS.index("response_length_mean")
        assert result[idx] == pytest.approx(1.0)
        # All others should be 0.0
        assert sum(result) == pytest.approx(1.0)


# ──────────────────────────────────────────────
# embed_style_features — interface
# ──────────────────────────────────────────────

class TestEmbedStyleFeaturesInterface:
    """embed_style_features returns a list of floats with correct shape."""

    def test_returns_list(self):
        result = embed_style_features(VALID_FEATURES)
        assert isinstance(result, list)

    def test_returns_floats(self):
        result = embed_style_features(VALID_FEATURES)
        assert all(isinstance(v, float) for v in result)

    def test_returns_correct_dimension(self):
        result = embed_style_features(VALID_FEATURES)
        assert len(result) == STYLE_EMBEDDING_DIM


# ──────────────────────────────────────────────
# embed_style_features — normalization
# ──────────────────────────────────────────────

class TestEmbedStyleFeaturesNormalization:
    """Output is L2-normalized (norm = 1.0) for cosine similarity."""

    def test_l2_norm_is_one(self):
        result = embed_style_features(VALID_FEATURES)
        norm = math.sqrt(sum(v ** 2 for v in result))
        assert norm == pytest.approx(1.0, abs=1e-5)

    def test_max_features_normalized(self):
        result = embed_style_features(MAX_FEATURES)
        norm = math.sqrt(sum(v ** 2 for v in result))
        assert norm == pytest.approx(1.0, abs=1e-5)

    def test_zero_features_returns_zero_vector(self):
        """All-zero input: no meaningful direction, returns zero vector."""
        result = embed_style_features(ZERO_FEATURES)
        assert all(v == pytest.approx(0.0) for v in result)


# ──────────────────────────────────────────────
# embed_style_features — determinism and sensitivity
# ──────────────────────────────────────────────

class TestEmbedStyleFeaturesDeterminism:
    """Same features → same embedding; different features → different embedding."""

    def test_same_features_same_result(self):
        assert embed_style_features(VALID_FEATURES) == embed_style_features(VALID_FEATURES)

    def test_different_features_different_result(self):
        result_a = embed_style_features(VALID_FEATURES)
        result_b = embed_style_features(MAX_FEATURES)
        assert result_a != result_b

    def test_single_feature_change_changes_embedding(self):
        features_a = dict(VALID_FEATURES)
        features_b = dict(VALID_FEATURES)
        features_b["formality_score"] = 0.0  # change one feature
        assert embed_style_features(features_a) != embed_style_features(features_b)


# ──────────────────────────────────────────────
# Cosine similarity sanity check
# ──────────────────────────────────────────────

class TestCosineSimilarity:
    """Verify cosine similarity behaves correctly on L2-normalized vectors."""

    def test_identical_features_cosine_similarity_is_one(self):
        vec = np.array(embed_style_features(VALID_FEATURES))
        similarity = float(np.dot(vec, vec))
        assert similarity == pytest.approx(1.0, abs=1e-5)

    def test_similar_features_high_cosine_similarity(self):
        """Slightly different features should still score > 0.9."""
        features_b = dict(VALID_FEATURES)
        features_b["formality_score"] = VALID_FEATURES["formality_score"] * 1.05
        vec_a = np.array(embed_style_features(VALID_FEATURES))
        vec_b = np.array(embed_style_features(features_b))
        similarity = float(np.dot(vec_a, vec_b))
        assert similarity > 0.9

    def test_opposite_features_low_cosine_similarity(self):
        """Very different features should score significantly below 1.0."""
        vec_a = np.array(embed_style_features(ZERO_FEATURES))
        vec_b = np.array(embed_style_features(MAX_FEATURES))
        # zero vector has norm 0, so this degenerates — use near-zero instead
        near_zero = {k: 0.01 for k in FEATURE_KEYS}
        vec_a = np.array(embed_style_features(near_zero))
        similarity = float(np.dot(vec_a, vec_b))
        assert similarity < 0.99
