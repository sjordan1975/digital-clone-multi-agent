"""Tests for agents/style/incremental.py.

TDD=Yes: Weighted averaging is fully deterministic.
All tests use fixed inputs and verify exact output values.

The formula: updated = (1 - α) × current + α × new
Applied independently to each of the 11 style feature values.
"""

import pytest

from tests.conftest import build_valid_style_profile

# ──────────────────────────────────────────────
# Shared test data
# ──────────────────────────────────────────────

CURRENT = {
    "avg_sentence_length":    10.0,
    "vocabulary_richness":    0.60,
    "formality_score":        0.50,
    "punctuation_density":    0.05,
    "capitalization_rate":    0.06,
    "response_length_mean":   100.0,
    "question_frequency":     0.20,
    "exclamation_frequency":  0.04,
    "greeting_frequency":     0.30,
    "closing_frequency":      0.35,
    "technical_term_density": 0.10,
}

NEW = {
    "avg_sentence_length":    20.0,
    "vocabulary_richness":    0.80,
    "formality_score":        0.70,
    "punctuation_density":    0.10,
    "capitalization_rate":    0.12,
    "response_length_mean":   200.0,
    "question_frequency":     0.40,
    "exclamation_frequency":  0.08,
    "greeting_frequency":     0.60,
    "closing_frequency":      0.70,
    "technical_term_density": 0.20,
}


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestIncrementalUpdateInterface:
    """incremental_update is importable with correct signature."""

    def test_function_importable(self):
        from agents.style.incremental import incremental_update
        assert callable(incremental_update)

    def test_accepts_current_new_alpha(self):
        import inspect
        from agents.style.incremental import incremental_update
        params = inspect.signature(incremental_update).parameters
        assert "current_features" in params
        assert "new_features" in params
        assert "alpha" in params

    def test_default_alpha_is_0_3(self):
        import inspect
        from agents.style.incremental import incremental_update
        default = inspect.signature(incremental_update).parameters["alpha"].default
        assert default == pytest.approx(0.3)

    def test_returns_dict(self):
        from agents.style.incremental import incremental_update
        result = incremental_update(CURRENT, NEW)
        assert isinstance(result, dict)


# ──────────────────────────────────────────────
# Formula correctness
# ──────────────────────────────────────────────

class TestIncrementalUpdateFormula:
    """Weighted average formula applied correctly to feature values."""

    def test_alpha_zero_returns_current_unchanged(self):
        """α=0: 100% historical — profile never changes."""
        from agents.style.incremental import incremental_update
        result = incremental_update(CURRENT, NEW, alpha=0.0)
        for key in CURRENT:
            assert result[key] == pytest.approx(CURRENT[key])

    def test_alpha_one_returns_new_values(self):
        """α=1: 100% new batch — replaces profile entirely."""
        from agents.style.incremental import incremental_update
        result = incremental_update(CURRENT, NEW, alpha=1.0)
        for key in NEW:
            assert result[key] == pytest.approx(NEW[key])

    def test_alpha_0_3_weighted_correctly(self):
        """α=0.3: 70% current + 30% new for each feature."""
        from agents.style.incremental import incremental_update
        result = incremental_update(CURRENT, NEW, alpha=0.3)
        # avg_sentence_length: (0.7 × 10.0) + (0.3 × 20.0) = 7.0 + 6.0 = 13.0
        assert result["avg_sentence_length"] == pytest.approx(13.0)

    def test_formula_applied_to_all_features(self):
        """Every key in current_features gets updated."""
        from agents.style.incremental import incremental_update
        result = incremental_update(CURRENT, NEW, alpha=0.3)
        for key in CURRENT:
            expected = (1 - 0.3) * CURRENT[key] + 0.3 * NEW[key]
            assert result[key] == pytest.approx(expected), f"Wrong value for {key}"

    def test_identical_features_unchanged(self):
        """Updating with the same values leaves profile unchanged regardless of alpha."""
        from agents.style.incremental import incremental_update
        result = incremental_update(CURRENT, CURRENT, alpha=0.5)
        for key in CURRENT:
            assert result[key] == pytest.approx(CURRENT[key])

    def test_result_preserves_all_keys(self):
        """Output dict contains every key from current_features."""
        from agents.style.incremental import incremental_update
        result = incremental_update(CURRENT, NEW, alpha=0.3)
        assert set(result.keys()) == set(CURRENT.keys())


# ──────────────────────────────────────────────
# Alpha validation
# ──────────────────────────────────────────────

class TestAlphaValidation:
    """Alpha must be in [0, 1]; values outside raise ValueError."""

    def test_alpha_below_zero_raises(self):
        from agents.style.incremental import incremental_update
        with pytest.raises(ValueError, match="alpha"):
            incremental_update(CURRENT, NEW, alpha=-0.1)

    def test_alpha_above_one_raises(self):
        from agents.style.incremental import incremental_update
        with pytest.raises(ValueError, match="alpha"):
            incremental_update(CURRENT, NEW, alpha=1.1)

    def test_alpha_exactly_zero_is_valid(self):
        from agents.style.incremental import incremental_update
        result = incremental_update(CURRENT, NEW, alpha=0.0)
        assert isinstance(result, dict)

    def test_alpha_exactly_one_is_valid(self):
        from agents.style.incremental import incremental_update
        result = incremental_update(CURRENT, NEW, alpha=1.0)
        assert isinstance(result, dict)


# ──────────────────────────────────────────────
# Edge cases
# ──────────────────────────────────────────────

class TestIncrementalUpdateEdgeCases:
    """Missing keys and integration with existing infrastructure."""

    def test_missing_key_in_new_falls_back_to_current(self):
        """If new_features is missing a key, current value is preserved."""
        from agents.style.incremental import incremental_update
        partial_new = {"avg_sentence_length": 20.0}  # only one key
        result = incremental_update(CURRENT, partial_new, alpha=0.3)
        # avg_sentence_length updated normally
        assert result["avg_sentence_length"] == pytest.approx(13.0)
        # all other keys unchanged (fallback to current)
        for key in CURRENT:
            if key != "avg_sentence_length":
                assert result[key] == pytest.approx(CURRENT[key])

    def test_result_valid_for_embed_style_features(self):
        """Updated features can be passed directly to embed_style_features."""
        from agents.style.embedder import embed_style_features
        from agents.style.incremental import incremental_update
        result = incremental_update(CURRENT, NEW, alpha=0.3)
        embedding = embed_style_features(result)
        assert len(embedding) == 11

    def test_multiple_updates_converge(self):
        """Repeated updates with same new batch converge toward new values."""
        from agents.style.incremental import incremental_update
        profile = dict(CURRENT)
        for _ in range(50):
            profile = incremental_update(profile, NEW, alpha=0.3)
        # After many updates, profile should be close to NEW
        for key in CURRENT:
            assert abs(profile[key] - NEW[key]) < abs(CURRENT[key] - NEW[key])
