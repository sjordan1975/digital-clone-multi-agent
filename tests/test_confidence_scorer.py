"""Tests for agents/evaluator/confidence_scorer.py.

TDD=Full: confidence scoring is entirely algorithmic — no LLM calls.
All sub-components (_retrieval_relevance, _completeness, _uncertainty_free)
are tested independently and as part of the composite score.

Scorer contract:
  - Input:  response string + list[(KnowledgeChunk, float)] + StyleProfile
  - Output: float in [0.0, 1.0]
  - Formula: 0.4×retrieval_relevance + 0.4×completeness + 0.2×uncertainty_free
  - completeness = min(1.0, actual_words / profile.response_length_mean)
    Asymmetric: too-short penalised; too-long capped at 1.0 (style score
    already handles length deviation in both directions).
"""

import pytest

from tests.conftest import build_valid_knowledge_chunk, build_valid_style_profile
from models import StyleProfile
from agents.style.embedder import embed_style_features
from datetime import datetime, timezone


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _chunk_with_score(i: int = 0, score: float = 0.85) -> tuple:
    return (build_valid_knowledge_chunk(i), score)


def _chunks_with_scores(n: int, score: float = 0.85) -> list:
    return [_chunk_with_score(i, score) for i in range(n)]


def _profile_with_length(expected_words: float) -> StyleProfile:
    """Build a StyleProfile with a specific response_length_mean."""
    features = {
        "avg_sentence_length": 14.3,
        "vocabulary_richness": 0.68,
        "formality_score": 0.55,
        "punctuation_density": 0.04,
        "capitalization_rate": 0.08,
        "response_length_mean": expected_words,
        "question_frequency": 0.12,
        "exclamation_frequency": 0.03,
        "greeting_frequency": 0.25,
        "closing_frequency": 0.28,
        "technical_term_density": 0.18,
    }
    return StyleProfile(
        employee_name="test",
        style_features=features,
        style_embedding=embed_style_features(features),
        last_updated=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestConfidenceScorerInterface:
    """score_confidence and sub-components are importable."""

    def test_function_importable(self):
        from agents.evaluator.confidence_scorer import score_confidence
        assert callable(score_confidence)

    def test_sub_components_importable(self):
        from agents.evaluator.confidence_scorer import (
            _retrieval_relevance,
            _completeness,
            _uncertainty_free,
        )
        assert all(callable(f) for f in [_retrieval_relevance, _completeness, _uncertainty_free])

    def test_accepts_profile_argument(self):
        from agents.evaluator.confidence_scorer import score_confidence
        import inspect
        sig = inspect.signature(score_confidence)
        assert "profile" in sig.parameters


# ──────────────────────────────────────────────
# _retrieval_relevance
# ──────────────────────────────────────────────

class TestRetrievalRelevance:
    """Mean cosine score, clipped to [0, 1]."""

    def test_empty_returns_zero(self):
        from agents.evaluator.confidence_scorer import _retrieval_relevance
        assert _retrieval_relevance([]) == 0.0

    def test_single_chunk_returns_its_score(self):
        from agents.evaluator.confidence_scorer import _retrieval_relevance
        assert _retrieval_relevance([_chunk_with_score(score=0.7)]) == pytest.approx(0.7)

    def test_multiple_chunks_mean(self):
        from agents.evaluator.confidence_scorer import _retrieval_relevance
        chunks = [_chunk_with_score(i, score) for i, score in enumerate([0.6, 0.8, 1.0])]
        assert _retrieval_relevance(chunks) == pytest.approx(0.8)

    def test_clips_negative_scores_to_zero(self):
        from agents.evaluator.confidence_scorer import _retrieval_relevance
        chunk = build_valid_knowledge_chunk(0)
        result = _retrieval_relevance([(chunk, -0.5)])
        assert result == 0.0

    def test_clips_scores_above_one(self):
        from agents.evaluator.confidence_scorer import _retrieval_relevance
        chunk = build_valid_knowledge_chunk(0)
        result = _retrieval_relevance([(chunk, 1.5)])
        assert result == pytest.approx(1.0)


# ──────────────────────────────────────────────
# _completeness
# ──────────────────────────────────────────────

class TestCompleteness:
    """min(1.0, actual_words / expected_length) — asymmetric, one-sided."""

    def test_empty_response_returns_zero(self):
        from agents.evaluator.confidence_scorer import _completeness
        assert _completeness("", 100.0) == 0.0

    def test_half_expected_length_returns_half(self):
        from agents.evaluator.confidence_scorer import _completeness
        # 5 words / 10 expected = 0.5
        result = _completeness("one two three four five", 10.0)
        assert result == pytest.approx(0.5)

    def test_at_expected_length_returns_one(self):
        from agents.evaluator.confidence_scorer import _completeness
        # 4 words / 4 expected = 1.0
        result = _completeness("one two three four", 4.0)
        assert result == pytest.approx(1.0)

    def test_over_expected_length_capped_at_one(self):
        """Longer-than-expected is fully complete — style score handles verbosity."""
        from agents.evaluator.confidence_scorer import _completeness
        # 10 words / 4 expected → capped at 1.0
        result = _completeness("one two three four five six seven eight nine ten", 4.0)
        assert result == pytest.approx(1.0)

    def test_zero_expected_length_returns_one(self):
        """No baseline → can't penalise; return 1.0."""
        from agents.evaluator.confidence_scorer import _completeness
        assert _completeness("some response", 0.0) == 1.0

    def test_negative_expected_length_returns_one(self):
        from agents.evaluator.confidence_scorer import _completeness
        assert _completeness("some response", -5.0) == 1.0

    def test_short_response_against_allen_profile(self):
        """Allen's expected = 185 words; 'Thanks.' (1 word) → ~0.005."""
        from agents.evaluator.confidence_scorer import _completeness
        result = _completeness("Thanks.", 185.0)
        assert result == pytest.approx(1 / 185, abs=1e-6)


# ──────────────────────────────────────────────
# _uncertainty_free
# ──────────────────────────────────────────────

class TestUncertaintyFree:
    """1.0 for clean response; decreases 0.25 per hedging phrase, floored at 0."""

    def test_no_hedging_returns_one(self):
        from agents.evaluator.confidence_scorer import _uncertainty_free
        result = _uncertainty_free("Gradient descent minimizes the loss function.")
        assert result == 1.0

    def test_single_hedging_phrase_reduces_score(self):
        from agents.evaluator.confidence_scorer import _uncertainty_free
        result = _uncertainty_free("I think gradient descent minimizes the loss.")
        assert result == pytest.approx(0.75)

    def test_two_hedging_phrases_reduce_further(self):
        from agents.evaluator.confidence_scorer import _uncertainty_free
        result = _uncertainty_free("Maybe it converges, perhaps with a small learning rate.")
        assert result == pytest.approx(0.5)

    def test_four_hedging_phrases_floors_at_zero(self):
        from agents.evaluator.confidence_scorer import _uncertainty_free
        result = _uncertainty_free(
            "I think maybe it could be possibly related to the topic."
        )
        assert result == 0.0

    def test_hedging_is_case_insensitive(self):
        from agents.evaluator.confidence_scorer import _uncertainty_free
        result = _uncertainty_free("MAYBE this is the answer.")
        assert result == pytest.approx(0.75)

    def test_empty_response_returns_one(self):
        from agents.evaluator.confidence_scorer import _uncertainty_free
        assert _uncertainty_free("") == 1.0


# ──────────────────────────────────────────────
# Composite score
# ──────────────────────────────────────────────

class TestCompositeScore:
    """0.4×relevance + 0.4×completeness + 0.2×uncertainty_free."""

    def test_returns_float(self):
        from agents.evaluator.confidence_scorer import score_confidence
        profile = _profile_with_length(10)
        result = score_confidence("one two three four five six seven eight nine ten", _chunks_with_scores(3, 0.9), profile)
        assert isinstance(result, float)

    def test_result_in_unit_interval(self):
        from agents.evaluator.confidence_scorer import score_confidence
        profile = _profile_with_length(10)
        result = score_confidence("one two three four five", _chunks_with_scores(3, 0.9), profile)
        assert 0.0 <= result <= 1.0

    def test_perfect_inputs_returns_one(self):
        """relevance=1.0, completeness=1.0, uncertainty_free=1.0 → 1.0."""
        from agents.evaluator.confidence_scorer import score_confidence
        profile = _profile_with_length(3)
        # "one two three" = 3 words = exactly expected → completeness=1.0
        result = score_confidence("one two three", _chunks_with_scores(3, 1.0), profile)
        assert result == pytest.approx(1.0)

    def test_known_values(self):
        """Manual: 2 chunks at 0.7, 5-word response vs 10 expected, no hedging.
        relevance=0.7, completeness=5/10=0.5, uncertainty_free=1.0
        0.4×0.7 + 0.4×0.5 + 0.2×1.0 = 0.28 + 0.20 + 0.20 = 0.68
        """
        from agents.evaluator.confidence_scorer import score_confidence
        profile = _profile_with_length(10)
        result = score_confidence(
            "one two three four five",
            _chunks_with_scores(2, 0.7),
            profile,
        )
        assert result == pytest.approx(0.28 + 0.20 + 0.20, abs=1e-6)

    def test_hedging_reduces_composite_score(self):
        """Both responses exceed expected length (completeness=1.0 for both),
        so uncertainty_free is the only variable — hedged must score lower."""
        from agents.evaluator.confidence_scorer import score_confidence
        profile = _profile_with_length(3)  # expected=3 words; both responses exceed it
        clean = score_confidence("Gradient descent works.", _chunks_with_scores(3, 0.8), profile)
        hedged = score_confidence("I think it works.", _chunks_with_scores(3, 0.8), profile)
        assert clean > hedged

    def test_empty_chunks_penalises_relevance_not_completeness(self):
        """Empty chunks → relevance=0; completeness still reflects response length."""
        from agents.evaluator.confidence_scorer import score_confidence
        profile = _profile_with_length(4)
        # 4-word response = full completeness; no chunks = zero relevance; no hedging
        # 0.4×0 + 0.4×1.0 + 0.2×1.0 = 0.60
        result = score_confidence("one two three four", [], profile)
        assert result == pytest.approx(0.60)

    def test_short_response_penalises_completeness(self):
        """Short response against a long expected length → low completeness."""
        from agents.evaluator.confidence_scorer import score_confidence
        profile = _profile_with_length(100)
        short = score_confidence("Yes.", _chunks_with_scores(3, 0.9), profile)
        long = score_confidence(
            " ".join(["word"] * 100),
            _chunks_with_scores(3, 0.9),
            profile,
        )
        assert long > short
