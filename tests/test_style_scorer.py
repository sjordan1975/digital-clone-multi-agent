"""Tests for agents/evaluator/style_scorer.py.

TDD=Full: style scoring is deterministic and testable without LLM calls.
The key mathematical property: score_style(text, profile_built_from_text) == 1.0
because both vectors are identical L2-normalized embeddings.

Scorer contract:
  - Input:  response string + StyleProfile with L2-normalized embedding
  - Output: float cosine similarity in [0.0, 1.0]
  - Same text as profile source → score == 1.0
  - Different stylistic fingerprint → lower score
  - Empty response → 0.0 (zero embedding dot profile)
"""

import pytest
from datetime import datetime, timezone

from tests.conftest import build_valid_email_message, build_valid_style_profile
from agents.style.embedder import embed_style_features
from agents.style.feature_extractor import extract_features
from models import StyleProfile


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _profile_from_text(text: str) -> StyleProfile:
    """Build a StyleProfile whose embedding was derived from a single text body."""
    from agents.style.feature_extractor import extract_features
    email = build_valid_email_message(body=text)
    features = extract_features([email])
    return StyleProfile(
        employee_name="test-user",
        style_features=features,
        style_embedding=embed_style_features(features),
        last_updated=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )


FORMAL_BODY = (
    "Dear Team, I am writing to provide an update on the current status of the pipeline. "
    "Please review the attached report at your earliest convenience and provide your feedback. "
    "Furthermore, I would appreciate your prompt attention to this matter. Thank you. "
    "Best regards."
)

CASUAL_BODY = "hey!! got it lol, yeah totally cool with that. gonna look at it asap. ok thanks!!"


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestStyleScorerInterface:
    """score_style is importable with the correct signature."""

    def test_function_importable(self):
        from agents.evaluator.style_scorer import score_style
        assert callable(score_style)

    def test_accepts_string_and_profile(self):
        from agents.evaluator.style_scorer import score_style
        profile = build_valid_style_profile()
        result = score_style("Hello, thanks for the update.", profile)
        assert result is not None


# ──────────────────────────────────────────────
# Return type and range
# ──────────────────────────────────────────────

class TestReturnType:
    """score_style returns a float in [0.0, 1.0]."""

    def test_returns_float(self):
        from agents.evaluator.style_scorer import score_style
        profile = build_valid_style_profile()
        result = score_style("Some response text.", profile)
        assert isinstance(result, float)

    def test_result_in_unit_interval(self):
        from agents.evaluator.style_scorer import score_style
        profile = build_valid_style_profile()
        result = score_style("Some response text.", profile)
        assert 0.0 <= result <= 1.0

    def test_result_in_unit_interval_formal_text(self):
        from agents.evaluator.style_scorer import score_style
        profile = _profile_from_text(FORMAL_BODY)
        result = score_style(CASUAL_BODY, profile)
        assert 0.0 <= result <= 1.0


# ──────────────────────────────────────────────
# Mathematical properties
# ──────────────────────────────────────────────

class TestMathematicalProperties:
    """Cosine similarity properties of L2-normalized vectors."""

    def test_identical_text_scores_one(self):
        """Profile built from text T, scored against text T → 1.0.

        Both vectors are the same L2-normalized unit vector.
        Dot product of a unit vector with itself = 1.0.
        """
        from agents.evaluator.style_scorer import score_style
        profile = _profile_from_text(FORMAL_BODY)
        result = score_style(FORMAL_BODY, profile)
        assert abs(result - 1.0) < 1e-5

    def test_matched_style_scores_higher_than_mismatched(self):
        """Formal text against formal profile > casual text against formal profile."""
        from agents.evaluator.style_scorer import score_style
        formal_profile = _profile_from_text(FORMAL_BODY)
        matched_score = score_style(FORMAL_BODY, formal_profile)
        mismatched_score = score_style(CASUAL_BODY, formal_profile)
        assert matched_score > mismatched_score

    def test_empty_response_returns_zero(self):
        """Empty string → early return 0.0 before feature extraction.

        Without this guard, extract_features would return formality_score=0.5
        (the neutral sentinel for "no formal/informal words found"), producing
        a non-zero unit vector and a spurious similarity score. An empty
        response has no stylistic content and should score 0.0.
        """
        from agents.evaluator.style_scorer import score_style
        profile = build_valid_style_profile()
        result = score_style("", profile)
        assert result == 0.0

    def test_score_is_non_negative(self):
        """Style feature vectors have non-negative components → cosine ≥ 0."""
        from agents.evaluator.style_scorer import score_style
        profile = _profile_from_text(FORMAL_BODY)
        result = score_style(CASUAL_BODY, profile)
        assert result >= 0.0


# ──────────────────────────────────────────────
# Known value
# ──────────────────────────────────────────────

class TestKnownValue:
    """Manual verification of the scoring pipeline."""

    def test_score_matches_manual_dot_product(self):
        """Manually compute dot product and verify it matches score_style output."""
        import numpy as np
        from agents.evaluator.style_scorer import score_style

        text = "Please review the attached report. Thank you for your attention."
        profile = _profile_from_text(text)

        # Manual computation: extract features from same text, embed, dot product
        email = build_valid_email_message(body=text)
        features = extract_features([email])
        response_vec = embed_style_features(features)

        expected = float(np.dot(
            np.array(profile.style_embedding, dtype=float),
            np.array(response_vec, dtype=float),
        ))

        result = score_style(text, profile)
        assert abs(result - expected) < 1e-6
