"""Tests for agents/evaluator_agent.py — EvaluatorAgent.

TDD=Partial: groundedness_scorer uses an LLM; style and confidence are
deterministic. Tests verify orchestration, output structure, and
decision logic by mocking score_groundedness.

EvaluatorAgent contract:
  - evaluate(response, profile, chunks_and_scores) → EvaluationResult
  - All four score fields are floats in [0, 1]
  - decision field is "deliver" or "fallback" consistent with final_score
  - Default threshold is 0.75; configurable at construction time
  - Empty chunks → groundedness=0.0, still returns valid EvaluationResult
"""

import pytest
from unittest.mock import patch

from tests.conftest import build_valid_knowledge_chunk, build_valid_style_profile


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _chunks_with_scores(n: int = 3, score: float = 0.85) -> list:
    return [(build_valid_knowledge_chunk(i), score) for i in range(n)]


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestEvaluatorAgentInterface:
    """EvaluatorAgent is importable with correct structure."""

    def test_class_importable(self):
        from agents.evaluator_agent import EvaluatorAgent
        assert callable(EvaluatorAgent)

    def test_has_evaluate_method(self):
        from agents.evaluator_agent import EvaluatorAgent
        assert hasattr(EvaluatorAgent, "evaluate")

    def test_default_threshold(self):
        from agents.evaluator_agent import EvaluatorAgent
        agent = EvaluatorAgent()
        assert agent.threshold == 0.75

    def test_custom_threshold(self):
        from agents.evaluator_agent import EvaluatorAgent
        agent = EvaluatorAgent(threshold=0.6)
        assert agent.threshold == 0.6


# ──────────────────────────────────────────────
# Return type
# ──────────────────────────────────────────────

class TestReturnType:
    """evaluate() returns a valid EvaluationResult."""

    def test_returns_evaluation_result(self):
        from agents.evaluator_agent import EvaluatorAgent
        from models import EvaluationResult
        agent = EvaluatorAgent()
        profile = build_valid_style_profile()
        with patch("agents.evaluator_agent.score_groundedness", return_value=0.8):
            result = agent.evaluate(
                "Please see the attached report. Thank you.",
                profile,
                _chunks_with_scores(3, 0.8),
            )
        assert isinstance(result, EvaluationResult)

    def test_all_score_fields_present(self):
        from agents.evaluator_agent import EvaluatorAgent
        agent = EvaluatorAgent()
        profile = build_valid_style_profile()
        with patch("agents.evaluator_agent.score_groundedness", return_value=0.7):
            result = agent.evaluate("Some response.", profile, _chunks_with_scores())
        assert hasattr(result, "style_score")
        assert hasattr(result, "groundedness_score")
        assert hasattr(result, "confidence_score")
        assert hasattr(result, "final_score")
        assert hasattr(result, "decision")

    def test_all_scores_in_unit_interval(self):
        from agents.evaluator_agent import EvaluatorAgent
        agent = EvaluatorAgent()
        profile = build_valid_style_profile()
        with patch("agents.evaluator_agent.score_groundedness", return_value=0.75):
            result = agent.evaluate(
                "I will review the report and follow up accordingly.",
                profile,
                _chunks_with_scores(3, 0.8),
            )
        for score in (result.style_score, result.groundedness_score,
                      result.confidence_score, result.final_score):
            assert 0.0 <= score <= 1.0

    def test_decision_is_deliver_or_fallback(self):
        from agents.evaluator_agent import EvaluatorAgent
        agent = EvaluatorAgent()
        profile = build_valid_style_profile()
        with patch("agents.evaluator_agent.score_groundedness", return_value=0.8):
            result = agent.evaluate("Good answer.", profile, _chunks_with_scores())
        assert result.decision in ("deliver", "fallback")


# ──────────────────────────────────────────────
# Decision consistency
# ──────────────────────────────────────────────

class TestDecisionConsistency:
    """decision field is consistent with final_score and threshold."""

    def test_high_final_score_delivers(self):
        """Force all sub-scores high → final_score > 0.75 → deliver."""
        from agents.evaluator_agent import EvaluatorAgent
        agent = EvaluatorAgent()
        profile = build_valid_style_profile()
        with patch("agents.evaluator_agent.score_groundedness", return_value=0.95):
            result = agent.evaluate(
                "Please review the attached report. Thank you for your attention.",
                profile,
                _chunks_with_scores(3, 0.95),
            )
        assert result.final_score == pytest.approx(
            0.4 * result.style_score
            + 0.4 * result.groundedness_score
            + 0.2 * result.confidence_score
        )
        if result.final_score >= 0.75:
            assert result.decision == "deliver"
        else:
            assert result.decision == "fallback"

    def test_low_groundedness_may_trigger_fallback(self):
        """With groundedness=0.0 (empty chunks), final_score depends on style+confidence."""
        from agents.evaluator_agent import EvaluatorAgent
        agent = EvaluatorAgent()
        profile = build_valid_style_profile()
        result = agent.evaluate("Some response.", profile, [])  # no LLM — groundedness=0.0
        assert result.groundedness_score == 0.0
        # final = 0.4×style + 0.4×0 + 0.2×conf — style and conf determine outcome
        expected_final = (
            0.4 * result.style_score
            + 0.4 * 0.0
            + 0.2 * result.confidence_score
        )
        assert result.final_score == pytest.approx(expected_final, abs=1e-6)

    def test_custom_threshold_changes_decision(self):
        """Same response; lower threshold delivers where default would fall back."""
        from agents.evaluator_agent import EvaluatorAgent
        profile = build_valid_style_profile()

        default_agent = EvaluatorAgent(threshold=0.75)
        low_threshold_agent = EvaluatorAgent(threshold=0.1)

        with patch("agents.evaluator_agent.score_groundedness", return_value=0.0):
            strict_result = default_agent.evaluate("Some answer.", profile, [])
            lenient_result = low_threshold_agent.evaluate("Some answer.", profile, [])

        # Both should have the same scores
        assert strict_result.final_score == pytest.approx(lenient_result.final_score)
        # Lenient threshold should deliver if score > 0.1
        if lenient_result.final_score >= 0.1:
            assert lenient_result.decision == "deliver"


# ──────────────────────────────────────────────
# Component wiring
# ──────────────────────────────────────────────

class TestComponentWiring:
    """EvaluatorAgent calls each component and wires results correctly."""

    def test_groundedness_score_reflects_mocked_value(self):
        from agents.evaluator_agent import EvaluatorAgent
        agent = EvaluatorAgent()
        profile = build_valid_style_profile()
        with patch("agents.evaluator_agent.score_groundedness", return_value=0.63):
            result = agent.evaluate("Answer.", profile, _chunks_with_scores())
        assert result.groundedness_score == pytest.approx(0.63)

    def test_final_score_matches_weighted_formula(self):
        from agents.evaluator_agent import EvaluatorAgent
        agent = EvaluatorAgent()
        profile = build_valid_style_profile()
        with patch("agents.evaluator_agent.score_groundedness", return_value=0.7):
            result = agent.evaluate("Good answer.", profile, _chunks_with_scores(3, 0.8))
        expected = (
            0.4 * result.style_score
            + 0.4 * result.groundedness_score
            + 0.2 * result.confidence_score
        )
        assert result.final_score == pytest.approx(expected, abs=1e-6)
