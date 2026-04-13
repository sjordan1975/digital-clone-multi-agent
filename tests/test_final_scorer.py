"""Tests for agents/evaluator/final_scorer.py.

TDD=Full: pure arithmetic — fully testable without any mocking.

Scorer contract:
  - Input:  three score floats + optional weight floats
  - Output: style_weight×style + groundedness_weight×groundedness + confidence_weight×confidence
  - Default weights: 0.4 / 0.4 / 0.2 (spec values)
  - Custom weights respected when provided
  - All 1.0 inputs with default weights → 1.0 output
  - All 0.0 inputs → 0.0 output
"""

import pytest


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestFinalScorerInterface:
    """compute_final_score and weight constants are importable."""

    def test_function_importable(self):
        from agents.evaluator.final_scorer import compute_final_score
        assert callable(compute_final_score)

    def test_weight_constants_exported(self):
        from agents.evaluator.final_scorer import (
            STYLE_WEIGHT,
            GROUNDEDNESS_WEIGHT,
            CONFIDENCE_WEIGHT,
        )
        assert STYLE_WEIGHT == 0.4
        assert GROUNDEDNESS_WEIGHT == 0.4
        assert CONFIDENCE_WEIGHT == 0.2

    def test_weights_sum_to_one(self):
        from agents.evaluator.final_scorer import (
            STYLE_WEIGHT,
            GROUNDEDNESS_WEIGHT,
            CONFIDENCE_WEIGHT,
        )
        assert STYLE_WEIGHT + GROUNDEDNESS_WEIGHT + CONFIDENCE_WEIGHT == pytest.approx(1.0)


# ──────────────────────────────────────────────
# Return type
# ──────────────────────────────────────────────

class TestReturnType:
    """compute_final_score returns a float."""

    def test_returns_float(self):
        from agents.evaluator.final_scorer import compute_final_score
        result = compute_final_score(0.8, 0.7, 0.9)
        assert isinstance(result, float)


# ──────────────────────────────────────────────
# Formula correctness
# ──────────────────────────────────────────────

class TestFormulaCorrectness:
    """Verifies the 0.4×S + 0.4×G + 0.2×C formula."""

    def test_all_ones(self):
        from agents.evaluator.final_scorer import compute_final_score
        assert compute_final_score(1.0, 1.0, 1.0) == pytest.approx(1.0)

    def test_all_zeros(self):
        from agents.evaluator.final_scorer import compute_final_score
        assert compute_final_score(0.0, 0.0, 0.0) == pytest.approx(0.0)

    def test_known_values_a(self):
        """0.4×0.9 + 0.4×0.8 + 0.2×0.7 = 0.36 + 0.32 + 0.14 = 0.82"""
        from agents.evaluator.final_scorer import compute_final_score
        result = compute_final_score(0.9, 0.8, 0.7)
        assert result == pytest.approx(0.82)

    def test_known_values_b(self):
        """0.4×0.5 + 0.4×0.6 + 0.2×0.4 = 0.20 + 0.24 + 0.08 = 0.52"""
        from agents.evaluator.final_scorer import compute_final_score
        result = compute_final_score(0.5, 0.6, 0.4)
        assert result == pytest.approx(0.52)

    def test_style_dominates_confidence(self):
        """Style weight (0.4) > confidence weight (0.2): bumping style has more impact."""
        from agents.evaluator.final_scorer import compute_final_score
        base = compute_final_score(0.5, 0.5, 0.5)
        style_bump = compute_final_score(0.6, 0.5, 0.5)
        conf_bump = compute_final_score(0.5, 0.5, 0.6)
        assert style_bump - base > conf_bump - base

    def test_style_and_groundedness_equal_weight(self):
        """Style and groundedness have equal weight — symmetric bumps produce equal deltas."""
        from agents.evaluator.final_scorer import compute_final_score
        base = compute_final_score(0.5, 0.5, 0.5)
        style_bump = compute_final_score(0.6, 0.5, 0.5)
        grnd_bump = compute_final_score(0.5, 0.6, 0.5)
        assert style_bump - base == pytest.approx(grnd_bump - base)

    @pytest.mark.parametrize("s,g,c", [
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.75, 0.75, 0.75),
    ])
    def test_parametrized_formula(self, s, g, c):
        from agents.evaluator.final_scorer import compute_final_score
        expected = 0.4 * s + 0.4 * g + 0.2 * c
        assert compute_final_score(s, g, c) == pytest.approx(expected)


# ──────────────────────────────────────────────
# Custom weights
# ──────────────────────────────────────────────

class TestCustomWeights:
    """Weights are configurable; defaults match the spec."""

    def test_custom_weights_applied(self):
        """0.6×0.8 + 0.3×0.5 + 0.1×0.2 = 0.48 + 0.15 + 0.02 = 0.65"""
        from agents.evaluator.final_scorer import compute_final_score
        result = compute_final_score(
            0.8, 0.5, 0.2,
            style_weight=0.6,
            groundedness_weight=0.3,
            confidence_weight=0.1,
        )
        assert result == pytest.approx(0.65)

    def test_groundedness_heavy_weights(self):
        """Factual domain: 0.2×S + 0.6×G + 0.2×C."""
        from agents.evaluator.final_scorer import compute_final_score
        result = compute_final_score(
            0.5, 0.9, 0.5,
            style_weight=0.2,
            groundedness_weight=0.6,
            confidence_weight=0.2,
        )
        assert result == pytest.approx(0.2 * 0.5 + 0.6 * 0.9 + 0.2 * 0.5)

    def test_default_weights_match_spec_constants(self):
        """Calling with explicit spec constants produces same result as defaults."""
        from agents.evaluator.final_scorer import (
            compute_final_score,
            STYLE_WEIGHT,
            GROUNDEDNESS_WEIGHT,
            CONFIDENCE_WEIGHT,
        )
        default = compute_final_score(0.7, 0.8, 0.6)
        explicit = compute_final_score(
            0.7, 0.8, 0.6,
            style_weight=STYLE_WEIGHT,
            groundedness_weight=GROUNDEDNESS_WEIGHT,
            confidence_weight=CONFIDENCE_WEIGHT,
        )
        assert default == pytest.approx(explicit)


# ──────────────────────────────────────────────
# EvaluatorAgent weight configurability
# ──────────────────────────────────────────────

class TestEvaluatorAgentWeights:
    """EvaluatorAgent stores weights and passes them to compute_final_score."""

    def test_default_weights_on_agent(self):
        from agents.evaluator_agent import EvaluatorAgent
        from agents.evaluator.final_scorer import STYLE_WEIGHT, GROUNDEDNESS_WEIGHT, CONFIDENCE_WEIGHT
        agent = EvaluatorAgent()
        assert agent.style_weight == STYLE_WEIGHT
        assert agent.groundedness_weight == GROUNDEDNESS_WEIGHT
        assert agent.confidence_weight == CONFIDENCE_WEIGHT

    def test_custom_weights_stored(self):
        from agents.evaluator_agent import EvaluatorAgent
        agent = EvaluatorAgent(style_weight=0.6, groundedness_weight=0.3, confidence_weight=0.1)
        assert agent.style_weight == 0.6
        assert agent.groundedness_weight == 0.3
        assert agent.confidence_weight == 0.1

    def test_weights_not_summing_to_one_raises(self):
        from agents.evaluator_agent import EvaluatorAgent
        with pytest.raises(ValueError, match="sum to 1.0"):
            EvaluatorAgent(style_weight=0.5, groundedness_weight=0.4, confidence_weight=0.2)

    def test_floating_point_weights_accepted(self):
        """0.1 + 0.2 + 0.7 = 1.0000000000000002 in float — must not raise."""
        from agents.evaluator_agent import EvaluatorAgent
        agent = EvaluatorAgent(style_weight=0.1, groundedness_weight=0.2, confidence_weight=0.7)
        assert agent.style_weight == 0.1

    def test_custom_weights_affect_final_score(self):
        """Groundedness-heavy weights produce higher final score when groundedness is high."""
        from agents.evaluator_agent import EvaluatorAgent
        from unittest.mock import patch

        profile = __import__("tests.conftest", fromlist=["build_valid_style_profile"]).build_valid_style_profile()

        balanced = EvaluatorAgent(style_weight=0.4, groundedness_weight=0.4, confidence_weight=0.2)
        grnd_heavy = EvaluatorAgent(style_weight=0.1, groundedness_weight=0.8, confidence_weight=0.1)

        chunks = [(__import__("tests.conftest", fromlist=["build_valid_knowledge_chunk"]).build_valid_knowledge_chunk(i), 0.8) for i in range(3)]

        with patch("agents.evaluator_agent.score_groundedness", return_value=0.95):
            r_balanced = balanced.evaluate("Some answer.", profile, chunks)
            r_grnd_heavy = grnd_heavy.evaluate("Some answer.", profile, chunks)

        assert r_grnd_heavy.final_score > r_balanced.final_score
