"""Tests for agents/evaluator/decision.py.

TDD=Full: pure conditional logic — fully testable without mocking.

Decision contract:
  - Input:  float final_score, optional float threshold (default 0.75)
  - Output: "deliver" if final_score >= threshold, else "fallback"
  - Boundary: exactly 0.75 (default) → "deliver"
  - Configurable threshold lets experiments tune fallback rate
"""

import pytest


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestDecisionInterface:
    """make_decision and DEFAULT_THRESHOLD are importable."""

    def test_function_importable(self):
        from agents.evaluator.decision import make_decision
        assert callable(make_decision)

    def test_default_threshold_exported(self):
        from agents.evaluator.decision import DEFAULT_THRESHOLD
        assert DEFAULT_THRESHOLD == 0.75


# ──────────────────────────────────────────────
# Default threshold (0.75)
# ──────────────────────────────────────────────

class TestDefaultThreshold:
    """Correct decisions at and around the default 0.75 threshold."""

    def test_above_threshold_delivers(self):
        from agents.evaluator.decision import make_decision
        assert make_decision(0.80) == "deliver"

    def test_at_threshold_delivers(self):
        """Boundary is inclusive: 0.75 → deliver."""
        from agents.evaluator.decision import make_decision
        assert make_decision(0.75) == "deliver"

    def test_just_below_threshold_falls_back(self):
        from agents.evaluator.decision import make_decision
        assert make_decision(0.74) == "fallback"

    def test_perfect_score_delivers(self):
        from agents.evaluator.decision import make_decision
        assert make_decision(1.0) == "deliver"

    def test_zero_score_falls_back(self):
        from agents.evaluator.decision import make_decision
        assert make_decision(0.0) == "fallback"

    def test_low_score_falls_back(self):
        from agents.evaluator.decision import make_decision
        assert make_decision(0.5) == "fallback"


# ──────────────────────────────────────────────
# Custom threshold
# ──────────────────────────────────────────────

class TestCustomThreshold:
    """Threshold parameter overrides the default."""

    def test_higher_threshold_causes_fallback(self):
        """Score 0.7 delivers at default (0.75? no — 0.7 < 0.75) but let's use 0.8."""
        from agents.evaluator.decision import make_decision
        assert make_decision(0.7, threshold=0.8) == "fallback"

    def test_lower_threshold_causes_deliver(self):
        from agents.evaluator.decision import make_decision
        assert make_decision(0.6, threshold=0.5) == "deliver"

    def test_custom_threshold_boundary_inclusive(self):
        from agents.evaluator.decision import make_decision
        assert make_decision(0.6, threshold=0.6) == "deliver"

    def test_custom_threshold_just_below(self):
        from agents.evaluator.decision import make_decision
        assert make_decision(0.59, threshold=0.6) == "fallback"

    @pytest.mark.parametrize("score,threshold,expected", [
        (0.9, 0.75, "deliver"),
        (0.74, 0.75, "fallback"),
        (0.5, 0.5, "deliver"),
        (0.49, 0.5, "fallback"),
        (1.0, 1.0, "deliver"),
        (0.99, 1.0, "fallback"),
    ])
    def test_parametrized_decisions(self, score, threshold, expected):
        from agents.evaluator.decision import make_decision
        assert make_decision(score, threshold=threshold) == expected
