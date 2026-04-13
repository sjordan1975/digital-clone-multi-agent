"""Tests for agents/evaluator/groundedness_scorer.py.

TDD=Partial: LLM call is mocked; tests verify prompt construction,
output parsing, and edge-case behavior without live API calls.

Scorer contract:
  - Input:  response string + list[(KnowledgeChunk, float)]
  - Output: float groundedness score in [0.0, 1.0]
  - Empty chunks → 0.0 immediately (no LLM call)
  - With chunks → calls LLM exactly once, returns judgment.score
  - Prompt contains both response text and chunk content
"""

import pytest
from unittest.mock import patch, MagicMock

from tests.conftest import build_valid_knowledge_chunk


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _chunk_with_score(i: int = 0, score: float = 0.85) -> tuple:
    chunk = build_valid_knowledge_chunk(
        i,
        content=f"Gradient descent minimizes a function by iteratively moving in the direction of steepest descent.",
        source_topic="optimization",
        source_field="mathematics",
    )
    return (chunk, score)


def _mock_judgment(score: float = 0.85, reasoning: str = "Well grounded."):
    """Return a mock GroundednessJudgment-like object."""
    mock = MagicMock()
    mock.score = score
    mock.reasoning = reasoning
    return mock


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestGroundednessScorerInterface:
    """score_groundedness and GroundednessJudgment are importable."""

    def test_function_importable(self):
        from agents.evaluator.groundedness_scorer import score_groundedness
        assert callable(score_groundedness)

    def test_judgment_model_importable(self):
        from agents.evaluator.groundedness_scorer import GroundednessJudgment
        assert GroundednessJudgment is not None

    def test_judgment_has_score_field(self):
        from agents.evaluator.groundedness_scorer import GroundednessJudgment
        assert "score" in GroundednessJudgment.model_fields

    def test_judgment_has_reasoning_field(self):
        from agents.evaluator.groundedness_scorer import GroundednessJudgment
        assert "reasoning" in GroundednessJudgment.model_fields


# ──────────────────────────────────────────────
# Edge cases (no LLM)
# ──────────────────────────────────────────────

class TestEmptyChunks:
    """Empty chunk list returns 0.0 without calling the LLM."""

    def test_empty_chunks_returns_zero(self):
        from agents.evaluator.groundedness_scorer import score_groundedness
        result = score_groundedness("Some response.", [])
        assert result == 0.0

    def test_empty_chunks_no_llm_call(self):
        from agents.evaluator.groundedness_scorer import score_groundedness
        with patch("agents.evaluator.groundedness_scorer.call_llm") as mock_llm:
            score_groundedness("Some response.", [])
        mock_llm.assert_not_called()


# ──────────────────────────────────────────────
# Return type and range
# ──────────────────────────────────────────────

class TestReturnType:
    """score_groundedness returns a float equal to judgment.score."""

    def test_returns_float(self):
        from agents.evaluator.groundedness_scorer import score_groundedness
        with patch("agents.evaluator.groundedness_scorer.call_llm", return_value=_mock_judgment(0.8)):
            result = score_groundedness("Answer.", [_chunk_with_score()])
        assert isinstance(result, float)

    def test_returns_judgment_score(self):
        from agents.evaluator.groundedness_scorer import score_groundedness
        with patch("agents.evaluator.groundedness_scorer.call_llm", return_value=_mock_judgment(0.72)):
            result = score_groundedness("Answer.", [_chunk_with_score()])
        assert result == 0.72

    def test_high_score_passthrough(self):
        from agents.evaluator.groundedness_scorer import score_groundedness
        with patch("agents.evaluator.groundedness_scorer.call_llm", return_value=_mock_judgment(0.95)):
            result = score_groundedness("Answer.", [_chunk_with_score()])
        assert result == 0.95

    def test_zero_score_passthrough(self):
        from agents.evaluator.groundedness_scorer import score_groundedness
        with patch("agents.evaluator.groundedness_scorer.call_llm", return_value=_mock_judgment(0.0)):
            result = score_groundedness("Answer.", [_chunk_with_score()])
        assert result == 0.0


# ──────────────────────────────────────────────
# LLM call behavior
# ──────────────────────────────────────────────

class TestLLMCallBehavior:
    """LLM is called exactly once with the correct response model."""

    def test_calls_llm_once(self):
        from agents.evaluator.groundedness_scorer import score_groundedness, GroundednessJudgment
        with patch("agents.evaluator.groundedness_scorer.call_llm", return_value=_mock_judgment()) as mock_llm:
            score_groundedness("Answer.", [_chunk_with_score()])
        assert mock_llm.call_count == 1

    def test_llm_called_with_groundedness_judgment_model(self):
        from agents.evaluator.groundedness_scorer import score_groundedness, GroundednessJudgment
        with patch("agents.evaluator.groundedness_scorer.call_llm", return_value=_mock_judgment()) as mock_llm:
            score_groundedness("Answer.", [_chunk_with_score()])
        call_kwargs = mock_llm.call_args
        assert call_kwargs.kwargs["response_model"] is GroundednessJudgment


# ──────────────────────────────────────────────
# Prompt construction
# ──────────────────────────────────────────────

class TestPromptConstruction:
    """Prompt contains both chunk content and the response text."""

    def _capture_messages(self, response: str, chunks_and_scores: list) -> list[dict]:
        from agents.evaluator.groundedness_scorer import score_groundedness, GroundednessJudgment
        captured = {}
        def fake_llm(response_model, messages, **kwargs):
            captured["messages"] = messages
            return GroundednessJudgment(score=0.8, reasoning="OK")
        with patch("agents.evaluator.groundedness_scorer.call_llm", side_effect=fake_llm):
            score_groundedness(response, chunks_and_scores)
        return captured["messages"]

    def test_response_appears_in_prompt(self):
        messages = self._capture_messages(
            "Gradient descent updates weights iteratively.",
            [_chunk_with_score()],
        )
        full_text = " ".join(m["content"] for m in messages)
        assert "Gradient descent" in full_text

    def test_chunk_content_appears_in_prompt(self):
        chunk = build_valid_knowledge_chunk(0, content="Backpropagation computes gradients.")
        messages = self._capture_messages("Some answer.", [(chunk, 0.9)])
        full_text = " ".join(m["content"] for m in messages)
        assert "Backpropagation computes gradients" in full_text

    def test_prompt_has_system_message(self):
        messages = self._capture_messages("Answer.", [_chunk_with_score()])
        roles = [m["role"] for m in messages]
        assert "system" in roles

    def test_multiple_chunks_all_appear_in_prompt(self):
        c1 = build_valid_knowledge_chunk(0, content="Newton's method converges quadratically.")
        c2 = build_valid_knowledge_chunk(1, content="ADAM optimizer adapts learning rates.")
        messages = self._capture_messages("Answer.", [(c1, 0.9), (c2, 0.7)])
        full_text = " ".join(m["content"] for m in messages)
        assert "Newton's method" in full_text
        assert "ADAM optimizer" in full_text
