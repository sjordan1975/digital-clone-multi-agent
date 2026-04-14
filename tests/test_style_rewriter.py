"""Tests for agents/rag/style_rewriter.py.

TDD: tests cover prompt construction, LLM call scaffolding, and return
type — all without requiring a live API call.

Components under test:
  - StyledResponse: Pydantic output model
  - _build_style_prompt: extracts style features into constraint text
  - rewrite_response: assembles messages and calls the LLM
"""

import pytest
from unittest.mock import patch, MagicMock
from datetime import datetime, timezone

from agents.rag.style_rewriter import StyledResponse, _build_style_prompt, rewrite_response
from models import StyleProfile


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _make_profile(**overrides) -> StyleProfile:
    """Build a valid StyleProfile with sensible defaults, optionally overriding features."""
    features = {
        "avg_sentence_length": 10.5,
        "vocabulary_richness": 0.13,
        "formality_score": 0.86,
        "punctuation_density": 0.81,
        "capitalization_rate": 0.13,
        "response_length_mean": 69.8,
        "question_frequency": 0.71,
        "exclamation_frequency": 0.14,
        "greeting_frequency": 0.0,
        "closing_frequency": 0.10,
        "technical_term_density": 0.017,
        **overrides,
    }
    return StyleProfile(
        employee_name="allen-p",
        style_features=features,
        style_embedding=[0.1] * 11,
        last_updated=datetime.now(timezone.utc),
    )


# ──────────────────────────────────────────────
# StyledResponse model
# ──────────────────────────────────────────────

class TestStyledResponseModel:
    """StyledResponse is a valid Pydantic model with the required field."""

    def test_importable(self):
        assert StyledResponse is not None

    def test_accepts_valid_response(self):
        r = StyledResponse(response="Machine learning uses data to learn patterns.")
        assert r.response == "Machine learning uses data to learn patterns."

    def test_rejects_missing_response(self):
        with pytest.raises(Exception):
            StyledResponse()


# ──────────────────────────────────────────────
# _build_style_prompt
# ──────────────────────────────────────────────

class TestBuildStylePrompt:
    """_build_style_prompt injects concrete numeric constraints into the prompt."""

    def test_includes_sentence_length(self):
        profile = _make_profile(avg_sentence_length=12.0)
        prompt = _build_style_prompt(profile)
        assert "12" in prompt

    def test_forbids_hedging_language(self):
        prompt = _build_style_prompt(_make_profile())
        assert "hedging" in prompt.lower()

    def test_forbids_academic_signposting(self):
        prompt = _build_style_prompt(_make_profile())
        assert "firstly" in prompt or "in conclusion" in prompt

    def test_instructs_fact_preservation(self):
        prompt = _build_style_prompt(_make_profile())
        assert "factual content" in prompt.lower() or "facts" in prompt.lower()

    def test_professional_tone_when_high_formality(self):
        profile = _make_profile(formality_score=0.9)
        prompt = _build_style_prompt(profile)
        assert "professional" in prompt.lower()

    def test_casual_tone_when_low_formality(self):
        profile = _make_profile(formality_score=0.4)
        prompt = _build_style_prompt(profile)
        assert "casual" in prompt.lower() or "direct" in prompt.lower()

    def test_question_note_when_high_frequency(self):
        profile = _make_profile(question_frequency=0.8)
        prompt = _build_style_prompt(profile)
        assert "question" in prompt.lower()

    def test_no_question_note_when_low_frequency(self):
        profile = _make_profile(question_frequency=0.1)
        prompt = _build_style_prompt(profile)
        # No follow-up question instruction for non-question-heavy writers
        assert "follow-up question" not in prompt.lower()


# ──────────────────────────────────────────────
# rewrite_response
# ──────────────────────────────────────────────

class TestRewriteResponse:
    """rewrite_response calls the LLM with the raw response and returns a string."""

    def test_returns_string(self):
        profile = _make_profile()
        mock_result = StyledResponse(response="Short styled answer.")
        with patch("agents.rag.style_rewriter.call_llm", return_value=mock_result):
            result = rewrite_response("Long raw answer about ML.", profile)
        assert isinstance(result, str)

    def test_returns_llm_response_text(self):
        profile = _make_profile()
        mock_result = StyledResponse(response="Styled: gradient descent minimizes loss.")
        with patch("agents.rag.style_rewriter.call_llm", return_value=mock_result) as mock_llm:
            result = rewrite_response("Raw answer.", profile)
        assert result == "Styled: gradient descent minimizes loss."

    def test_raw_response_included_in_messages(self):
        profile = _make_profile()
        mock_result = StyledResponse(response="Styled.")
        with patch("agents.rag.style_rewriter.call_llm", return_value=mock_result) as mock_llm:
            rewrite_response("The original raw response text.", profile)
        messages = mock_llm.call_args.kwargs["messages"]
        user_content = next(m["content"] for m in messages if m["role"] == "user")
        assert "The original raw response text." in user_content

    def test_system_prompt_included_in_messages(self):
        profile = _make_profile()
        mock_result = StyledResponse(response="Styled.")
        with patch("agents.rag.style_rewriter.call_llm", return_value=mock_result) as mock_llm:
            rewrite_response("Raw.", profile)
        messages = mock_llm.call_args.kwargs["messages"]
        system_content = next(m["content"] for m in messages if m["role"] == "system")
        assert len(system_content) > 50  # non-trivial system prompt was sent

    def test_calls_llm_with_styled_response_model(self):
        profile = _make_profile()
        mock_result = StyledResponse(response="Styled.")
        with patch("agents.rag.style_rewriter.call_llm", return_value=mock_result) as mock_llm:
            rewrite_response("Raw.", profile)
        assert mock_llm.call_args.kwargs["response_model"] is StyledResponse
