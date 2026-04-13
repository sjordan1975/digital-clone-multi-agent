"""Tests for agents/fallback/summarizer.py.

TDD=Partial: LLM call is mocked; tests verify prompt construction
and output handling without live API calls.

Contract:
  - Input:  query string + optional attempted response string
  - Output: non-empty summary string
  - Prompt contains the query
  - Prompt contains the response if provided
  - Returns the LLM's summary text directly
"""

import pytest
from unittest.mock import patch, MagicMock


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestSummarizerInterface:
    """summarize_context is importable with correct signature."""

    def test_function_importable(self):
        from agents.fallback.summarizer import summarize_context
        assert callable(summarize_context)

    def test_accepts_query_only(self):
        from agents.fallback.summarizer import summarize_context
        import inspect
        sig = inspect.signature(summarize_context)
        params = list(sig.parameters)
        assert "query" in params

    def test_response_is_optional(self):
        from agents.fallback.summarizer import summarize_context
        import inspect
        sig = inspect.signature(summarize_context)
        assert sig.parameters["response"].default is None


# ──────────────────────────────────────────────
# Return type
# ──────────────────────────────────────────────

class TestReturnType:
    """summarize_context returns a non-empty string."""

    def _mock_summary(self, text: str = "The user asked about machine learning."):
        mock = MagicMock()
        mock.summary = text
        return mock

    def test_returns_string(self):
        from agents.fallback.summarizer import summarize_context
        with patch("agents.fallback.summarizer.call_llm", return_value=self._mock_summary()):
            result = summarize_context("What is gradient descent?")
        assert isinstance(result, str)

    def test_returns_non_empty_string(self):
        from agents.fallback.summarizer import summarize_context
        with patch("agents.fallback.summarizer.call_llm", return_value=self._mock_summary("Summary.")):
            result = summarize_context("What is gradient descent?")
        assert len(result) > 0

    def test_returns_llm_summary_text(self):
        from agents.fallback.summarizer import summarize_context
        with patch("agents.fallback.summarizer.call_llm", return_value=self._mock_summary("Specific summary text.")):
            result = summarize_context("query")
        assert result == "Specific summary text."


# ──────────────────────────────────────────────
# Prompt construction
# ──────────────────────────────────────────────

class TestPromptConstruction:
    """Prompt contains query and optional response."""

    def _capture_messages(self, query: str, response: str | None = None) -> list[dict]:
        from agents.fallback.summarizer import summarize_context
        captured = {}
        def fake_llm(response_model, messages, **kwargs):
            captured["messages"] = messages
            mock = MagicMock()
            mock.summary = "Summary."
            return mock
        with patch("agents.fallback.summarizer.call_llm", side_effect=fake_llm):
            summarize_context(query, response)
        return captured["messages"]

    def test_query_appears_in_prompt(self):
        messages = self._capture_messages("What is backpropagation?")
        full_text = " ".join(m["content"] for m in messages)
        assert "backpropagation" in full_text.lower()

    def test_response_appears_in_prompt_when_provided(self):
        messages = self._capture_messages(
            "What is backpropagation?",
            response="Backpropagation computes gradients via the chain rule.",
        )
        full_text = " ".join(m["content"] for m in messages)
        assert "chain rule" in full_text.lower()

    def test_prompt_has_system_message(self):
        messages = self._capture_messages("Some query.")
        roles = [m["role"] for m in messages]
        assert "system" in roles

    def test_calls_llm_once(self):
        from agents.fallback.summarizer import summarize_context
        with patch("agents.fallback.summarizer.call_llm", return_value=MagicMock(summary="S.")) as mock_llm:
            summarize_context("query")
        assert mock_llm.call_count == 1
