"""Tests for agents/rag/generator.py.

TDD=Partial: LLM call is mocked; tests verify prompt construction,
output structure, and edge cases without live API calls.

Generator contract:
  - Input:  query string + list[(KnowledgeChunk, float)] from retriever
  - Output: RAGResponse with response (str) and citations (list[str])
  - Prompt includes the query and chunk content as context
  - Citations reference source_topic and source_field of chunks used
  - With no chunks, still calls LLM (empty context, low-confidence response)
"""

import pytest
from unittest.mock import patch, MagicMock

from tests.conftest import build_valid_knowledge_chunk


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _chunk_with_score(i: int, topic: str = "algorithms", field: str = "computer science", score: float = 0.85) -> tuple:
    chunk = build_valid_knowledge_chunk(
        i,
        source_topic=topic,
        source_field=field,
        content=f"This passage covers {topic} fundamentals including key definitions.",
    )
    return (chunk, score)


def _mock_rag_response(response: str = "Gradient descent is an optimization algorithm.", citations: list[str] | None = None):
    """Return a mock RAGResponse-like object."""
    mock = MagicMock()
    mock.response = response
    mock.citations = citations or ["computer science: algorithms"]
    return mock


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestGeneratorInterface:
    """generate_response is importable with correct signature."""

    def test_function_importable(self):
        from agents.rag.generator import generate_response
        assert callable(generate_response)

    def test_rag_response_importable(self):
        from agents.rag.generator import RAGResponse
        assert RAGResponse is not None

    def test_rag_response_has_response_field(self):
        from agents.rag.generator import RAGResponse
        import inspect
        fields = RAGResponse.model_fields
        assert "response" in fields

    def test_rag_response_has_citations_field(self):
        from agents.rag.generator import RAGResponse
        fields = RAGResponse.model_fields
        assert "citations" in fields

    def test_accepts_query_and_chunk_score_pairs(self):
        from agents.rag.generator import generate_response, RAGResponse
        chunks_and_scores = [_chunk_with_score(0)]
        mock_resp = _mock_rag_response()
        with patch("agents.rag.generator.call_llm", return_value=mock_resp):
            result = generate_response("What is gradient descent?", chunks_and_scores)
        assert result is not None


# ──────────────────────────────────────────────
# Return type
# ──────────────────────────────────────────────

class TestReturnType:
    """generate_response returns a RAGResponse."""

    def test_returns_rag_response(self):
        from agents.rag.generator import generate_response, RAGResponse
        mock_resp = RAGResponse(
            response="This is the answer.",
            citations=["computer science: algorithms"],
        )
        with patch("agents.rag.generator.call_llm", return_value=mock_resp):
            result = generate_response("query", [_chunk_with_score(0)])
        assert isinstance(result, RAGResponse)

    def test_response_is_string(self):
        from agents.rag.generator import generate_response, RAGResponse
        mock_resp = RAGResponse(
            response="This is the answer.",
            citations=["computer science: algorithms"],
        )
        with patch("agents.rag.generator.call_llm", return_value=mock_resp):
            result = generate_response("query", [_chunk_with_score(0)])
        assert isinstance(result.response, str)

    def test_citations_is_list(self):
        from agents.rag.generator import generate_response, RAGResponse
        mock_resp = RAGResponse(
            response="Answer.",
            citations=["computer science: algorithms"],
        )
        with patch("agents.rag.generator.call_llm", return_value=mock_resp):
            result = generate_response("query", [_chunk_with_score(0)])
        assert isinstance(result.citations, list)


# ──────────────────────────────────────────────
# Prompt construction
# ──────────────────────────────────────────────

class TestPromptConstruction:
    """LLM is called with a prompt containing the query and chunk content."""

    def _capture_messages(self, query, chunks_and_scores):
        """Call generate_response and capture the messages sent to call_llm."""
        from agents.rag.generator import generate_response, RAGResponse
        captured = {}
        def fake_call_llm(response_model, messages, **kwargs):
            captured["messages"] = messages
            return RAGResponse(response="Answer.", citations=[])
        with patch("agents.rag.generator.call_llm", side_effect=fake_call_llm):
            generate_response(query, chunks_and_scores)
        return captured["messages"]

    def test_query_appears_in_prompt(self):
        messages = self._capture_messages(
            "What is gradient descent?",
            [_chunk_with_score(0)],
        )
        full_text = " ".join(m["content"] for m in messages)
        assert "gradient descent" in full_text.lower()

    def test_chunk_content_appears_in_prompt(self):
        chunk = build_valid_knowledge_chunk(0, content="Sorting algorithms are fundamental.")
        messages = self._capture_messages("query", [(chunk, 0.9)])
        full_text = " ".join(m["content"] for m in messages)
        assert "Sorting algorithms are fundamental" in full_text

    def test_multiple_chunks_all_in_prompt(self):
        chunks_and_scores = [
            _chunk_with_score(0, topic="algorithms"),
            _chunk_with_score(1, topic="machine learning"),
        ]
        messages = self._capture_messages("query", chunks_and_scores)
        full_text = " ".join(m["content"] for m in messages)
        assert "algorithms" in full_text
        assert "machine learning" in full_text

    def test_prompt_has_system_message(self):
        messages = self._capture_messages("query", [_chunk_with_score(0)])
        roles = [m["role"] for m in messages]
        assert "system" in roles

    def test_empty_chunks_still_calls_llm(self):
        from agents.rag.generator import generate_response, RAGResponse
        called = {"count": 0}
        def fake_call_llm(response_model, messages, **kwargs):
            called["count"] += 1
            return RAGResponse(response="I don't have enough context.", citations=[])
        with patch("agents.rag.generator.call_llm", side_effect=fake_call_llm):
            result = generate_response("What is quantum computing?", [])
        assert called["count"] == 1
        assert isinstance(result.response, str)
