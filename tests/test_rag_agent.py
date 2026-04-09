"""Tests for agents/rag_agent.py — RAGAgent.

TDD=Partial: Component calls are mocked; tests verify orchestration
logic without loading real data or hitting the LLM.

RAGAgent orchestrates:
  T2.1 (textbook_loader) + T2.2 (chunker) + T2.3 (indexer) +
  T2.4 (retriever) + T2.5 (generator)

Providing a single interface to build an index and query it.
"""

import faiss
import numpy as np
import pytest
from unittest.mock import patch, MagicMock

from tests.conftest import build_valid_knowledge_chunk
from agents.rag.generator import RAGResponse


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _mock_entries(n: int = 3) -> list[dict]:
    return [
        {"text": f"Content {i}", "topic": "algorithms", "field": "computer science", "subfield": "applied"}
        for i in range(n)
    ]


def _mock_chunks(n: int = 5) -> list:
    return [build_valid_knowledge_chunk(i) for i in range(n)]


def _mock_index_and_chunks(n: int = 5):
    """Return (faiss.IndexFlatIP, list[KnowledgeChunk])."""
    index = faiss.IndexFlatIP(384)
    vecs = np.random.default_rng(42).random((n, 384)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    index.add(vecs)
    chunks = _mock_chunks(n)
    return index, chunks


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestRAGAgentInterface:
    """RAGAgent is importable with correct methods."""

    def test_class_importable(self):
        from agents.rag_agent import RAGAgent
        assert callable(RAGAgent)

    def test_has_build_index_method(self):
        from agents.rag_agent import RAGAgent
        assert callable(getattr(RAGAgent, "build_index", None))

    def test_has_query_method(self):
        from agents.rag_agent import RAGAgent
        assert callable(getattr(RAGAgent, "query", None))

    def test_rag_query_result_importable(self):
        from agents.rag_agent import RAGQueryResult
        assert RAGQueryResult is not None

    def test_default_field_is_computer_science(self):
        import inspect
        from agents.rag_agent import RAGAgent
        params = inspect.signature(RAGAgent.__init__).parameters
        assert params["field"].default == "computer science"

    def test_default_k_is_5(self):
        import inspect
        from agents.rag_agent import RAGAgent
        params = inspect.signature(RAGAgent.__init__).parameters
        assert params["k"].default == 5


# ──────────────────────────────────────────────
# build_index
# ──────────────────────────────────────────────

class TestBuildIndex:
    """build_index loads, chunks, and indexes textbook entries."""

    def test_returns_chunk_count(self):
        from agents.rag_agent import RAGAgent
        index, chunks = _mock_index_and_chunks(10)
        with patch("agents.rag_agent.load_textbook_entries", return_value=_mock_entries()):
            with patch("agents.rag_agent.chunk_entries", return_value=_mock_chunks(10)):
                with patch("agents.rag_agent.build_index", return_value=(index, chunks)):
                    agent = RAGAgent()
                    count = agent.build_index()
        assert count == 10

    def test_stores_index_internally(self):
        from agents.rag_agent import RAGAgent
        index, chunks = _mock_index_and_chunks(5)
        with patch("agents.rag_agent.load_textbook_entries", return_value=_mock_entries()):
            with patch("agents.rag_agent.chunk_entries", return_value=_mock_chunks(5)):
                with patch("agents.rag_agent.build_index", return_value=(index, chunks)):
                    agent = RAGAgent()
                    agent.build_index()
        assert agent._index is not None
        assert agent._index.ntotal == 5

    def test_stores_chunks_internally(self):
        from agents.rag_agent import RAGAgent
        index, chunks = _mock_index_and_chunks(5)
        with patch("agents.rag_agent.load_textbook_entries", return_value=_mock_entries()):
            with patch("agents.rag_agent.chunk_entries", return_value=_mock_chunks(5)):
                with patch("agents.rag_agent.build_index", return_value=(index, chunks)):
                    agent = RAGAgent()
                    agent.build_index()
        assert len(agent._chunks) == 5

    def test_passes_field_to_loader(self):
        from agents.rag_agent import RAGAgent
        index, chunks = _mock_index_and_chunks(3)
        with patch("agents.rag_agent.load_textbook_entries", return_value=_mock_entries()) as mock_loader:
            with patch("agents.rag_agent.chunk_entries", return_value=_mock_chunks(3)):
                with patch("agents.rag_agent.build_index", return_value=(index, chunks)):
                    agent = RAGAgent(field="physics")
                    agent.build_index()
        mock_loader.assert_called_once()
        assert mock_loader.call_args.kwargs.get("field") == "physics" or mock_loader.call_args[0][0] == "physics"


# ──────────────────────────────────────────────
# query
# ──────────────────────────────────────────────

class TestQuery:
    """query retrieves chunks and generates a response."""

    def test_query_without_build_raises(self):
        from agents.rag_agent import RAGAgent
        agent = RAGAgent()
        with pytest.raises(RuntimeError):
            agent.query("What is gradient descent?")

    def test_returns_rag_query_result(self):
        from agents.rag_agent import RAGAgent, RAGQueryResult
        index, chunks = _mock_index_and_chunks(5)
        mock_response = RAGResponse(response="Answer", citations=["cs: algorithms"])

        with patch("agents.rag_agent.load_textbook_entries", return_value=_mock_entries()):
            with patch("agents.rag_agent.chunk_entries", return_value=_mock_chunks(5)):
                with patch("agents.rag_agent.build_index", return_value=(index, chunks)):
                    agent = RAGAgent()
                    agent.build_index()

        with patch("agents.rag_agent.retrieve", return_value=[(chunks[0], 0.9)]):
            with patch("agents.rag_agent.generate_response", return_value=mock_response):
                result = agent.query("What is ML?")

        assert isinstance(result, RAGQueryResult)

    def test_result_has_response_text(self):
        from agents.rag_agent import RAGAgent
        index, chunks = _mock_index_and_chunks(5)
        mock_response = RAGResponse(response="Gradient descent is...", citations=[])

        with patch("agents.rag_agent.load_textbook_entries", return_value=_mock_entries()):
            with patch("agents.rag_agent.chunk_entries", return_value=_mock_chunks(5)):
                with patch("agents.rag_agent.build_index", return_value=(index, chunks)):
                    agent = RAGAgent()
                    agent.build_index()

        with patch("agents.rag_agent.retrieve", return_value=[(chunks[0], 0.9)]):
            with patch("agents.rag_agent.generate_response", return_value=mock_response):
                result = agent.query("What is gradient descent?")

        assert result.response == "Gradient descent is..."

    def test_result_has_citations(self):
        from agents.rag_agent import RAGAgent
        index, chunks = _mock_index_and_chunks(5)
        mock_response = RAGResponse(response="Answer", citations=["cs: algorithms", "cs: ml"])

        with patch("agents.rag_agent.load_textbook_entries", return_value=_mock_entries()):
            with patch("agents.rag_agent.chunk_entries", return_value=_mock_chunks(5)):
                with patch("agents.rag_agent.build_index", return_value=(index, chunks)):
                    agent = RAGAgent()
                    agent.build_index()

        with patch("agents.rag_agent.retrieve", return_value=[(chunks[0], 0.9)]):
            with patch("agents.rag_agent.generate_response", return_value=mock_response):
                result = agent.query("query")

        assert result.citations == ["cs: algorithms", "cs: ml"]

    def test_result_has_retrieved_chunks(self):
        from agents.rag_agent import RAGAgent
        index, chunks = _mock_index_and_chunks(5)
        mock_response = RAGResponse(response="Answer", citations=[])
        retrieved = [(chunks[0], 0.95), (chunks[1], 0.85)]

        with patch("agents.rag_agent.load_textbook_entries", return_value=_mock_entries()):
            with patch("agents.rag_agent.chunk_entries", return_value=_mock_chunks(5)):
                with patch("agents.rag_agent.build_index", return_value=(index, chunks)):
                    agent = RAGAgent()
                    agent.build_index()

        with patch("agents.rag_agent.retrieve", return_value=retrieved):
            with patch("agents.rag_agent.generate_response", return_value=mock_response):
                result = agent.query("query")

        assert len(result.retrieved_chunks) == 2
        assert result.retrieved_chunks[0][1] == 0.95

    def test_uses_configured_k(self):
        from agents.rag_agent import RAGAgent
        index, chunks = _mock_index_and_chunks(10)
        mock_response = RAGResponse(response="Answer", citations=[])

        with patch("agents.rag_agent.load_textbook_entries", return_value=_mock_entries()):
            with patch("agents.rag_agent.chunk_entries", return_value=_mock_chunks(10)):
                with patch("agents.rag_agent.build_index", return_value=(index, chunks)):
                    agent = RAGAgent(k=3)
                    agent.build_index()

        with patch("agents.rag_agent.retrieve", return_value=[]) as mock_retrieve:
            with patch("agents.rag_agent.generate_response", return_value=mock_response):
                agent.query("query")

        # Check k was passed to retrieve
        assert mock_retrieve.call_args.kwargs.get("k") == 3 or mock_retrieve.call_args[0][3] == 3
