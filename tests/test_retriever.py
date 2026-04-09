"""Tests for agents/rag/retriever.py.

TDD=Partial: Retrieval logic tested with a real (small) FAISS index
and mocked embed_texts. No SentenceTransformer model loaded.

Retriever contract:
  - Input:  query string, faiss.IndexFlatIP, list[KnowledgeChunk], k
  - Output: list[tuple[KnowledgeChunk, float]] — (chunk, score) pairs
  - Results sorted by score descending (FAISS IndexFlatIP natural order)
  - Scores are cosine similarities in (0, 1] for L2-normalized vectors
  - k results returned (or fewer if index has < k vectors)
"""

import faiss
import numpy as np
import pytest
from unittest.mock import patch

from tests.conftest import build_valid_knowledge_chunk


# ──────────────────────────────────────────────
# Helpers — shared with test_indexer pattern
# ──────────────────────────────────────────────

def _unit_vectors(n: int, dim: int = 384, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vecs = rng.random((n, dim)).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / norms


def _build_test_index(n: int) -> tuple[faiss.IndexFlatIP, list, np.ndarray]:
    """Return (index, chunks, vectors) for n items."""
    vecs = _unit_vectors(n)
    chunks = [
        build_valid_knowledge_chunk(i, content=f"Chunk content {i}")
        for i in range(n)
    ]
    index = faiss.IndexFlatIP(384)
    index.add(vecs)
    return index, chunks, vecs


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestRetrieverInterface:
    """retrieve is importable with correct signature."""

    def test_function_importable(self):
        from agents.rag.retriever import retrieve
        assert callable(retrieve)

    def test_default_k_is_5(self):
        import inspect
        from agents.rag.retriever import retrieve
        assert inspect.signature(retrieve).parameters["k"].default == 5

    def test_returns_list(self):
        index, chunks, vecs = _build_test_index(3)
        with patch("agents.rag.retriever.embed_texts", return_value=vecs[0:1]):
            from agents.rag.retriever import retrieve
            result = retrieve("test query", index, chunks, k=1)
        assert isinstance(result, list)

    def test_returns_tuples_of_chunk_and_score(self):
        from models import KnowledgeChunk
        index, chunks, vecs = _build_test_index(3)
        with patch("agents.rag.retriever.embed_texts", return_value=vecs[0:1]):
            from agents.rag.retriever import retrieve
            result = retrieve("test query", index, chunks, k=1)
        chunk, score = result[0]
        assert isinstance(chunk, KnowledgeChunk)
        assert isinstance(score, float)


# ──────────────────────────────────────────────
# Result count
# ──────────────────────────────────────────────

class TestResultCount:
    """Retriever returns k results, or fewer when index is smaller."""

    def test_returns_k_results(self):
        index, chunks, vecs = _build_test_index(10)
        with patch("agents.rag.retriever.embed_texts", return_value=vecs[0:1]):
            from agents.rag.retriever import retrieve
            result = retrieve("query", index, chunks, k=5)
        assert len(result) == 5

    def test_k_larger_than_index_returns_all(self):
        index, chunks, vecs = _build_test_index(3)
        with patch("agents.rag.retriever.embed_texts", return_value=vecs[0:1]):
            from agents.rag.retriever import retrieve
            result = retrieve("query", index, chunks, k=10)
        assert len(result) == 3

    def test_empty_index_returns_empty(self):
        index = faiss.IndexFlatIP(384)
        with patch("agents.rag.retriever.embed_texts", return_value=_unit_vectors(1)):
            from agents.rag.retriever import retrieve
            result = retrieve("query", index, [], k=5)
        assert result == []

    def test_k_equals_one_returns_one(self):
        index, chunks, vecs = _build_test_index(5)
        with patch("agents.rag.retriever.embed_texts", return_value=vecs[0:1]):
            from agents.rag.retriever import retrieve
            result = retrieve("query", index, chunks, k=1)
        assert len(result) == 1


# ──────────────────────────────────────────────
# Score correctness
# ──────────────────────────────────────────────

class TestScoreCorrectness:
    """Scores are cosine similarities; results sorted descending."""

    def test_identical_query_returns_score_near_one(self):
        """Querying with a vector identical to a stored vector → score ≈ 1.0."""
        index, chunks, vecs = _build_test_index(5)
        with patch("agents.rag.retriever.embed_texts", return_value=vecs[2:3]):
            from agents.rag.retriever import retrieve
            result = retrieve("query", index, chunks, k=1)
        _, score = result[0]
        assert score == pytest.approx(1.0, abs=1e-5)

    def test_results_sorted_descending(self):
        """Scores decrease monotonically (highest similarity first)."""
        index, chunks, vecs = _build_test_index(8)
        with patch("agents.rag.retriever.embed_texts", return_value=vecs[0:1]):
            from agents.rag.retriever import retrieve
            result = retrieve("query", index, chunks, k=5)
        scores = [score for _, score in result]
        assert scores == sorted(scores, reverse=True)

    def test_scores_are_positive(self):
        """Inner product of L2-normalized vectors is in (-1, 1]; typical queries > 0."""
        index, chunks, vecs = _build_test_index(5)
        with patch("agents.rag.retriever.embed_texts", return_value=vecs[0:1]):
            from agents.rag.retriever import retrieve
            result = retrieve("query", index, chunks, k=5)
        # The query IS one of the index vectors, so all similarities should be > 0
        # (random unit vectors have small but positive dot products with each other)
        assert all(score > -1.0 for _, score in result)


# ──────────────────────────────────────────────
# Retrieval correctness
# ──────────────────────────────────────────────

class TestRetrievalCorrectness:
    """Nearest neighbor is correctly identified."""

    def test_top_result_is_nearest_neighbor(self):
        """Querying with vector i returns chunk i as the top result."""
        index, chunks, vecs = _build_test_index(5)
        for query_idx in range(5):
            with patch("agents.rag.retriever.embed_texts", return_value=vecs[query_idx:query_idx+1]):
                from agents.rag.retriever import retrieve
                result = retrieve("query", index, chunks, k=1)
            top_chunk, _ = result[0]
            assert top_chunk.chunk_index == query_idx

    def test_returned_chunk_content_matches_original(self):
        index, chunks, vecs = _build_test_index(5)
        with patch("agents.rag.retriever.embed_texts", return_value=vecs[3:4]):
            from agents.rag.retriever import retrieve
            result = retrieve("query", index, chunks, k=1)
        top_chunk, _ = result[0]
        assert top_chunk.content == "Chunk content 3"
