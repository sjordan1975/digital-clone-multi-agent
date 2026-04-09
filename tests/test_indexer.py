"""Tests for agents/rag/indexer.py.

TDD=Partial: FAISS indexing logic is tested with mocked embed_texts.
No SentenceTransformer model is loaded — tests are fast and deterministic.

Indexer contract:
  - Input:  list[KnowledgeChunk] with placeholder zero embeddings
  - Output: (faiss.IndexFlatIP, list[KnowledgeChunk]) with real embeddings filled in
  - FAISS index uses inner product (= cosine similarity on L2-normalized vectors)
  - index.ntotal == len(chunks)
  - Returned chunks have embeddings matching what embed_texts produced
  - Chunk metadata (content, source_topic, source_field, chunk_index) is preserved
"""

import numpy as np
import pytest
from unittest.mock import patch

from tests.conftest import build_valid_knowledge_chunk


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _make_unit_vectors(n: int, dim: int = 384, seed: int = 42) -> np.ndarray:
    """Generate n deterministic L2-normalized float32 vectors."""
    rng = np.random.default_rng(seed)
    vecs = rng.random((n, dim)).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / norms


def _mock_embed(n: int, seed: int = 42):
    """Return a mock for embed_texts that yields n unit vectors."""
    vecs = _make_unit_vectors(n, seed=seed)
    return patch("agents.rag.indexer.embed_texts", return_value=vecs)


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestIndexerInterface:
    """build_index is importable with correct signature."""

    def test_function_importable(self):
        from agents.rag.indexer import build_index
        assert callable(build_index)

    def test_accepts_list_of_knowledge_chunks(self):
        chunks = [build_valid_knowledge_chunk(i) for i in range(3)]
        with _mock_embed(3):
            from agents.rag.indexer import build_index
            index, result = build_index(chunks)
        assert index is not None
        assert isinstance(result, list)

    def test_returns_tuple(self):
        chunks = [build_valid_knowledge_chunk(0)]
        with _mock_embed(1):
            from agents.rag.indexer import build_index
            result = build_index(chunks)
        assert isinstance(result, tuple)
        assert len(result) == 2


# ──────────────────────────────────────────────
# FAISS index structure
# ──────────────────────────────────────────────

class TestFAISSIndex:
    """Index is IndexFlatIP with the correct number of vectors."""

    def test_index_vector_count_matches_chunks(self):
        import faiss
        chunks = [build_valid_knowledge_chunk(i) for i in range(5)]
        with _mock_embed(5):
            from agents.rag.indexer import build_index
            index, _ = build_index(chunks)
        assert index.ntotal == 5

    def test_index_is_flat_ip(self):
        import faiss
        chunks = [build_valid_knowledge_chunk(i) for i in range(3)]
        with _mock_embed(3):
            from agents.rag.indexer import build_index
            index, _ = build_index(chunks)
        assert isinstance(index, faiss.IndexFlatIP)

    def test_index_dimension_is_384(self):
        chunks = [build_valid_knowledge_chunk(0)]
        with _mock_embed(1):
            from agents.rag.indexer import build_index
            index, _ = build_index(chunks)
        assert index.d == 384

    def test_empty_input_returns_empty_index(self):
        from agents.rag.indexer import build_index
        index, result = build_index([])
        assert index.ntotal == 0
        assert result == []


# ──────────────────────────────────────────────
# Returned chunks
# ──────────────────────────────────────────────

class TestReturnedChunks:
    """Returned chunks have real embeddings and preserved metadata."""

    def test_returned_chunk_count_matches_input(self):
        chunks = [build_valid_knowledge_chunk(i) for i in range(4)]
        with _mock_embed(4):
            from agents.rag.indexer import build_index
            _, result = build_index(chunks)
        assert len(result) == 4

    def test_embeddings_are_non_zero(self):
        chunks = [build_valid_knowledge_chunk(0)]
        with _mock_embed(1):
            from agents.rag.indexer import build_index
            _, result = build_index(chunks)
        assert any(v != 0.0 for v in result[0].embedding)

    def test_embedding_length_is_384(self):
        chunks = [build_valid_knowledge_chunk(0)]
        with _mock_embed(1):
            from agents.rag.indexer import build_index
            _, result = build_index(chunks)
        assert len(result[0].embedding) == 384

    def test_embeddings_match_embed_texts_output(self):
        """Chunk embeddings match what embed_texts returned."""
        chunks = [build_valid_knowledge_chunk(i) for i in range(3)]
        vecs = _make_unit_vectors(3)
        with patch("agents.rag.indexer.embed_texts", return_value=vecs):
            from agents.rag.indexer import build_index
            _, result = build_index(chunks)
        for i, chunk in enumerate(result):
            np.testing.assert_allclose(chunk.embedding, vecs[i].tolist(), rtol=1e-5)

    def test_metadata_preserved(self):
        """content, source_topic, source_field, chunk_index are unchanged."""
        original = [
            build_valid_knowledge_chunk(
                i,
                source_topic="algorithms",
                source_field="computer science",
                content=f"Content chunk {i}",
            )
            for i in range(3)
        ]
        with _mock_embed(3):
            from agents.rag.indexer import build_index
            _, result = build_index(original)
        for orig, updated in zip(original, result):
            assert updated.content == orig.content
            assert updated.source_topic == orig.source_topic
            assert updated.source_field == orig.source_field
            assert updated.chunk_index == orig.chunk_index


# ──────────────────────────────────────────────
# Search correctness
# ──────────────────────────────────────────────

class TestSearchCorrectness:
    """FAISS search returns the expected nearest neighbor."""

    def test_query_finds_identical_vector(self):
        """Searching with a vector identical to chunk i returns chunk i as top result."""
        import faiss
        n = 5
        vecs = _make_unit_vectors(n)
        chunks = [build_valid_knowledge_chunk(i) for i in range(n)]
        with patch("agents.rag.indexer.embed_texts", return_value=vecs):
            from agents.rag.indexer import build_index
            index, _ = build_index(chunks)

        # Query with the exact vector of chunk 2
        query = vecs[2:3]  # shape (1, 384)
        scores, ids = index.search(query, k=1)
        assert ids[0][0] == 2

    def test_top_score_is_near_one_for_identical_query(self):
        """Cosine similarity of a vector with itself = 1.0."""
        import faiss
        vecs = _make_unit_vectors(3)
        chunks = [build_valid_knowledge_chunk(i) for i in range(3)]
        with patch("agents.rag.indexer.embed_texts", return_value=vecs):
            from agents.rag.indexer import build_index
            index, _ = build_index(chunks)

        query = vecs[0:1]
        scores, _ = index.search(query, k=1)
        assert scores[0][0] == pytest.approx(1.0, abs=1e-5)
