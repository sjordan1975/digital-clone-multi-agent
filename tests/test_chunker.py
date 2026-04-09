"""Tests for agents/rag/chunker.py.

TDD=Yes: Chunking is fully deterministic — same input always produces same output.
All tests use synthetic in-memory entries; no HuggingFace calls.

Chunker contract:
  - Input: list[dict] with keys text, topic, field, subfield (from textbook_loader)
  - Output: list[KnowledgeChunk] with placeholder zero embeddings
  - Chunk size: ≤ CHUNK_SIZE chars (500)
  - Chunk overlap: CHUNK_OVERLAP chars (50) shared between consecutive chunks
  - chunk_index: globally sequential from 0 across all entries
  - source_topic, source_field preserved from each entry
"""

import pytest

from models import KnowledgeChunk


# ──────────────────────────────────────────────
# Test data
# ──────────────────────────────────────────────

# Short text: fits in a single chunk (< 500 chars)
SHORT_TEXT = "Gradient descent minimizes a loss function by iteratively stepping in the negative gradient direction."

# Long text: forces multiple chunks (> 500 chars with no natural separator)
LONG_TEXT_NO_SEP = "X" * 1100  # pure character string — predictable splitting

# Long text: realistic multi-paragraph content
LONG_TEXT_PARA = (
    "Machine learning is a branch of artificial intelligence that enables systems "
    "to learn and improve from experience without being explicitly programmed. "
    "Supervised learning uses labeled training data to map inputs to outputs. "
    "The model learns a function that minimizes prediction error on training examples. "
    "Common algorithms include linear regression, decision trees, and neural networks. " * 5
)

def _entry(text: str, topic: str = "ml", field: str = "computer science") -> dict:
    return {"text": text, "topic": topic, "field": field, "subfield": "applied"}


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestChunkerInterface:
    """chunk_entries is importable with correct signature."""

    def test_function_importable(self):
        from agents.rag.chunker import chunk_entries
        assert callable(chunk_entries)

    def test_constants_exported(self):
        from agents.rag.chunker import CHUNK_OVERLAP, CHUNK_SIZE
        assert CHUNK_SIZE == 500
        assert CHUNK_OVERLAP == 50

    def test_accepts_list_of_dicts(self):
        from agents.rag.chunker import chunk_entries
        result = chunk_entries([_entry(SHORT_TEXT)])
        assert isinstance(result, list)

    def test_returns_knowledge_chunks(self):
        from agents.rag.chunker import chunk_entries
        result = chunk_entries([_entry(SHORT_TEXT)])
        assert all(isinstance(c, KnowledgeChunk) for c in result)


# ──────────────────────────────────────────────
# Chunk size
# ──────────────────────────────────────────────

class TestChunkSize:
    """No chunk exceeds CHUNK_SIZE characters."""

    def test_short_text_produces_one_chunk(self):
        from agents.rag.chunker import chunk_entries
        result = chunk_entries([_entry(SHORT_TEXT)])
        assert len(result) == 1

    def test_long_text_produces_multiple_chunks(self):
        from agents.rag.chunker import chunk_entries
        result = chunk_entries([_entry(LONG_TEXT_NO_SEP)])
        assert len(result) > 1

    def test_no_chunk_exceeds_chunk_size(self):
        from agents.rag.chunker import CHUNK_SIZE, chunk_entries
        result = chunk_entries([_entry(LONG_TEXT_PARA)])
        for chunk in result:
            assert len(chunk.content) <= CHUNK_SIZE, (
                f"Chunk too long: {len(chunk.content)} chars"
            )

    def test_empty_entry_list_returns_empty(self):
        from agents.rag.chunker import chunk_entries
        assert chunk_entries([]) == []

    def test_entry_with_empty_text_skipped(self):
        """An entry with empty text produces no chunks."""
        from agents.rag.chunker import chunk_entries
        result = chunk_entries([_entry("")])
        assert len(result) == 0


# ──────────────────────────────────────────────
# Overlap
# ──────────────────────────────────────────────

class TestChunkOverlap:
    """Consecutive chunks share CHUNK_OVERLAP chars (tested on separator-free text)."""

    def test_consecutive_chunks_share_content(self):
        """For text with no separators, the tail of chunk[i] appears in chunk[i+1]."""
        from agents.rag.chunker import CHUNK_OVERLAP, chunk_entries
        result = chunk_entries([_entry(LONG_TEXT_NO_SEP)])
        assert len(result) >= 2
        for i in range(len(result) - 1):
            tail = result[i].content[-CHUNK_OVERLAP:]
            assert tail in result[i + 1].content, (
                f"Chunk {i} tail not found in chunk {i+1}"
            )


# ──────────────────────────────────────────────
# Metadata preservation
# ──────────────────────────────────────────────

class TestMetadataPreservation:
    """source_topic and source_field are preserved from the entry."""

    def test_source_topic_preserved(self):
        from agents.rag.chunker import chunk_entries
        result = chunk_entries([_entry(LONG_TEXT_PARA, topic="deep learning")])
        for chunk in result:
            assert chunk.source_topic == "deep learning"

    def test_source_field_preserved(self):
        from agents.rag.chunker import chunk_entries
        result = chunk_entries([_entry(LONG_TEXT_PARA, field="physics")])
        for chunk in result:
            assert chunk.source_field == "physics"

    def test_metadata_preserved_across_entries(self):
        """Each entry's metadata applies to its own chunks only."""
        from agents.rag.chunker import chunk_entries
        entries = [
            _entry(LONG_TEXT_PARA, topic="algorithms", field="computer science"),
            _entry(LONG_TEXT_PARA, topic="mechanics", field="physics"),
        ]
        result = chunk_entries(entries)
        cs_chunks = [c for c in result if c.source_field == "computer science"]
        phys_chunks = [c for c in result if c.source_field == "physics"]
        assert all(c.source_topic == "algorithms" for c in cs_chunks)
        assert all(c.source_topic == "mechanics" for c in phys_chunks)
        assert len(cs_chunks) + len(phys_chunks) == len(result)


# ──────────────────────────────────────────────
# chunk_index
# ──────────────────────────────────────────────

class TestChunkIndex:
    """chunk_index is globally sequential starting at 0."""

    def test_single_entry_starts_at_zero(self):
        from agents.rag.chunker import chunk_entries
        result = chunk_entries([_entry(LONG_TEXT_PARA)])
        assert result[0].chunk_index == 0

    def test_single_entry_sequential(self):
        from agents.rag.chunker import chunk_entries
        result = chunk_entries([_entry(LONG_TEXT_PARA)])
        for i, chunk in enumerate(result):
            assert chunk.chunk_index == i

    def test_multi_entry_global_sequential(self):
        """chunk_index continues counting across entries, not restarting per entry."""
        from agents.rag.chunker import chunk_entries
        entries = [_entry(LONG_TEXT_PARA), _entry(LONG_TEXT_PARA)]
        result = chunk_entries(entries)
        for i, chunk in enumerate(result):
            assert chunk.chunk_index == i


# ──────────────────────────────────────────────
# Placeholder embedding
# ──────────────────────────────────────────────

class TestPlaceholderEmbedding:
    """Chunks are created with zero embeddings (filled by indexer in T2.3)."""

    def test_embedding_is_list(self):
        from agents.rag.chunker import chunk_entries
        result = chunk_entries([_entry(SHORT_TEXT)])
        assert isinstance(result[0].embedding, list)

    def test_embedding_is_all_zeros(self):
        from agents.rag.chunker import chunk_entries
        result = chunk_entries([_entry(SHORT_TEXT)])
        assert all(v == 0.0 for v in result[0].embedding)

    def test_embedding_length_is_384(self):
        from agents.rag.chunker import chunk_entries
        result = chunk_entries([_entry(SHORT_TEXT)])
        assert len(result[0].embedding) == 384


# ──────────────────────────────────────────────
# Determinism
# ──────────────────────────────────────────────

class TestDeterminism:
    """Same input always produces same output."""

    def test_identical_inputs_produce_identical_chunks(self):
        from agents.rag.chunker import chunk_entries
        entries = [_entry(LONG_TEXT_PARA)]
        result1 = chunk_entries(entries)
        result2 = chunk_entries(entries)
        assert len(result1) == len(result2)
        for c1, c2 in zip(result1, result2):
            assert c1.content == c2.content
            assert c1.chunk_index == c2.chunk_index
