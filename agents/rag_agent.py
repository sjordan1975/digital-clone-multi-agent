"""RAGAgent — orchestrates the RAG knowledge retrieval pipeline.

Coordinates Phase 2 components:
  - textbook_loader: load entries from open-phi/textbooks
  - chunker:         split entries into 500-char chunks
  - indexer:         embed chunks and build FAISS IndexFlatIP
  - retriever:       semantic search for top-K relevant chunks
  - generator:       LLM call to produce a factual response with citations

Usage:
    agent = RAGAgent(field="computer science", k=5)
    agent.build_index()                          # one-time setup
    result = agent.query("What is gradient descent?")
    print(result.response, result.citations)

The RAGAgent produces neutral, factual responses. Style is applied
separately by the PlannerAgent using the ChatStyleAgent's profile.
"""

from dataclasses import dataclass
from pathlib import Path

import faiss

from loaders.textbook_loader import DEFAULT_CACHE_DIR, load_textbook_entries
from agents.rag.chunker import chunk_entries
from agents.rag.indexer import build_index
from agents.rag.retriever import retrieve
from agents.rag.generator import generate_response, RAGResponse
from models import KnowledgeChunk


@dataclass
class RAGQueryResult:
    """Result of a RAGAgent.query() call.

    response:         Neutral, factual answer from the LLM.
    citations:        Source references in "field: topic" format.
    retrieved_chunks: The (chunk, score) pairs used to generate the response.
                      Needed by the groundedness evaluator.
    """

    response: str
    citations: list[str]
    retrieved_chunks: list[tuple[KnowledgeChunk, float]]


class RAGAgent:
    """Retrieval-Augmented Generation agent for the Digital Clone system.

    Builds a FAISS index from textbook content and answers queries by
    retrieving relevant chunks and generating grounded responses.

    Args:
        field:     Filter textbooks to this field (default: "computer science").
        topics:    Further filter to specific topics (default: all topics in field).
        k:         Number of chunks to retrieve per query (default: 5).
        cache_dir: Directory for textbook cache files (default: data/).
    """

    def __init__(
        self,
        field: str = "computer science",
        topics: list[str] | None = None,
        k: int = 5,
        cache_dir: Path | None = DEFAULT_CACHE_DIR,
    ) -> None:
        self.field = field
        self.topics = topics
        self.k = k
        self.cache_dir = cache_dir
        self._index: faiss.IndexFlatIP | None = None
        self._chunks: list[KnowledgeChunk] = []

    def build_index(self) -> int:
        """Load textbooks, chunk them, and build the FAISS index.

        This is a one-time setup step. Call before query().

        Returns:
            Number of chunks indexed (target: 900+).
        """
        entries = load_textbook_entries(
            field=self.field,
            topics=self.topics,
            cache_dir=self.cache_dir,
        )
        chunks = chunk_entries(entries)
        self._index, self._chunks = build_index(chunks)
        return len(self._chunks)

    def query(self, question: str) -> RAGQueryResult:
        """Retrieve relevant chunks and generate a grounded response.

        Args:
            question: The user's query.

        Returns:
            RAGQueryResult with response text, citations, and retrieved chunks.

        Raises:
            RuntimeError: If build_index() has not been called.
        """
        if self._index is None:
            raise RuntimeError(
                "Index not built. Call build_index() before querying."
            )

        chunks_and_scores = retrieve(
            query=question,
            index=self._index,
            chunks=self._chunks,
            k=self.k,
        )
        response = generate_response(question, chunks_and_scores)

        return RAGQueryResult(
            response=response.response,
            citations=response.citations,
            retrieved_chunks=chunks_and_scores,
        )
