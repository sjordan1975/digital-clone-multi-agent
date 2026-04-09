"""Semantic retriever for the RAG knowledge base.

Embeds a query string and searches the FAISS index for the top-K most
similar chunks. Returns (KnowledgeChunk, score) pairs sorted by cosine
similarity descending.

Cosine similarity works here because:
  - All index vectors are L2-normalized (by embeddings.embed_texts)
  - The query is also L2-normalized via the same function
  - IndexFlatIP inner product on unit vectors = cosine similarity
"""

import faiss
import numpy as np

from embeddings import embed_texts
from models import KnowledgeChunk


def retrieve(
    query: str,
    index: faiss.IndexFlatIP,
    chunks: list[KnowledgeChunk],
    k: int = 5,
) -> list[tuple[KnowledgeChunk, float]]:
    """Search the FAISS index for the top-K chunks most similar to the query.

    Args:
        query:  The user's question or search string.
        index:  FAISS IndexFlatIP built by agents/rag/indexer.py.
        chunks: The same KnowledgeChunk list used to build the index
                (positional correspondence: index position i ↔ chunks[i]).
        k:      Number of results to return. Clamped to index.ntotal.

    Returns:
        List of (KnowledgeChunk, score) tuples, sorted by score descending.
        Returns an empty list if the index is empty.
    """
    if index.ntotal == 0:
        return []

    query_vec = embed_texts([query])          # shape (1, 384), L2-normalized
    k_actual = min(k, index.ntotal)
    scores, ids = index.search(query_vec, k=k_actual)

    return [
        (chunks[int(ids[0][i])], float(scores[0][i]))
        for i in range(k_actual)
        if ids[0][i] >= 0                     # FAISS uses -1 for empty slots
    ]
