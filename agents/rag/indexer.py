"""FAISS index builder for the RAG knowledge base.

Embeds chunk content using the shared SentenceTransformer singleton
(all-MiniLM-L6-v2, L2-normalized) and stores the vectors in a FAISS
IndexFlatIP. Inner product on L2-normalized vectors is equivalent to
cosine similarity — the same convention used throughout this system.

Input:  list[KnowledgeChunk] (placeholder zero embeddings from chunker)
Output: (faiss.IndexFlatIP, list[KnowledgeChunk]) with real embeddings

The returned index maps position i → chunk with chunk_index i.
The retriever uses this positional correspondence to look up chunk
content after a FAISS search returns an array of integer IDs.
"""

import faiss
import numpy as np

from embeddings import embed_texts
from models import KnowledgeChunk

EMBEDDING_DIM: int = 384


def build_index(
    chunks: list[KnowledgeChunk],
) -> tuple[faiss.IndexFlatIP, list[KnowledgeChunk]]:
    """Embed chunk content and build a FAISS IndexFlatIP.

    Args:
        chunks: KnowledgeChunk instances (placeholder embeddings are replaced).

    Returns:
        A tuple of:
          - faiss.IndexFlatIP with all chunk vectors added
          - list[KnowledgeChunk] with embeddings filled in (same order as input)
    """
    index = faiss.IndexFlatIP(EMBEDDING_DIM)

    if not chunks:
        return index, []

    texts = [c.content for c in chunks]
    vectors = embed_texts(texts)  # shape (N, 384), L2-normalized float32

    index.add(vectors)

    updated = [
        c.model_copy(update={"embedding": vectors[i].tolist()})
        for i, c in enumerate(chunks)
    ]
    return index, updated
