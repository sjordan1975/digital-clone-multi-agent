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

Persistence:
  save_index / load_index persist the FAISS index and chunk list to disk so
  subsequent runs skip re-embedding. RAGAgent.build_index() uses mtime
  comparison to detect when the textbook cache has changed and a rebuild
  is needed.
"""

import pickle
from pathlib import Path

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


def save_index(
    index: faiss.IndexFlatIP,
    chunks: list[KnowledgeChunk],
    index_path: Path,
    chunks_path: Path,
) -> None:
    """Persist a FAISS index and its chunk list to disk.

    Args:
        index:       The FAISS index to save.
        chunks:      The corresponding KnowledgeChunk list.
        index_path:  Destination path for the FAISS index file.
        chunks_path: Destination path for the pickled chunks file.
    """
    faiss.write_index(index, str(index_path))
    with open(chunks_path, "wb") as f:
        pickle.dump(chunks, f)


def load_index(
    index_path: Path,
    chunks_path: Path,
) -> tuple[faiss.IndexFlatIP, list[KnowledgeChunk]]:
    """Load a persisted FAISS index and chunk list from disk.

    Args:
        index_path:  Path to the saved FAISS index file.
        chunks_path: Path to the pickled chunks file.

    Returns:
        A tuple of (faiss.IndexFlatIP, list[KnowledgeChunk]).
    """
    index = faiss.read_index(str(index_path))
    with open(chunks_path, "rb") as f:
        chunks = pickle.load(f)
    return index, chunks
