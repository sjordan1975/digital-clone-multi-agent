"""Shared embedding service for the Digital Clone system.

Provides L2-normalized embeddings using all-MiniLM-L6-v2.
Used by both ChatStyleAgent (style embeddings) and RAGAgent (chunk embeddings).

Design decisions:
- Lazy loading: model loaded on first use, not at import
- Singleton pattern: model instance reused across calls
- L2 normalization: required for cosine similarity via FAISS IndexFlatIP
"""

import numpy as np
from sentence_transformers import SentenceTransformer

# Model specification per _instructions.md line 283
MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# Singleton model instance
_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    """Get or create the SentenceTransformer model instance.

    Lazy loading ensures model is only loaded when first needed,
    not at import time. Singleton pattern ensures it's loaded once.
    """
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    """Generate L2-normalized embeddings for a list of texts.

    Args:
        texts: List of strings to embed.

    Returns:
        numpy array of shape (len(texts), 384) with L2-normalized embeddings.
        Empty input returns shape (0, 384).
    """
    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    model = get_model()

    # Generate embeddings
    embeddings = model.encode(texts, convert_to_numpy=True)

    # L2 normalize for cosine similarity via dot product
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    # Avoid division by zero for edge cases
    norms = np.where(norms == 0, 1, norms)
    normalized = embeddings / norms

    return normalized.astype(np.float32)
