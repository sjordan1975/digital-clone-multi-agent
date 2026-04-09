"""Style embedder for the Digital Clone system.

Converts 11 scalar style features into an L2-normalized embedding vector
using min-max scaling followed by L2 normalization.

Design (professor-confirmed, classical stylometry):
  features → min-max scale to [0, 1] → L2 normalize → style embedding

The feature vector IS the embedding — no SentenceTransformer involved.
SentenceTransformer is used separately for RAG chunk indexing, not style.

Style scoring (T3.1) works by running the same pipeline on the generated
response and computing cosine similarity between the two L2-normalized
feature vectors. This directly compares stylometric fingerprints.

L2 normalization is required so that cosine similarity = dot product,
which is consistent with the FAISS IndexFlatIP convention used in RAG.

Min-max scaling is applied per feature using domain-specific ranges to
bring all features onto a comparable [0, 1] scale before normalization.
Without this, avg_sentence_length (≈14) and response_length_mean (≈185)
would dominate the L2 norm and distort cosine similarity comparisons.
"""

import numpy as np

from models import EmailMessage

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

# Canonical feature order — must be consistent across all calls.
# This defines the position of each feature in the embedding vector.
FEATURE_KEYS: list[str] = [
    "avg_sentence_length",
    "vocabulary_richness",
    "formality_score",
    "punctuation_density",
    "capitalization_rate",
    "response_length_mean",
    "question_frequency",
    "exclamation_frequency",
    "greeting_frequency",
    "closing_frequency",
    "technical_term_density",
]

# Expected value ranges for min-max scaling.
# Based on typical Enron corporate email corpus characteristics.
# Values outside these ranges are clipped to [0, 1].
FEATURE_RANGES: dict[str, tuple[float, float]] = {
    "avg_sentence_length":    (0.0, 50.0),   # words per sentence
    "vocabulary_richness":    (0.0, 1.0),    # unique/total ratio
    "formality_score":        (0.0, 1.0),    # formal/(formal+informal)
    "punctuation_density":    (0.0, 1.0),    # punctuation marks per word
    "capitalization_rate":    (0.0, 1.0),    # uppercase/total alpha ratio
    "response_length_mean":   (0.0, 500.0),  # words per email
    "question_frequency":     (0.0, 5.0),    # question marks per email
    "exclamation_frequency":  (0.0, 5.0),    # exclamation marks per email
    "greeting_frequency":     (0.0, 1.0),    # fraction with greeting
    "closing_frequency":      (0.0, 1.0),    # fraction with closing
    "technical_term_density": (0.0, 1.0),    # technical terms per word
}

# Embedding dimension = number of style features
STYLE_EMBEDDING_DIM: int = len(FEATURE_KEYS)


# ──────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────

def _scale_features(features: dict) -> np.ndarray:
    """Min-max scale feature values to [0, 1] using domain-specific ranges.

    Args:
        features: Dict mapping feature names to scalar float values.

    Returns:
        numpy array of shape (STYLE_EMBEDDING_DIM,) with values in [0, 1].
    """
    vec = []
    for key in FEATURE_KEYS:
        value = float(features.get(key, 0.0))
        lo, hi = FEATURE_RANGES[key]
        scaled = (value - lo) / (hi - lo) if hi > lo else 0.0
        scaled = max(0.0, min(1.0, scaled))  # clip to [0, 1]
        vec.append(scaled)
    return np.array(vec, dtype=np.float32)


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def embed_style_features(features: dict) -> list[float]:
    """Convert style features to an L2-normalized embedding vector.

    Pipeline: features → min-max scale → L2 normalize → embedding

    Args:
        features: Dict of 11 scalar style features from extract_features().

    Returns:
        L2-normalized list of STYLE_EMBEDDING_DIM floats. Returns a zero
        vector if all scaled feature values are zero.
    """
    vec = _scale_features(features)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.tolist()
