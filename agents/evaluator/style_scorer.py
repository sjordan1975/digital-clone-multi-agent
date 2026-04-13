"""Style scorer for the EvaluatorAgent.

Measures how well a generated response matches an employee's communication
style by computing cosine similarity between style feature embeddings.

Algorithm:
  1. Wrap the response string in a synthetic EmailMessage (extract_features
     takes list[EmailMessage] and only reads .body — this is the clean reuse path)
  2. Extract the same 11 style features used to build the profile
  3. Apply the same min-max scaling + L2 normalization pipeline
  4. Cosine similarity = dot product of two L2-normalized vectors

Property: if response text is drawn from the same distribution as the
training emails, the score will be near 1.0. A response built from a
single text evaluated against a profile built from that same text
will return exactly 1.0 (identical unit vectors).
"""

from datetime import datetime, timezone

import numpy as np

from agents.style.embedder import embed_style_features
from agents.style.feature_extractor import extract_features
from models import EmailMessage, StyleProfile


def score_style(response: str, profile: StyleProfile) -> float:
    """Compute style similarity between a response and an employee's profile.

    Args:
        response: The generated response text to evaluate.
        profile:  The employee's style profile with an L2-normalized embedding.

    Returns:
        Cosine similarity in [0.0, 1.0]. Returns 0.0 for empty or
        whitespace-only responses — no text means no stylistic content
        to evaluate, regardless of the formality sentinel in the extractor.
    """
    if not response.strip():
        return 0.0

    dummy = EmailMessage(
        sender="system@clone",
        recipients=[],
        subject="",
        body=response,
        timestamp=datetime.now(tz=timezone.utc),
        folder="Generated",
    )
    features = extract_features([dummy])
    response_embedding = embed_style_features(features)

    profile_vec = np.array(profile.style_embedding, dtype=np.float32)
    response_vec = np.array(response_embedding, dtype=np.float32)
    return float(np.dot(profile_vec, response_vec))
