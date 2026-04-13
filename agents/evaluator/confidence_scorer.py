"""Confidence scorer for the EvaluatorAgent.

Computes a confidence score from three purely algorithmic signals — no LLM.

Components:
  retrieval_relevance (40%): Mean cosine similarity of retrieved chunks.
      High scores mean the knowledge base contained on-topic content.
  completeness (40%): Actual response word count as a fraction of the
      employee's expected length (profile.style_features["response_length_mean"]).
      A 20-word response against Allen's 185-word average scores 0.11.
      Capped at 1.0 — longer-than-expected is complete (style score already
      penalises length deviation in both directions via response_length_mean).
  uncertainty_free (20%): Absence of hedging language in the response.
      Words like "I think" or "maybe" indicate the generator itself is unsure.

Final: 0.4×relevance + 0.4×completeness + 0.2×uncertainty_free

Why asymmetric completeness: "completeness" asks "did the response try hard
enough to answer?" — a one-sided concern. Too-short = incomplete. Too-long is
already penalised by the style score (response_length_mean is one of the 11
style features). Double-penalising length via a distance metric here would
inflate style's effective weight from 40% to ~56%.

Why no LLM here: retrieval quality and hedging language are mechanical
signals that don't need semantic judgment. Keeping this algorithmic makes
it fast, deterministic, and cheap — important since it runs on every query.
"""

from models import KnowledgeChunk, StyleProfile

# Phrases that indicate the response itself expresses uncertainty.
_HEDGING_PHRASES: frozenset[str] = frozenset({
    "i think",
    "i believe",
    "i'm not sure",
    "i am not sure",
    "maybe",
    "perhaps",
    "possibly",
    "it might",
    "it could",
    "i don't know",
    "i do not know",
    "unclear",
    "uncertain",
    "not certain",
    "hard to say",
    "it's possible",
    "it is possible",
    "might be",
    "could be",
})


def _retrieval_relevance(chunks_and_scores: list[tuple[KnowledgeChunk, float]]) -> float:
    """Mean cosine similarity of retrieved chunks, clipped to [0, 1].

    Retrieval scores from FAISS IndexFlatIP are cosine similarities on
    L2-normalized vectors. For SentenceTransformer embeddings these can
    technically be negative, so we clip before averaging.
    """
    if not chunks_and_scores:
        return 0.0
    clipped = [max(0.0, min(1.0, score)) for _, score in chunks_and_scores]
    return sum(clipped) / len(clipped)


def _completeness(response: str, expected_length: float) -> float:
    """Response length as a fraction of the employee's expected length.

    Args:
        response:        The generated response text.
        expected_length: Employee's typical response word count from their
                         style profile (style_features["response_length_mean"]).
                         Returns 1.0 if expected_length <= 0 (no baseline).

    Returns:
        min(1.0, actual_words / expected_length). A response meeting or
        exceeding the employee's typical length scores 1.0.
    """
    if expected_length <= 0:
        return 1.0
    actual = len(response.split())
    return min(1.0, actual / expected_length)


def _uncertainty_free(response: str) -> float:
    """Score based on absence of hedging language.

    Each unique hedging phrase detected reduces the score by 0.25,
    floored at 0.0. A clean, direct response scores 1.0.
    """
    lower = response.lower()
    hits = sum(1 for phrase in _HEDGING_PHRASES if phrase in lower)
    return max(0.0, 1.0 - hits * 0.25)


def score_confidence(
    response: str,
    chunks_and_scores: list[tuple[KnowledgeChunk, float]],
    profile: StyleProfile,
) -> float:
    """Compute a confidence score from retrieval quality and response signals.

    Args:
        response:          The generated response text to evaluate.
        chunks_and_scores: Top-K (KnowledgeChunk, cosine_score) pairs
                           from the retriever.
        profile:           The employee's style profile, used to read the
                           expected response length for completeness scoring.

    Returns:
        Confidence score in [0.0, 1.0].
    """
    relevance = _retrieval_relevance(chunks_and_scores)
    expected_length = profile.style_features.get("response_length_mean", 0.0)
    completeness = _completeness(response, expected_length)
    unc_free = _uncertainty_free(response)
    return 0.4 * relevance + 0.4 * completeness + 0.2 * unc_free
