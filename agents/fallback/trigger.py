"""Fallback trigger detector.

Evaluates four conditions to decide whether a fallback response is needed.
Returns the first matching trigger reason in priority order, or None.

Priority (highest → lowest):
  1. system_error   — any exception was raised during pipeline execution
  2. user_request   — query explicitly asks to schedule/book a call
  3. low_confidence — final_score is below the delivery threshold
  4. uncertainty    — query itself contains multiple hedging phrases

Why this priority:
  - system_error must be caught before anything else — the pipeline may be
    in an inconsistent state and the score (if any) can't be trusted.
  - user_request should short-circuit the pipeline entirely; if the user
    wants to book a call, no evaluation score changes that.
  - low_confidence is the primary algorithmic gate.
  - uncertainty is the weakest signal — a single "I think" is normal human
    language; only multiple hedging phrases in the same query warrant fallback.

Hedging phrase detection reuses the set from confidence_scorer to ensure
consistent language matching across the pipeline.
"""

from typing import Literal

from agents.evaluator.confidence_scorer import _HEDGING_PHRASES

DEFAULT_THRESHOLD: float = 0.75

# Minimum number of distinct hedging phrases in the query to trigger uncertainty.
_UNCERTAINTY_THRESHOLD: int = 2

TriggerReason = Literal["low_confidence", "user_request", "system_error", "uncertainty"]

# Phrases that indicate the user wants to book a call or speak to a human.
_BOOKING_PHRASES: frozenset[str] = frozenset({
    "schedule a call",
    "schedule a meeting",
    "book a meeting",
    "book a call",
    "talk to someone",
    "speak to someone",
    "speak with someone",
    "talk to a person",
    "connect me with",
    "set up a call",
    "arrange a call",
    "can we meet",
    "let's meet",
})


def detect_trigger(
    query: str,
    final_score: float | None = None,
    error: Exception | None = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> TriggerReason | None:
    """Detect whether a fallback should be triggered.

    Args:
        query:       The user's query string.
        final_score: Final evaluation score, or None if evaluation did not run.
        error:       Any exception raised during pipeline execution, or None.
        threshold:   Minimum score to deliver without fallback. Defaults to 0.75.

    Returns:
        The trigger reason string, or None if no fallback is needed.
    """
    if error is not None:
        return "system_error"

    lower = query.lower()

    if any(phrase in lower for phrase in _BOOKING_PHRASES):
        return "user_request"

    if final_score is not None and final_score < threshold:
        return "low_confidence"

    hedging_hits = sum(1 for phrase in _HEDGING_PHRASES if phrase in lower)
    if hedging_hits >= _UNCERTAINTY_THRESHOLD:
        return "uncertainty"

    return None
