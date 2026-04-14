"""Fallback trigger detector.

Evaluates four conditions to decide whether a fallback response is needed.
Returns the first matching trigger reason in priority order, or None.

Priority (highest → lowest):
  1. system_error   — any exception was raised during pipeline execution
  2. user_request   — query_intent is 'booking' (set by the LLM classifier)
  3. low_confidence — final_score is below the delivery threshold
  4. uncertainty    — query itself contains multiple hedging phrases

Why this priority:
  - system_error must be caught before anything else — the pipeline may be
    in an inconsistent state and the score (if any) can't be trusted.
  - user_request fires when the classifier identified booking intent. The
    classifier is the single source of truth for intent; we do not re-derive
    it from phrase matching here.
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


def detect_trigger(
    query: str,
    final_score: float | None = None,
    error: Exception | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    query_intent: str | None = None,
) -> TriggerReason | None:
    """Detect whether a fallback should be triggered.

    Args:
        query:        The user's query string.
        final_score:  Final evaluation score, or None if evaluation did not run.
        error:        Any exception raised during pipeline execution, or None.
        threshold:    Minimum score to deliver without fallback. Defaults to 0.75.
        query_intent: Intent classified upstream ('booking', 'knowledge', etc.).
                      When 'booking', fires user_request without phrase matching.

    Returns:
        The trigger reason string, or None if no fallback is needed.
    """
    if error is not None:
        return "system_error"

    if query_intent == "booking":
        return "user_request"

    if final_score is not None and final_score < threshold:
        return "low_confidence"

    lower = query.lower()
    hedging_hits = sum(1 for phrase in _HEDGING_PHRASES if phrase in lower)
    if hedging_hits >= _UNCERTAINTY_THRESHOLD:
        return "uncertainty"

    return None
