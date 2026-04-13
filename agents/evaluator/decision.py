"""Decision maker for the EvaluatorAgent.

Applies a threshold rule to the final score:

  final_score >= threshold → "deliver"
  final_score <  threshold → "fallback"

The threshold defaults to 0.75 per the project spec (target: 30–40%
fallback rate). It's configurable so experiments can tune it and measure
the resulting fallback rate in the iteration logs.
"""

from typing import Literal

DEFAULT_THRESHOLD: float = 0.75


def make_decision(
    final_score: float,
    threshold: float = DEFAULT_THRESHOLD,
) -> Literal["deliver", "fallback"]:
    """Decide whether to deliver the response or defer to a human.

    Args:
        final_score: Weighted final score from compute_final_score().
        threshold:   Minimum score required to deliver. Defaults to 0.75.

    Returns:
        "deliver" if final_score >= threshold, "fallback" otherwise.
    """
    return "deliver" if final_score >= threshold else "fallback"
