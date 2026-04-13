"""Final score aggregator for the EvaluatorAgent.

Combines style, groundedness, and confidence scores using a weighted formula.

Spec defaults (0.4 / 0.4 / 0.2):
  FinalScore = 0.4 × StyleScore + 0.4 × GroundednessScore + 0.2 × ConfidenceScore

Weights are configurable via EvaluatorAgent — the defaults reflect the spec's
design intent (style and groundedness equally primary; confidence supporting),
but factual domains may warrant a higher groundedness weight and personal-clone
use cases may warrant a higher style weight. Document changes in the iteration
log with before/after metrics.

The module-level constants serve as canonical defaults and can be imported
wherever the spec values are needed directly.
"""

# Spec defaults — import these when you need the canonical values.
STYLE_WEIGHT: float = 0.4
GROUNDEDNESS_WEIGHT: float = 0.4
CONFIDENCE_WEIGHT: float = 0.2


def compute_final_score(
    style_score: float,
    groundedness_score: float,
    confidence_score: float,
    style_weight: float = STYLE_WEIGHT,
    groundedness_weight: float = GROUNDEDNESS_WEIGHT,
    confidence_weight: float = CONFIDENCE_WEIGHT,
) -> float:
    """Compute the weighted final evaluation score.

    Args:
        style_score:        Style similarity in [0, 1] from style_scorer.
        groundedness_score: Factual grounding in [0, 1] from groundedness_scorer.
        confidence_score:   Retrieval confidence in [0, 1] from confidence_scorer.
        style_weight:       Weight for style score. Defaults to 0.4.
        groundedness_weight: Weight for groundedness score. Defaults to 0.4.
        confidence_weight:  Weight for confidence score. Defaults to 0.2.

    Returns:
        Weighted final score. Caller is responsible for ensuring weights
        sum to 1.0 if a normalised [0, 1] output is required.
    """
    return (
        style_weight * style_score
        + groundedness_weight * groundedness_score
        + confidence_weight * confidence_score
    )
