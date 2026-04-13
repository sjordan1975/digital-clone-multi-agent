"""EvaluatorAgent — orchestrates quality evaluation of generated responses.

Coordinates three scoring components and a threshold decision to determine
whether a generated response should be delivered or deferred to a human:

  StyleScorer        (T3.1): cosine similarity of style feature embeddings
  GroundednessScorer (T3.2): LLM-as-judge factual grounding
  ConfidenceScorer   (T3.3): retrieval relevance + completeness + uncertainty
  FinalScorer        (T3.4): style_weight×Style + groundedness_weight×Groundedness + confidence_weight×Confidence
  Decision           (T3.5): ≥threshold → deliver, <threshold → fallback

Weights and threshold default to the spec values (0.4 / 0.4 / 0.2, threshold=0.75)
but are configurable at construction time for experimentation. If you change them,
document the before/after metrics in the iteration log.

If you want env-driven weight tuning (e.g. change .env.local, run demo, compare),
read the env vars in main.py or PlannerAgent and pass them here — keep env reading
at the entry point, not inside this class.
"""

from models import EvaluationResult, KnowledgeChunk, StyleProfile
from agents.evaluator.confidence_scorer import score_confidence
from agents.evaluator.decision import DEFAULT_THRESHOLD, make_decision
from agents.evaluator.final_scorer import (
    CONFIDENCE_WEIGHT,
    GROUNDEDNESS_WEIGHT,
    STYLE_WEIGHT,
    compute_final_score,
)
from agents.evaluator.groundedness_scorer import score_groundedness
from agents.evaluator.style_scorer import score_style


class EvaluatorAgent:
    """Evaluates generated responses for style, groundedness, and confidence.

    Args:
        threshold:           Minimum final score to deliver. Defaults to 0.75.
        style_weight:        Weight for style score. Defaults to 0.4.
        groundedness_weight: Weight for groundedness score. Defaults to 0.4.
        confidence_weight:   Weight for confidence score. Defaults to 0.2.
    """

    def __init__(
        self,
        threshold: float = DEFAULT_THRESHOLD,
        style_weight: float = STYLE_WEIGHT,
        groundedness_weight: float = GROUNDEDNESS_WEIGHT,
        confidence_weight: float = CONFIDENCE_WEIGHT,
    ) -> None:
        total = style_weight + groundedness_weight + confidence_weight
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Weights must sum to 1.0, got {total:.6f} "
                f"(style={style_weight}, groundedness={groundedness_weight}, confidence={confidence_weight})"
            )
        self.threshold = threshold
        self.style_weight = style_weight
        self.groundedness_weight = groundedness_weight
        self.confidence_weight = confidence_weight

    def evaluate(
        self,
        response: str,
        profile: StyleProfile,
        chunks_and_scores: list[tuple[KnowledgeChunk, float]],
    ) -> EvaluationResult:
        """Evaluate a generated response against style and knowledge criteria.

        Args:
            response:          The generated response text to evaluate.
            profile:           The employee's style profile.
            chunks_and_scores: Retrieved (KnowledgeChunk, cosine_score) pairs
                               used to generate the response.

        Returns:
            EvaluationResult with all component scores and a deliver/fallback decision.
        """
        style = score_style(response, profile)
        groundedness = score_groundedness(response, chunks_and_scores)
        confidence = score_confidence(response, chunks_and_scores, profile)
        final = compute_final_score(
            style,
            groundedness,
            confidence,
            style_weight=self.style_weight,
            groundedness_weight=self.groundedness_weight,
            confidence_weight=self.confidence_weight,
        )
        decision = make_decision(final, self.threshold)

        return EvaluationResult(
            style_score=style,
            groundedness_score=groundedness,
            confidence_score=confidence,
            final_score=final,
            decision=decision,
        )
