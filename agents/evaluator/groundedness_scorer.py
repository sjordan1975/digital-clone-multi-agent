"""Groundedness scorer — LLM-as-judge for factual grounding.

Asks an LLM to score how well a generated response is grounded in the
retrieved context chunks. A score of 1.0 means every claim is directly
supported by the context; 0.0 means the response ignores or contradicts it.

This is the "hallucination detector" in the evaluation pipeline: it catches
cases where the generator extrapolated beyond what the retrieved passages
actually support.

Uses the standard call_llm + Instructor pattern for structured output.
"""

from pydantic import BaseModel, Field

from llm import call_llm
from models import KnowledgeChunk


class GroundednessJudgment(BaseModel):
    """Structured LLM output for groundedness evaluation."""

    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Groundedness score: 0.0 (not grounded) to 1.0 (fully grounded)",
    )
    reasoning: str = Field(
        ...,
        description="One sentence explaining the score",
    )


_SYSTEM_PROMPT = """\
You are an evaluation judge assessing whether an AI response is grounded in provided source context.

Score the response from 0.0 to 1.0:
  1.0 — Every claim is directly supported by the provided context.
  0.7 — Most claims are supported; minor inference present.
  0.5 — About half the claims have direct support; rest are general knowledge.
  0.3 — Few claims are directly supported; response mostly uses prior knowledge.
  0.0 — Response contradicts or entirely ignores the provided context.

Return a JSON with "score" (float 0.0–1.0) and "reasoning" (one sentence)."""


def _build_judge_prompt(
    response: str,
    chunks_and_scores: list[tuple[KnowledgeChunk, float]],
) -> str:
    """Format context passages and response into the judge prompt."""
    parts = []
    for i, (chunk, score) in enumerate(chunks_and_scores, start=1):
        parts.append(
            f"[{i}] ({chunk.source_field}: {chunk.source_topic}, score={score:.3f})\n"
            f"{chunk.content}"
        )
    context = "\n\n".join(parts)
    return (
        f"Context:\n{context}\n\n"
        f"Response to evaluate:\n{response}\n\n"
        "How well is the response grounded in the provided context?"
    )


def score_groundedness(
    response: str,
    chunks_and_scores: list[tuple[KnowledgeChunk, float]],
) -> float:
    """Score how well the response is grounded in retrieved context.

    Args:
        response:          The generated response text to evaluate.
        chunks_and_scores: Top-K (KnowledgeChunk, cosine_score) pairs
                           from the retriever.

    Returns:
        Groundedness score in [0.0, 1.0]. Returns 0.0 if no context
        chunks were provided (nothing to be grounded in).
    """
    if not chunks_and_scores:
        return 0.0

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": _build_judge_prompt(response, chunks_and_scores)},
    ]
    judgment = call_llm(response_model=GroundednessJudgment, messages=messages)
    return judgment.score
