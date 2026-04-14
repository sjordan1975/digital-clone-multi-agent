"""Query intent classifier for the Digital Clone pipeline.

Classifies incoming queries by intent using a lightweight LLM call, enabling
the PlannerAgent to route queries to the appropriate pipeline path before
spending budget on RAG retrieval and evaluation.

This implements the query router requirement (Phase 5: PlannerAgent):
  "Build query router" + "Routes queries through workflow"

Intent taxonomy:
  knowledge  — factual/technical question answerable from the knowledge base
  booking    — wants to schedule a call, meet, or speak to a human directly
  personal   — opinion, personal advice, or emotional support
  off_topic  — entirely outside professional knowledge work scope
  unclear    — ambiguous; cannot be reliably classified

Routing decision:
  booking    → fallback immediately (skip RAG + evaluation entirely)
  all others → full pipeline (RAG → evaluator → deliver or fallback)

Why LLM over rule-based phrase matching:
  "I'd love to catch up sometime" and "let's hop on a call" both express
  booking intent but neither matches a phrase list. Rules fail on paraphrase.
  An LLM classifies by semantic meaning, not surface form — which is the right
  tool for intent classification in a natural-language system.
"""

from typing import Literal

from pydantic import BaseModel, Field

from llm import call_llm


class QueryClassification(BaseModel):
    """Structured LLM output for query intent classification."""

    intent: Literal["knowledge", "booking", "personal", "off_topic", "unclear"] = Field(
        ...,
        description="The primary intent of the user's query",
    )
    reasoning: str = Field(
        ...,
        description="One sentence explaining the classification decision",
    )


_SYSTEM_PROMPT = """\
You are a query intent classifier for a professional AI assistant system.
Classify the user's query into exactly one of these intents:

  knowledge  — factual or technical question answerable from a knowledge base
               (e.g. "What is gradient descent?" "Explain backpropagation.")
  booking    — wants to schedule a meeting, book a call, or speak to a human
               (e.g. "Can we hop on a call?" "Let's set up a meeting.")
  personal   — opinion, personal advice, or emotional support — not knowledge
               (e.g. "What do you think about my career?" "Should I change jobs?")
  off_topic  — completely outside the scope of professional knowledge work
               (e.g. "What's the weather?" "Recommend a restaurant.")
  unclear    — too ambiguous to classify reliably
               (e.g. "Tell me more." "I need help.")

Return JSON with:
  "intent"    — exactly one of the five values above
  "reasoning" — one sentence explaining the classification"""


def classify_query(query: str) -> QueryClassification:
    """Classify a query's intent using an LLM call.

    Args:
        query: The user's input string.

    Returns:
        QueryClassification with an intent label and one-sentence reasoning.
    """
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]
    return call_llm(response_model=QueryClassification, messages=messages)
