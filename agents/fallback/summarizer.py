"""Conversation context summarizer.

Generates a concise summary of what was asked and what was attempted,
for inclusion in the FallbackResponse.context_summary field. This gives
the human who picks up the conversation enough context to help quickly.

Uses the standard call_llm + Instructor pattern for structured output.
"""

from pydantic import BaseModel, Field

from llm import call_llm


class ContextSummary(BaseModel):
    """Structured LLM output for context summarization."""

    summary: str = Field(
        ...,
        description="One or two sentence summary of the conversation context",
    )


_SYSTEM_PROMPT = """\
You are a helpful assistant summarizing a conversation for a human expert who will
follow up with the user. Write one or two sentences describing:
  1. What the user asked
  2. What was attempted or found (if anything)

Be concise and professional. Do not include any booking or scheduling language."""


def _build_prompt(query: str, response: str | None) -> str:
    """Format the summarization prompt."""
    parts = [f"User query: {query}"]
    if response:
        parts.append(f"Attempted response: {response}")
    else:
        parts.append("No response was generated before fallback was triggered.")
    return "\n".join(parts)


def summarize_context(query: str, response: str | None = None) -> str:
    """Summarize the conversation context for a fallback response.

    Args:
        query:    The user's original query.
        response: The attempted response, if one was generated before fallback.

    Returns:
        A concise summary string for FallbackResponse.context_summary.
    """
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": _build_prompt(query, response)},
    ]
    result = call_llm(response_model=ContextSummary, messages=messages)
    return result.summary
