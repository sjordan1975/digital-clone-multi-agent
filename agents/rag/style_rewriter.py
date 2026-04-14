"""Style rewriter — rewrites a RAG response to match an employee's communication style.

Takes the neutral, factual response from the RAG generator and rewrites it
using concrete style constraints extracted from the employee's StyleProfile.
This is the step that connects knowledge retrieval (Phase 2) to meaningful
style evaluation (Phase 3): the evaluator must compare a STYLED response
against the employee's fingerprint, not the raw textbook-grounded output.

Input:  raw_response (str), StyleProfile
Output: rewritten response string

Design:
  - Style constraints are extracted from profile.style_features and injected
    into the system prompt as explicit, measurable targets.
  - Word count is a soft prompt instruction only — enforcing it as a hard
    constraint would degrade groundedness on technical queries.
  - Sentence length and tone are structural constraints that shape style
    without affecting factual content.
  - Instructor + Pydantic (via call_llm) ensures the LLM returns a clean
    string field rather than freeform text.
"""

from pydantic import BaseModel, Field

from llm import call_llm
from models import StyleProfile


class StyledResponse(BaseModel):
    """Structured output from the style rewriter.

    response: The raw RAG answer rewritten in the employee's communication style.
              All factual content from the original must be preserved.
    """

    response: str = Field(
        ...,
        description="Response rewritten in the employee's communication style",
    )


def _build_style_prompt(profile: StyleProfile) -> str:
    """Build a concrete style constraint prompt from a StyleProfile.

    Extracts numeric features and converts them to human-readable instructions
    the LLM can follow. Keeps constraints specific and measurable rather than
    vague ("be concise" → "aim for ~70 words").

    Args:
        profile: The employee's StyleProfile with extracted features.

    Returns:
        A system prompt string with explicit style constraints.
    """
    f = profile.style_features
    avg_sentence_words = round(f.get("avg_sentence_length", 10))
    formality = f.get("formality_score", 0.8)
    question_freq = f.get("question_frequency", 0.5)

    tone = "professional but conversational" if formality > 0.7 else "casual and direct"
    question_note = (
        " A brief follow-up question at the end is natural for this person."
        if question_freq > 0.5
        else ""
    )

    return f"""\
You are rewriting a response to match a specific employee's email communication style.

Style constraints (learned from their real email history):
- Sentence length: ~{avg_sentence_words} words per sentence. Short, direct sentences.
- Tone: {tone}
- No hedging language: do not use phrases like "it is important to note", \
"one might argue", "it should be mentioned", "generally speaking"
- No academic signposting: do not use "firstly", "in conclusion", "furthermore", \
"to summarize", "in summary"
- Write as if composing a quick professional email reply, not an essay or report.{question_note}

Critical: preserve ALL factual content from the original response. \
Do not omit, alter, or fabricate any facts."""


def rewrite_response(raw_response: str, profile: StyleProfile) -> str:
    """Rewrite a RAG response to match an employee's communication style.

    Args:
        raw_response: The neutral, factual response from the RAG generator.
        profile:      The employee's StyleProfile with extracted style features.

    Returns:
        The rewritten response string in the employee's communication style.
    """
    system_prompt = _build_style_prompt(profile)
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Rewrite this response in the employee's style:\n\n{raw_response}",
        },
    ]
    result = call_llm(response_model=StyledResponse, messages=messages)
    return result.response
