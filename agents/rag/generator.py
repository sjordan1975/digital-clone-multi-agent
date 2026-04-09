"""RAG response generator.

Takes a query and retrieved (chunk, score) pairs, builds a context-grounded
prompt, and calls the LLM to produce a neutral, factual response with citations.

The response is intentionally neutral — style is applied separately by the
PlannerAgent when it combines RAG output with the employee's style profile.
"""

from pydantic import BaseModel, Field

from llm import call_llm
from models import KnowledgeChunk


class RAGResponse(BaseModel):
    """Structured output from the RAG generator.

    response:  Neutral, factual answer grounded in retrieved context.
    citations: Source references in "field: topic" format for each chunk used.
    """

    response: str = Field(..., description="Factual answer grounded in retrieved chunks")
    citations: list[str] = Field(
        default_factory=list,
        description="Source references, e.g. ['computer science: algorithms']",
    )


_SYSTEM_PROMPT = """\
You are a factual assistant. Answer the user's question using ONLY the provided context.
Be neutral, concise, and factual. Do not speculate beyond what the context supports.
Include citations from the source fields and topics provided."""


def _build_context(chunks_and_scores: list[tuple[KnowledgeChunk, float]]) -> str:
    """Format retrieved chunks as numbered context passages."""
    if not chunks_and_scores:
        return "(No relevant context found.)"
    parts = []
    for i, (chunk, score) in enumerate(chunks_and_scores, start=1):
        parts.append(
            f"[{i}] ({chunk.source_field}: {chunk.source_topic})\n{chunk.content}"
        )
    return "\n\n".join(parts)


def generate_response(
    query: str,
    chunks_and_scores: list[tuple[KnowledgeChunk, float]],
) -> RAGResponse:
    """Generate a factual response grounded in retrieved chunks.

    Args:
        query:             The user's question.
        chunks_and_scores: Top-K (chunk, cosine_score) pairs from the retriever.
                           May be empty — the LLM will note lack of context.

    Returns:
        RAGResponse with response text and source citations.
    """
    context = _build_context(chunks_and_scores)
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Context:\n{context}\n\n"
                f"Question: {query}"
            ),
        },
    ]
    return call_llm(response_model=RAGResponse, messages=messages)
