"""LangGraph state definition for the Digital Clone pipeline.

The state is a TypedDict that flows through all agent nodes in the graph.
Each node reads the fields it needs and returns only the fields it updates.

total=False: all fields are optional, enabling partial state updates per node.

Field lifecycle:
  - query, query_type: set by caller at graph entry
  - query_intent: set by classifier node ('knowledge', 'booking', etc.)
  - style_profile: set by ChatStyleAgent
  - retrieved_chunks, raw_response: set by RAGAgent
  - styled_response: set by ChatStyleAgent post-processing
  - evaluation: set by EvaluatorAgent
  - final_response: set by FallbackAgent or PlannerAgent
  - timing: accumulated by PlannerAgent across all nodes
  - error: set by any node on failure
"""

from typing import TypedDict

from models import EvaluationResult, FallbackResponse, KnowledgeChunk, StyleProfile


class DigitalCloneState(TypedDict, total=False):
    """Pipeline state passed between LangGraph nodes."""

    query: str
    query_type: str
    query_intent: str | None
    style_profile: StyleProfile | None
    retrieved_chunks: list[KnowledgeChunk]
    raw_response: str
    styled_response: str
    evaluation: EvaluationResult | None
    final_response: str | FallbackResponse | None
    timing: dict[str, float]
    error: str | None
