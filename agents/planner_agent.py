"""PlannerAgent — compiles and runs the LangGraph pipeline.

Holds pre-built agent instances, wires them into a compiled LangGraph workflow,
and exposes a single run() entry point with per-node and total timing.

Timing is measured with time.perf_counter() and stored in state['timing']:
  - 'style_ms', 'rag_ms', 'evaluator_ms', 'fallback_ms' or 'deliver_ms'
  - 'total_ms': wall-clock time for the full invoke() call

Usage:
    planner = PlannerAgent(style_agent, rag_agent, evaluator_agent, fallback_agent)
    state = planner.run("What is gradient descent?", query_type="factual")
    print(state['final_response'])
    print(state['timing'])
"""

import time
from typing import Callable

from agents.fallback_agent import FallbackAgent
from agents.evaluator_agent import EvaluatorAgent
from agents.rag_agent import RAGAgent
from agents.style_agent import ChatStyleAgent
from graph.nodes import (
    deliver_node,
    make_classifier_node,
    make_evaluator_node,
    make_fallback_node,
    make_rag_node,
    make_style_node,
)
from graph.state import DigitalCloneState
from graph.workflow import build_workflow


def _timed_node(name: str, node_fn: Callable) -> Callable:
    """Wrap a node function to record its execution time in state['timing'].

    Each invocation reads the current timing dict from state, adds
    'name_ms' for this node, and merges it into the returned state update.

    Args:
        name:    Key prefix used in timing dict (e.g. 'style' → 'style_ms').
        node_fn: The original node function to wrap.

    Returns:
        Wrapped node function that includes timing in its returned dict.
    """
    def wrapper(state: DigitalCloneState) -> dict:
        t0 = time.perf_counter()
        result = node_fn(state)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        existing = state.get("timing") or {}
        return {**result, "timing": {**existing, f"{name}_ms": elapsed_ms}}

    return wrapper


class PlannerAgent:
    """Orchestrates the full Digital Clone pipeline via a compiled LangGraph.

    Args:
        style_agent:     ChatStyleAgent with a pre-built style profile.
        rag_agent:       RAGAgent with a pre-built FAISS index.
        evaluator_agent: EvaluatorAgent for quality scoring.
        fallback_agent:  FallbackAgent for booking-link generation.
    """

    def __init__(
        self,
        style_agent: ChatStyleAgent,
        rag_agent: RAGAgent,
        evaluator_agent: EvaluatorAgent,
        fallback_agent: FallbackAgent,
    ) -> None:
        self.style_agent = style_agent
        self.rag_agent = rag_agent
        self.evaluator_agent = evaluator_agent
        self.fallback_agent = fallback_agent
        self._graph = self._build_graph()

    def _build_graph(self) -> object:
        """Compile the LangGraph workflow with timed node wrappers."""
        return build_workflow(
            style_node=_timed_node("style", make_style_node(self.style_agent)),
            classifier_node=_timed_node("classifier", make_classifier_node()),
            rag_node=_timed_node("rag", make_rag_node(self.rag_agent)),
            evaluator_node=_timed_node("evaluator", make_evaluator_node(self.evaluator_agent)),
            fallback_node=_timed_node("fallback", make_fallback_node(self.fallback_agent)),
            deliver_node=_timed_node("deliver", deliver_node),
        )

    def run(self, query: str, query_type: str = "general") -> DigitalCloneState:
        """Run the full pipeline for a single query.

        Args:
            query:      The user's question.
            query_type: Query category (e.g. 'factual', 'personal', 'general').
                        Stored in state for downstream analysis.

        Returns:
            Final DigitalCloneState with all fields populated, including:
              - final_response: str (deliver) or FallbackResponse (fallback)
              - timing: dict with per-node and total_ms values
              - error: set if an unrecoverable exception occurred
        """
        if not query.strip():
            raise ValueError("Query cannot be empty or whitespace-only.")

        initial_state: DigitalCloneState = {
            "query": query,
            "query_type": query_type,
            "timing": {},
        }

        t0 = time.perf_counter()
        final_state = self._graph.invoke(initial_state)
        total_ms = (time.perf_counter() - t0) * 1000

        timing = {**final_state.get("timing", {}), "total_ms": total_ms}
        return {**final_state, "timing": timing}
