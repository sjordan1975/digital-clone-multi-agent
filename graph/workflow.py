"""LangGraph workflow builder for the Digital Clone pipeline.

Wires the five node functions into a compiled StateGraph with conditional
routing after the evaluator node.

Graph topology:
  START → style → rag → evaluator → [route_after_evaluation]
                                        ├── 'deliver' → deliver → END
                                        └── 'fallback' → fallback → END
"""

from typing import Callable

from langgraph.graph import END, START, StateGraph

from graph.state import DigitalCloneState


def route_after_evaluation(state: DigitalCloneState) -> str:
    """Routing function called after the evaluator node.

    Reads the evaluation decision from state and returns the next node name.

    Args:
        state: Current pipeline state. Must contain 'evaluation' with a
               'decision' attribute of 'deliver' or 'fallback'.

    Returns:
        'deliver' if evaluation.decision == 'deliver', 'fallback' otherwise.
        Defaults to 'fallback' when evaluation is missing (safety net).
    """
    evaluation = state.get("evaluation")
    if evaluation is None:
        return "fallback"
    return evaluation.decision


def build_workflow(
    style_node: Callable,
    rag_node: Callable,
    evaluator_node: Callable,
    fallback_node: Callable,
    deliver_node: Callable,
) -> object:
    """Build and compile the Digital Clone LangGraph workflow.

    Args:
        style_node:     Node that injects the style profile.
        rag_node:       Node that retrieves chunks and generates a response.
        evaluator_node: Node that scores and makes a deliver/fallback decision.
        fallback_node:  Node that generates a FallbackResponse.
        deliver_node:   Node that promotes styled_response to final_response.

    Returns:
        A compiled LangGraph graph (has .invoke() method).
    """
    graph = StateGraph(DigitalCloneState)

    graph.add_node("style", style_node)
    graph.add_node("rag", rag_node)
    graph.add_node("evaluator", evaluator_node)
    graph.add_node("fallback", fallback_node)
    graph.add_node("deliver", deliver_node)

    graph.add_edge(START, "style")
    graph.add_edge("style", "rag")
    graph.add_edge("rag", "evaluator")
    graph.add_conditional_edges(
        "evaluator",
        route_after_evaluation,
        {"deliver": "deliver", "fallback": "fallback"},
    )
    graph.add_edge("deliver", END)
    graph.add_edge("fallback", END)

    return graph.compile()
