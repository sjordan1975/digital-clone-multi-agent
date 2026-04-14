"""LangGraph node factory functions for the Digital Clone pipeline.

Each factory accepts a pre-built agent and returns a node function suitable
for registration with StateGraph. Node functions read from DigitalCloneState
and return a partial state dict with only the fields they update.

Node flow:
  style_node → classifier_node → [route_after_classification]
                                   ├── fallback_node (booking)
                                   └── rag_node → evaluator_node → [route] → deliver_node | fallback_node

Error handling: any uncaught exception in a node sets the 'error' field in
the returned state dict rather than crashing the graph. The classifier_node
is an exception — its failures are non-fatal and default to 'knowledge'.
"""

from typing import Callable

from graph.state import DigitalCloneState


def make_classifier_node() -> Callable[[DigitalCloneState], dict]:
    """Return a node function that classifies query intent using an LLM.

    Imports classify_query lazily to keep top-level imports free of LLM
    initialization side-effects. Classifier failures are non-fatal: the node
    defaults to 'knowledge' so the full pipeline continues rather than blocking.

    Returns:
        A node function: state -> {'query_intent': str}
    """
    from agents.query_classifier import classify_query

    def classifier_node(state: DigitalCloneState) -> dict:
        try:
            query = state.get("query", "")
            classification = classify_query(query)
            return {"query_intent": classification.intent}
        except Exception:
            # Non-fatal: fall through to the full RAG + evaluation pipeline.
            return {"query_intent": "knowledge"}

    return classifier_node


def make_style_node(agent: object) -> Callable[[DigitalCloneState], dict]:
    """Return a node function that injects the pre-built style profile into state.

    Args:
        agent: A ChatStyleAgent with a built ._profile attribute.

    Returns:
        A node function: state -> {'style_profile': StyleProfile}
    """
    def style_node(state: DigitalCloneState) -> dict:
        try:
            if agent._profile is None:
                raise RuntimeError(
                    "Style profile not built. Call build_profile() on the "
                    "ChatStyleAgent before running the pipeline."
                )
            return {"style_profile": agent._profile}
        except Exception as exc:
            return {"error": str(exc)}

    return style_node


def make_rag_node(agent: object) -> Callable[[DigitalCloneState], dict]:
    """Return a node function that retrieves chunks, generates a raw response,
    and rewrites it to match the employee's communication style.

    The style profile is read from state (populated by style_node earlier in
    the graph). If no profile is available the raw response is used as-is so
    the rest of the pipeline can still run.

    Args:
        agent: A RAGAgent with a built FAISS index.

    Returns:
        A node function: state -> {'retrieved_chunks': ..., 'raw_response': ..., 'styled_response': ...}
    """
    from agents.rag.style_rewriter import rewrite_response

    def rag_node(state: DigitalCloneState) -> dict:
        try:
            query = state.get("query", "")
            profile = state.get("style_profile")
            result = agent.query(query)
            raw_response = result.response

            styled_response = (
                rewrite_response(raw_response, profile)
                if profile is not None
                else raw_response
            )

            return {
                "retrieved_chunks": result.retrieved_chunks,
                "raw_response": raw_response,
                "styled_response": styled_response,
            }
        except Exception as exc:
            return {"error": str(exc)}

    return rag_node


def make_evaluator_node(agent: object) -> Callable[[DigitalCloneState], dict]:
    """Return a node function that evaluates the styled response.

    Args:
        agent: An EvaluatorAgent.

    Returns:
        A node function: state -> {'evaluation': EvaluationResult}
    """
    def evaluator_node(state: DigitalCloneState) -> dict:
        try:
            response = state.get("styled_response", "")
            profile = state.get("style_profile")
            chunks_and_scores = state.get("retrieved_chunks", [])
            evaluation = agent.evaluate(response, profile, chunks_and_scores)
            return {"evaluation": evaluation}
        except Exception as exc:
            return {"error": str(exc)}

    return evaluator_node


def make_fallback_node(agent: object) -> Callable[[DigitalCloneState], dict]:
    """Return a node function that generates a FallbackResponse.

    Reads final_score from state['evaluation'] and passes it to agent.handle()
    so the fallback agent can include it in the context summary.

    Args:
        agent: A FallbackAgent.

    Returns:
        A node function: state -> {'final_response': FallbackResponse}
    """
    def fallback_node(state: DigitalCloneState) -> dict:
        try:
            query = state.get("query", "")
            evaluation = state.get("evaluation")
            final_score = evaluation.final_score if evaluation is not None else None
            response = state.get("styled_response")
            # Propagate any pipeline error so detect_trigger can fire system_error.
            pipeline_error_msg = state.get("error")
            pipeline_error = RuntimeError(pipeline_error_msg) if pipeline_error_msg else None
            # Pass classifier intent so detect_trigger uses state as source of
            # truth for user_request, not phrase matching.
            query_intent = state.get("query_intent")
            fallback = agent.handle(
                query,
                final_score=final_score,
                error=pipeline_error,
                response=response,
                query_intent=query_intent,
            )
            return {"final_response": fallback}
        except Exception as exc:
            return {"error": str(exc)}

    return fallback_node


def deliver_node(state: DigitalCloneState) -> dict:
    """Deliver path: promote styled_response to final_response.

    Args:
        state: Current pipeline state.

    Returns:
        {'final_response': state['styled_response']}
    """
    return {"final_response": state.get("styled_response", "")}
