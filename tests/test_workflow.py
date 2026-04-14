"""Tests for graph/workflow.py — graph wiring and conditional routing.

Tests verify:
  - route_after_evaluation returns the correct branch string
  - build_workflow returns a compiled graph (has .invoke())
  - The compiled graph routes to deliver on 'deliver' decision
  - The compiled graph routes to fallback on 'fallback' decision
"""

import pytest

from tests.conftest import (
    build_valid_evaluation_result,
    build_valid_fallback_response,
    build_valid_knowledge_chunk,
    build_valid_style_profile,
)
import pytest

from graph.workflow import build_workflow, route_after_classification, route_after_evaluation


# ── route_after_classification ───────────────────────────────────────────────

def test_route_classification_booking_returns_fallback():
    assert route_after_classification({"query_intent": "booking"}) == "fallback"


@pytest.mark.parametrize("intent", ["knowledge", "personal", "off_topic", "unclear"])
def test_route_classification_non_booking_returns_style(intent: str):
    assert route_after_classification({"query_intent": intent}) == "style"


def test_route_classification_defaults_to_style_when_missing():
    """Safety net: no query_intent in state routes to style, not crash."""
    assert route_after_classification({"query": "test"}) == "style"


def test_route_classification_defaults_to_style_when_none():
    assert route_after_classification({"query_intent": None}) == "style"


# ── route_after_evaluation ───────────────────────────────────────────────────

def test_route_returns_deliver():
    evaluation = build_valid_evaluation_result(decision="deliver")
    assert route_after_evaluation({"evaluation": evaluation}) == "deliver"


def test_route_returns_fallback():
    evaluation = build_valid_evaluation_result(decision="fallback", final_score=0.5)
    assert route_after_evaluation({"evaluation": evaluation}) == "fallback"


def test_route_defaults_to_fallback_when_evaluation_missing():
    """Safety net: no evaluation in state should route to fallback, not crash."""
    assert route_after_evaluation({"query": "test"}) == "fallback"


# ── build_workflow ───────────────────────────────────────────────────────────

def test_build_workflow_returns_invocable_graph():
    graph = build_workflow(
        classifier_node=lambda s: {"query_intent": "knowledge"},
        style_node=lambda s: {},
        rag_node=lambda s: {},
        evaluator_node=lambda s: {},
        fallback_node=lambda s: {},
        deliver_node=lambda s: {},
    )
    assert hasattr(graph, "invoke")


def test_compiled_graph_deliver_path():
    """End-to-end: evaluation decision 'deliver' reaches deliver_node."""
    profile = build_valid_style_profile()
    chunk = build_valid_knowledge_chunk(0)
    evaluation = build_valid_evaluation_result(decision="deliver")

    def style_node(s):
        return {"style_profile": profile}

    def rag_node(s):
        return {
            "retrieved_chunks": [(chunk, 0.8)],
            "raw_response": "answer",
            "styled_response": "answer",
        }

    def evaluator_node(s):
        return {"evaluation": evaluation}

    def deliver_node(s):
        return {"final_response": s.get("styled_response", "")}

    def fallback_node(s):
        return {"final_response": "SHOULD NOT REACH"}

    graph = build_workflow(
        lambda s: {"query_intent": "knowledge"}, style_node, rag_node,
        evaluator_node, fallback_node, deliver_node,
    )
    result = graph.invoke({"query": "test", "query_type": "general"})

    assert result["final_response"] == "answer"


def test_compiled_graph_fallback_path():
    """End-to-end: evaluation decision 'fallback' reaches fallback_node."""
    profile = build_valid_style_profile()
    chunk = build_valid_knowledge_chunk(0)
    evaluation = build_valid_evaluation_result(decision="fallback", final_score=0.5)
    fb = build_valid_fallback_response()

    def style_node(s):
        return {"style_profile": profile}

    def rag_node(s):
        return {
            "retrieved_chunks": [(chunk, 0.8)],
            "raw_response": "partial",
            "styled_response": "partial",
        }

    def evaluator_node(s):
        return {"evaluation": evaluation}

    def deliver_node(s):
        return {"final_response": "SHOULD NOT REACH"}

    def fallback_node(s):
        return {"final_response": fb}

    graph = build_workflow(
        lambda s: {"query_intent": "knowledge"}, style_node, rag_node,
        evaluator_node, fallback_node, deliver_node,
    )
    result = graph.invoke({"query": "test", "query_type": "general"})

    assert result["final_response"] is fb


def test_compiled_graph_booking_short_circuits_to_fallback():
    """Booking intent from classifier skips RAG/evaluator and goes directly to fallback."""
    fb = build_valid_fallback_response()

    def style_node(s):
        return {}

    def rag_node(s):
        return {"final_response": "SHOULD NOT REACH VIA RAG"}

    def evaluator_node(s):
        return {"evaluation": None}

    def deliver_node(s):
        return {"final_response": "SHOULD NOT REACH"}

    def fallback_node(s):
        return {"final_response": fb}

    graph = build_workflow(
        lambda s: {"query_intent": "booking"}, style_node, rag_node,
        evaluator_node, fallback_node, deliver_node,
    )
    result = graph.invoke({"query": "Can we schedule a call?", "query_type": "booking"})

    assert result["final_response"] is fb
