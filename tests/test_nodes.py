"""Tests for graph/nodes.py — LangGraph node factory functions.

Tests verify:
  - Each factory returns a callable
  - Node callables return the correct state fields
  - Error handling: uncaught agent exceptions set the 'error' field
  - deliver_node promotes styled_response to final_response
"""

from unittest.mock import MagicMock

import pytest

from tests.conftest import (
    build_valid_evaluation_result,
    build_valid_fallback_response,
    build_valid_knowledge_chunk,
    build_valid_style_profile,
)
from graph.nodes import (
    deliver_node,
    make_classifier_node,
    make_evaluator_node,
    make_fallback_node,
    make_rag_node,
    make_style_node,
)
from unittest.mock import patch

from models import FallbackResponse
from agents.query_classifier import QueryClassification


# ── make_classifier_node ─────────────────────────────────────────────────────

def test_make_classifier_node_returns_callable():
    node = make_classifier_node()
    assert callable(node)


def test_classifier_node_returns_query_intent():
    mock_result = QueryClassification(intent="knowledge", reasoning="Factual question.")
    with patch("agents.query_classifier.call_llm", return_value=mock_result):
        node = make_classifier_node()
        result = node({"query": "What is gradient descent?"})
    assert result == {"query_intent": "knowledge"}


def test_classifier_node_returns_booking_intent():
    mock_result = QueryClassification(intent="booking", reasoning="User wants to meet.")
    with patch("agents.query_classifier.call_llm", return_value=mock_result):
        node = make_classifier_node()
        result = node({"query": "Can we schedule a call?"})
    assert result == {"query_intent": "booking"}


def test_classifier_node_defaults_to_knowledge_on_failure():
    """Classifier errors are non-fatal — defaults to 'knowledge' so pipeline continues."""
    with patch("agents.query_classifier.call_llm", side_effect=RuntimeError("API down")):
        node = make_classifier_node()
        result = node({"query": "What is ML?"})
    assert result == {"query_intent": "knowledge"}


# ── make_style_node ──────────────────────────────────────────────────────────

def test_make_style_node_returns_callable():
    node = make_style_node(MagicMock())
    assert callable(node)


def test_style_node_returns_style_profile():
    profile = build_valid_style_profile()
    agent = MagicMock()
    agent._profile = profile

    node = make_style_node(agent)
    result = node({"query": "test", "query_type": "general"})

    assert "style_profile" in result
    assert result["style_profile"] == profile


def test_style_node_sets_error_on_exception():
    agent = MagicMock()
    type(agent)._profile = property(
        lambda self: (_ for _ in ()).throw(RuntimeError("profile not built"))
    )

    node = make_style_node(agent)
    result = node({"query": "test"})

    assert "error" in result
    assert "profile not built" in result["error"]


# ── make_rag_node ────────────────────────────────────────────────────────────

def test_make_rag_node_returns_callable():
    node = make_rag_node(MagicMock())
    assert callable(node)


def test_rag_node_returns_response_fields():
    chunk = build_valid_knowledge_chunk(0)
    agent = MagicMock()
    agent.query.return_value = MagicMock(
        response="Gradient descent minimizes a loss function.",
        retrieved_chunks=[(chunk, 0.85)],
    )

    node = make_rag_node(agent)
    result = node({"query": "What is gradient descent?", "query_type": "factual"})

    assert result["raw_response"] == "Gradient descent minimizes a loss function."
    assert result["retrieved_chunks"] == [(chunk, 0.85)]
    assert "styled_response" in result


def test_rag_node_uses_rewriter_when_profile_present():
    """When style_profile is in state, rewrite_response is called and its output used."""
    agent = MagicMock()
    agent.query.return_value = MagicMock(response="Raw answer.", retrieved_chunks=[])
    profile = build_valid_style_profile()

    node = make_rag_node(agent)
    with patch("agents.rag.style_rewriter.call_llm") as mock_llm:
        from agents.rag.style_rewriter import StyledResponse
        mock_llm.return_value = StyledResponse(response="Styled answer.")
        result = node({"query": "test", "style_profile": profile})

    assert result["raw_response"] == "Raw answer."
    assert result["styled_response"] == "Styled answer."
    mock_llm.assert_called_once()


def test_rag_node_falls_back_to_raw_when_no_profile():
    """When style_profile is absent from state, styled_response equals raw_response."""
    agent = MagicMock()
    agent.query.return_value = MagicMock(response="Answer.", retrieved_chunks=[])

    node = make_rag_node(agent)
    result = node({"query": "test"})

    assert result["styled_response"] == result["raw_response"]


def test_rag_node_sets_error_on_exception():
    agent = MagicMock()
    agent.query.side_effect = RuntimeError("index not built")

    node = make_rag_node(agent)
    result = node({"query": "test"})

    assert "error" in result
    assert "index not built" in result["error"]


# ── make_evaluator_node ──────────────────────────────────────────────────────

def test_make_evaluator_node_returns_callable():
    node = make_evaluator_node(MagicMock())
    assert callable(node)


def test_evaluator_node_returns_evaluation():
    evaluation = build_valid_evaluation_result()
    agent = MagicMock()
    agent.evaluate.return_value = evaluation

    profile = build_valid_style_profile()
    chunk = build_valid_knowledge_chunk(0)
    state = {
        "query": "test",
        "style_profile": profile,
        "styled_response": "A response about ML.",
        "retrieved_chunks": [(chunk, 0.8)],
    }

    node = make_evaluator_node(agent)
    result = node(state)

    assert "evaluation" in result
    assert result["evaluation"] == evaluation


def test_evaluator_node_passes_correct_args():
    """Node passes styled_response, style_profile, and retrieved_chunks to evaluate()."""
    agent = MagicMock()
    agent.evaluate.return_value = build_valid_evaluation_result()

    profile = build_valid_style_profile()
    chunk = build_valid_knowledge_chunk(0)
    chunks_and_scores = [(chunk, 0.8)]
    state = {
        "style_profile": profile,
        "styled_response": "My answer.",
        "retrieved_chunks": chunks_and_scores,
    }

    make_evaluator_node(agent)(state)

    agent.evaluate.assert_called_once_with("My answer.", profile, chunks_and_scores)


def test_evaluator_node_sets_error_on_exception():
    agent = MagicMock()
    agent.evaluate.side_effect = RuntimeError("eval failed")

    node = make_evaluator_node(agent)
    result = node({"styled_response": "", "retrieved_chunks": [], "style_profile": None})

    assert "error" in result


# ── make_fallback_node ───────────────────────────────────────────────────────

def test_make_fallback_node_returns_callable():
    node = make_fallback_node(MagicMock())
    assert callable(node)


def test_fallback_node_returns_final_response():
    fb = build_valid_fallback_response()
    agent = MagicMock()
    agent.handle.return_value = fb

    evaluation = build_valid_evaluation_result(decision="fallback", final_score=0.5)
    state = {
        "query": "What is ML?",
        "evaluation": evaluation,
        "styled_response": "A partial response.",
    }

    node = make_fallback_node(agent)
    result = node(state)

    assert "final_response" in result
    assert isinstance(result["final_response"], FallbackResponse)


def test_fallback_node_passes_final_score_and_response():
    """Node forwards final_score from evaluation and styled_response to agent.handle()."""
    agent = MagicMock()
    agent.handle.return_value = build_valid_fallback_response()

    evaluation = build_valid_evaluation_result(final_score=0.5, decision="fallback")
    state = {"query": "help me", "evaluation": evaluation, "styled_response": "resp"}

    make_fallback_node(agent)(state)

    agent.handle.assert_called_once_with("help me", final_score=0.5, error=None, response="resp", query_intent=None)


def test_fallback_node_handles_missing_evaluation():
    """Node handles state where evaluation is absent (uses None as final_score)."""
    agent = MagicMock()
    agent.handle.return_value = build_valid_fallback_response()

    state = {"query": "book a call", "styled_response": None}

    make_fallback_node(agent)(state)

    agent.handle.assert_called_once_with("book a call", final_score=None, error=None, response=None, query_intent=None)


def test_fallback_node_sets_error_on_exception():
    agent = MagicMock()
    agent.handle.side_effect = RuntimeError("fallback failed")

    node = make_fallback_node(agent)
    result = node({"query": "test", "evaluation": None, "styled_response": None})

    assert "error" in result


# ── deliver_node ─────────────────────────────────────────────────────────────

def test_deliver_node_promotes_styled_response():
    state = {"query": "test", "styled_response": "Here is my answer."}
    result = deliver_node(state)
    assert result == {"final_response": "Here is my answer."}


def test_deliver_node_defaults_to_empty_string_when_missing():
    state = {"query": "test"}
    result = deliver_node(state)
    assert result == {"final_response": ""}
