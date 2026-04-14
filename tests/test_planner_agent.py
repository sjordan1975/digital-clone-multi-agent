"""Tests for agents/planner_agent.py — PlannerAgent orchestration.

Tests verify:
  - PlannerAgent.run() returns state with timing['total_ms']
  - final_response is populated after run()
  - query_type is preserved in returned state
  - Fallback path: FallbackResponse reaches final_response when score is low
"""

from unittest.mock import MagicMock, patch

import pytest

from agents.planner_agent import PlannerAgent
from agents.query_classifier import QueryClassification
from models import FallbackResponse
from tests.conftest import (
    build_valid_evaluation_result,
    build_valid_fallback_response,
    build_valid_style_profile,
)


@pytest.fixture(autouse=True)
def mock_classifier():
    """Patch the classifier LLM call for all PlannerAgent unit tests.

    Unit tests use fully mocked agents and should not make real LLM calls.
    Defaulting to 'knowledge' routes all queries through the full pipeline,
    exercising the deliver/fallback paths controlled by the mocked evaluator.
    """
    with patch(
        "agents.query_classifier.call_llm",
        return_value=QueryClassification(intent="knowledge", reasoning="Unit test mock."),
    ):
        yield


def _make_planner(
    evaluation_override=None,
    fallback_return=None,
) -> PlannerAgent:
    """Build a PlannerAgent with all agents mocked.

    Args:
        evaluation_override: EvaluationResult to return from evaluate(). Defaults to deliver.
        fallback_return:      Value to return from fallback handle(). Defaults to None.
    """
    profile = build_valid_style_profile()

    style_agent = MagicMock()
    style_agent._profile = profile

    rag_agent = MagicMock()
    rag_agent.query.return_value = MagicMock(
        response="Gradient descent minimizes a loss function.",
        retrieved_chunks=[],
    )

    evaluator_agent = MagicMock()
    evaluator_agent.evaluate.return_value = (
        evaluation_override or build_valid_evaluation_result()
    )

    fallback_agent = MagicMock()
    fallback_agent.handle.return_value = fallback_return

    return PlannerAgent(style_agent, rag_agent, evaluator_agent, fallback_agent)


# ── timing ───────────────────────────────────────────────────────────────────

def test_run_returns_timing_dict():
    planner = _make_planner()
    state = planner.run("What is gradient descent?")
    assert "timing" in state
    assert isinstance(state["timing"], dict)


def test_run_timing_includes_total_ms():
    planner = _make_planner()
    state = planner.run("What is gradient descent?")
    assert "total_ms" in state["timing"]
    assert state["timing"]["total_ms"] > 0


# ── final_response ───────────────────────────────────────────────────────────

def test_run_sets_final_response():
    planner = _make_planner()
    state = planner.run("What is gradient descent?")
    assert "final_response" in state
    assert state["final_response"] is not None


def test_run_deliver_path_returns_string_response():
    """When evaluator delivers, final_response should be a string."""
    planner = _make_planner(evaluation_override=build_valid_evaluation_result(decision="deliver"))
    state = planner.run("What is ML?")
    assert isinstance(state["final_response"], str)


def test_run_fallback_path_returns_fallback_response():
    """When evaluator scores low, final_response should be a FallbackResponse."""
    fb = build_valid_fallback_response()
    planner = _make_planner(
        evaluation_override=build_valid_evaluation_result(decision="fallback", final_score=0.5),
        fallback_return=fb,
    )
    state = planner.run("I need to talk to someone")
    assert isinstance(state["final_response"], FallbackResponse)


# ── state fields ─────────────────────────────────────────────────────────────

def test_run_preserves_query_type():
    planner = _make_planner()
    state = planner.run("What is ML?", query_type="factual")
    assert state.get("query_type") == "factual"


def test_run_preserves_query():
    planner = _make_planner()
    state = planner.run("What is ML?")
    assert state.get("query") == "What is ML?"
