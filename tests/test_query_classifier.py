"""Tests for agents/query_classifier.py — LLM-based query intent classifier.

Tests verify:
  - QueryClassification model accepts all five valid intents and rejects others
  - classify_query returns a QueryClassification with the expected structure
  - The LLM is called with the user's query as the user message
  - All five intent paths are reachable
"""

from unittest.mock import patch

import pytest

from agents.query_classifier import QueryClassification, classify_query


# ── QueryClassification model ─────────────────────────────────────────────────

@pytest.mark.parametrize("intent", ["knowledge", "booking", "personal", "off_topic", "unclear"])
def test_query_classification_accepts_all_intents(intent: str):
    """QueryClassification accepts each of the five valid intent values."""
    qc = QueryClassification(intent=intent, reasoning="Test reasoning.")
    assert qc.intent == intent
    assert qc.reasoning == "Test reasoning."


def test_query_classification_rejects_invalid_intent():
    """QueryClassification raises when given an intent outside the allowed set."""
    with pytest.raises(Exception):
        QueryClassification(intent="schedule_call", reasoning="Test.")


def test_query_classification_requires_reasoning():
    """reasoning field is required and cannot be omitted."""
    with pytest.raises(Exception):
        QueryClassification(intent="knowledge")  # type: ignore[call-arg]


# ── classify_query ────────────────────────────────────────────────────────────

def test_classify_query_returns_classification():
    """classify_query returns a QueryClassification when the LLM responds correctly."""
    mock_result = QueryClassification(
        intent="knowledge",
        reasoning="This is a factual question about machine learning.",
    )
    with patch("agents.query_classifier.call_llm", return_value=mock_result):
        result = classify_query("What is machine learning?")

    assert isinstance(result, QueryClassification)
    assert result.intent == "knowledge"
    assert len(result.reasoning) > 0


def test_classify_query_sends_user_query_as_user_message():
    """classify_query sends the query string as the content of the 'user' message."""
    mock_result = QueryClassification(intent="booking", reasoning="User wants to schedule.")
    with patch("agents.query_classifier.call_llm", return_value=mock_result) as mock_call:
        classify_query("Can we set up a call?")

    messages = mock_call.call_args[1]["messages"]
    user_msg = next(m for m in messages if m["role"] == "user")
    assert user_msg["content"] == "Can we set up a call?"


def test_classify_query_includes_system_prompt():
    """classify_query sends a system message before the user message."""
    mock_result = QueryClassification(intent="knowledge", reasoning="Test.")
    with patch("agents.query_classifier.call_llm", return_value=mock_result) as mock_call:
        classify_query("What is optimization?")

    messages = mock_call.call_args[1]["messages"]
    roles = [m["role"] for m in messages]
    assert "system" in roles


def test_classify_query_passes_response_model():
    """classify_query requests structured output via the response_model kwarg."""
    mock_result = QueryClassification(intent="unclear", reasoning="Ambiguous.")
    with patch("agents.query_classifier.call_llm", return_value=mock_result) as mock_call:
        classify_query("Tell me more.")

    assert mock_call.call_args[1]["response_model"] is QueryClassification


@pytest.mark.parametrize("intent,query", [
    ("knowledge",  "What is gradient descent?"),
    ("booking",    "Can we schedule a call?"),
    ("personal",   "What do you think of my career?"),
    ("off_topic",  "What's the weather today?"),
    ("unclear",    "Tell me more."),
])
def test_classify_query_returns_each_intent(intent: str, query: str):
    """classify_query correctly surfaces each of the five intent types from the LLM."""
    mock_result = QueryClassification(intent=intent, reasoning="Mocked classification.")
    with patch("agents.query_classifier.call_llm", return_value=mock_result):
        result = classify_query(query)
    assert result.intent == intent
