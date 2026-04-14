"""Tests for agents/fallback_agent.py — FallbackAgent.

TDD=Partial: summarizer uses LLM (mocked); trigger and calendar are deterministic.

FallbackAgent contract:
  - handle() returns None when no trigger condition is met
  - handle() returns FallbackResponse when a trigger fires
  - FallbackResponse fields: trigger_reason, context_summary, calendar_link, available_slots
  - calendar_link contains the employee name
  - available_slots is a non-empty list
  - Default employee_name is 'allen-p'
  - Default threshold is 0.75
"""

import pytest
from unittest.mock import patch

from tests.conftest import build_valid_fallback_response


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestFallbackAgentInterface:
    """FallbackAgent is importable with correct structure."""

    def test_class_importable(self):
        from agents.fallback_agent import FallbackAgent
        assert callable(FallbackAgent)

    def test_has_handle_method(self):
        from agents.fallback_agent import FallbackAgent
        assert hasattr(FallbackAgent, "handle")

    def test_default_employee_name(self):
        from agents.fallback_agent import FallbackAgent
        with patch("agents.fallback_agent.summarize_context", return_value="Summary."):
            agent = FallbackAgent()
        assert agent.employee_name == "allen-p"

    def test_default_threshold(self):
        from agents.fallback_agent import FallbackAgent
        with patch("agents.fallback_agent.summarize_context", return_value="Summary."):
            agent = FallbackAgent()
        assert agent.threshold == 0.75

    def test_custom_employee_and_threshold(self):
        from agents.fallback_agent import FallbackAgent
        with patch("agents.fallback_agent.summarize_context", return_value="Summary."):
            agent = FallbackAgent(employee_name="kay-mann", threshold=0.6)
        assert agent.employee_name == "kay-mann"
        assert agent.threshold == 0.6


# ──────────────────────────────────────────────
# No fallback
# ──────────────────────────────────────────────

class TestNoFallback:
    """handle() returns None when no trigger fires."""

    def test_high_score_returns_none(self):
        from agents.fallback_agent import FallbackAgent
        with patch("agents.fallback_agent.summarize_context", return_value="Summary."):
            agent = FallbackAgent()
        result = agent.handle("What is gradient descent?", final_score=0.9)
        assert result is None

    def test_at_threshold_returns_none(self):
        from agents.fallback_agent import FallbackAgent
        with patch("agents.fallback_agent.summarize_context", return_value="Summary."):
            agent = FallbackAgent()
        result = agent.handle("What is gradient descent?", final_score=0.75)
        assert result is None


# ──────────────────────────────────────────────
# Returns FallbackResponse
# ──────────────────────────────────────────────

class TestReturnType:
    """handle() returns a valid FallbackResponse when triggered."""

    def _agent(self, **kwargs):
        from agents.fallback_agent import FallbackAgent
        with patch("agents.fallback_agent.summarize_context", return_value="Summary."):
            return FallbackAgent(**kwargs)

    def test_returns_fallback_response_on_low_score(self):
        from agents.fallback_agent import FallbackAgent
        from models import FallbackResponse
        with patch("agents.fallback_agent.summarize_context", return_value="Summary."):
            agent = FallbackAgent()
        result = agent.handle("query", final_score=0.3)
        assert isinstance(result, FallbackResponse)

    def test_all_fields_present(self):
        from agents.fallback_agent import FallbackAgent
        with patch("agents.fallback_agent.summarize_context", return_value="Context summary."):
            agent = FallbackAgent()
            result = agent.handle("query", final_score=0.3)
        assert result.trigger_reason is not None
        assert result.context_summary is not None
        assert result.calendar_link is not None
        assert result.available_slots is not None

    def test_calendar_link_contains_employee_name(self):
        from agents.fallback_agent import FallbackAgent
        with patch("agents.fallback_agent.summarize_context", return_value="Summary."):
            agent = FallbackAgent(employee_name="allen-p")
            result = agent.handle("query", final_score=0.3)
        assert "allen-p" in result.calendar_link

    def test_available_slots_non_empty(self):
        from agents.fallback_agent import FallbackAgent
        with patch("agents.fallback_agent.summarize_context", return_value="Summary."):
            agent = FallbackAgent()
            result = agent.handle("query", final_score=0.3)
        assert len(result.available_slots) > 0

    def test_context_summary_reflects_query(self):
        from agents.fallback_agent import FallbackAgent
        with patch("agents.fallback_agent.summarize_context", return_value="User asked about TCP/IP."):
            agent = FallbackAgent()
            result = agent.handle("What is TCP/IP?", final_score=0.3)
        assert result.context_summary == "User asked about TCP/IP."


# ──────────────────────────────────────────────
# Trigger reason propagation
# ──────────────────────────────────────────────

class TestTriggerReasonPropagation:
    """trigger_reason in FallbackResponse matches the detected condition."""

    def test_low_score_sets_low_confidence(self):
        from agents.fallback_agent import FallbackAgent
        with patch("agents.fallback_agent.summarize_context", return_value="Summary."):
            agent = FallbackAgent()
            result = agent.handle("query", final_score=0.3)
        assert result.trigger_reason == "low_confidence"

    def test_user_request_sets_user_request(self):
        from agents.fallback_agent import FallbackAgent
        with patch("agents.fallback_agent.summarize_context", return_value="Summary."):
            agent = FallbackAgent()
            result = agent.handle("Can I schedule a call?", query_intent="booking")
        assert result.trigger_reason == "user_request"

    def test_error_sets_system_error(self):
        from agents.fallback_agent import FallbackAgent
        with patch("agents.fallback_agent.summarize_context", return_value="Summary."):
            agent = FallbackAgent()
            result = agent.handle("query", error=RuntimeError("pipeline failed"))
        assert result.trigger_reason == "system_error"
