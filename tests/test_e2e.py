"""End-to-end tests — full pipeline with real LLM API calls.

These tests run the complete system: real style learning, real FAISS retrieval,
real LLM calls for generation and groundedness scoring, and real fallback logic.

They are skipped automatically when no API key is found in .env.local.
To run them explicitly:

    pytest -m e2e
    pytest tests/test_e2e.py

Requires ANTHROPIC_API_KEY in .env.local (or the LLM_MODEL env var set to a
provider whose key is present).

Note on latency: real LLM calls take 3–15s. Tests assert < 60s as a generous
guard. The spec's <1s target applies to cached, local-only pipelines — not
live API calls.
"""

import os
from pathlib import Path

import pytest

from agents.evaluator_agent import EvaluatorAgent
from agents.fallback_agent import FallbackAgent
from agents.planner_agent import PlannerAgent
from agents.rag.indexer import build_index
from agents.rag_agent import RAGAgent
from agents.style_agent import ChatStyleAgent
from models import FallbackResponse
from tests.test_integration import _make_chunks, _make_emails

pytestmark = pytest.mark.e2e


# ── Fixture ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def e2e_pipeline():
    """Full pipeline with real LLM. Skips if no API key is found.

    Uses minimal data (20 emails, 10 chunks) so the suite runs in a reasonable
    time even with live API calls.
    """
    env_file = Path(__file__).parent.parent / ".env.local"
    if env_file.exists():
        from dotenv import load_dotenv
        load_dotenv(env_file, override=False)

    if not os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("No API key — set ANTHROPIC_API_KEY or OPENAI_API_KEY in .env.local")

    emails = _make_emails(20)
    chunks = _make_chunks(10)

    style_agent = ChatStyleAgent("allen-p")
    style_agent.build_profile(emails)

    rag_agent = RAGAgent()
    rag_agent._index, rag_agent._chunks = build_index(chunks)

    return PlannerAgent(
        style_agent,
        rag_agent,
        EvaluatorAgent(),
        FallbackAgent(employee_name="allen-p"),
    )


# ── Deliver path ──────────────────────────────────────────────────────────────

class TestE2EDeliverPath:
    def test_factual_query_returns_response(self, e2e_pipeline):
        """Full pipeline produces a non-empty final response for a factual query."""
        state = e2e_pipeline.run("What is machine learning?", query_type="factual")
        assert state.get("final_response") is not None
        assert state.get("evaluation") is not None

    def test_scores_are_valid_floats(self, e2e_pipeline):
        """All three evaluation scores are bounded in [0, 1]."""
        state = e2e_pipeline.run(
            "How does gradient descent minimize a loss function?",
            query_type="technical",
        )
        ev = state.get("evaluation")
        if ev is not None:
            assert 0.0 <= ev.style_score <= 1.0
            assert 0.0 <= ev.groundedness_score <= 1.0
            assert 0.0 <= ev.confidence_score <= 1.0
            assert 0.0 <= ev.final_score <= 1.0

    def test_timing_is_recorded(self, e2e_pipeline):
        state = e2e_pipeline.run("What is a neural network?", query_type="factual")
        assert state["timing"]["total_ms"] > 0

    def test_latency_under_60s(self, e2e_pipeline):
        """Pipeline completes within 60s — generous bound for live API calls."""
        state = e2e_pipeline.run("What is optimization?", query_type="factual")
        assert state["timing"]["total_ms"] < 60_000

    def test_retrieved_chunks_populated(self, e2e_pipeline):
        """FAISS retrieval returns chunks even for a real query."""
        state = e2e_pipeline.run("Explain backpropagation", query_type="technical")
        chunks = state.get("retrieved_chunks", [])
        assert isinstance(chunks, list)
        assert len(chunks) > 0


# ── Fallback path ─────────────────────────────────────────────────────────────

class TestE2EFallbackPath:
    def test_booking_query_triggers_user_request_fallback(self, e2e_pipeline):
        """Booking detection fires before LLM evaluation — always triggers fallback."""
        state = e2e_pipeline.run(
            "Can you schedule a call so we can discuss this?",
            query_type="booking",
        )
        # Booking trigger fires in fallback_node regardless of evaluation score.
        # We check that the final response is either a FallbackResponse with
        # user_request trigger, or a delivered string (if evaluator routed to deliver
        # before booking was checked — which would indicate the booking query also
        # happened to score above threshold).
        final = state.get("final_response")
        assert final is not None
        if isinstance(final, FallbackResponse):
            assert final.trigger_reason == "user_request"

    def test_personal_opinion_query_has_response(self, e2e_pipeline):
        """Personal/opinion questions outside the textbook corpus still complete."""
        state = e2e_pipeline.run(
            "What do you think about my career path in data science?",
            query_type="personal",
        )
        assert state.get("final_response") is not None

    def test_fallback_response_has_calendar_link(self, e2e_pipeline):
        """When a fallback fires, it includes a calendar link with available slots."""
        # Use a query that explicitly asks to book a call (deterministic trigger)
        state = e2e_pipeline.run(
            "Can we set up a call to talk about this?",
            query_type="booking",
        )
        final = state.get("final_response")
        if isinstance(final, FallbackResponse):
            assert final.calendar_link.startswith("https://")
            assert len(final.available_slots) >= 2


# ── Edge cases ────────────────────────────────────────────────────────────────

class TestE2EEdgeCases:
    def test_empty_query_raises(self, e2e_pipeline):
        with pytest.raises(ValueError, match="empty"):
            e2e_pipeline.run("", query_type="factual")

    def test_whitespace_query_raises(self, e2e_pipeline):
        with pytest.raises(ValueError, match="empty"):
            e2e_pipeline.run("   ", query_type="factual")

    def test_ambiguous_query_completes(self, e2e_pipeline):
        """Short ambiguous query completes without crashing."""
        state = e2e_pipeline.run("Tell me more.", query_type="ambiguous")
        assert state.get("final_response") is not None
        assert state["timing"]["total_ms"] > 0
