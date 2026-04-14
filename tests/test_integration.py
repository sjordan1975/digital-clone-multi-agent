"""Integration tests — full pipeline with mocked LLM calls.

These tests exercise the complete PlannerAgent.run() flow with real agent
implementations. Only the LLM API boundary is mocked, so these tests verify:

  - Real style feature extraction and profile building (ChatStyleAgent)
  - Real FAISS indexing and retrieval (RAGAgent with build_index())
  - Real evaluation scoring — style (cosine sim), confidence (algorithmic)
  - Real fallback trigger detection
  - LangGraph conditional routing (deliver vs fallback)

Fixture scope is module-level: the SentenceTransformer model and FAISS index
are loaded once per file, keeping the suite fast (~3-5s per test vs ~30s if
cold-starting each time).
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from agents.evaluator_agent import EvaluatorAgent
from agents.evaluator.groundedness_scorer import GroundednessJudgment
from agents.fallback_agent import FallbackAgent
from agents.fallback.summarizer import ContextSummary
from agents.planner_agent import PlannerAgent
from agents.query_classifier import QueryClassification
from agents.rag.generator import RAGResponse
from agents.rag.indexer import build_index
from agents.rag_agent import RAGAgent
from agents.style_agent import ChatStyleAgent
from models import EmailMessage, FallbackResponse, KnowledgeChunk
from tests.conftest import build_valid_knowledge_chunk


# ── Classifier mock (autouse) ─────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def mock_query_classifier():
    """Patch the classifier LLM call for all integration tests.

    All integration tests route queries through the full RAG + evaluation
    pipeline (intent='knowledge') so that mocked LLM outputs for RAG and
    groundedness scoring control the deliver/fallback outcome. This keeps
    the integration tests focused on pipeline scoring logic, not intent routing.
    """
    with patch(
        "agents.query_classifier.call_llm",
        return_value=QueryClassification(
            intent="knowledge", reasoning="Integration test mock."
        ),
    ):
        yield


# ── Data builders ─────────────────────────────────────────────────────────────

def _make_emails(n: int = 20) -> list[EmailMessage]:
    """Build n EmailMessage instances that mimic Allen's short business style."""
    templates = [
        "Please review the attached document and let me know your thoughts.",
        "I'll circle back with the team and follow up by end of week.",
        "Thanks for the update. The numbers look reasonable to me.",
        "Can we schedule a quick call to discuss the Q4 projections?",
        "I've reviewed the report. A few items need additional clarification.",
        "The pipeline is on track. Budget is approved and team is aligned.",
        "Appreciate the feedback. We'll incorporate it in the next revision.",
        "The system is back online. Thanks for your patience on this.",
        "I'm supportive of the proposal. Let's move forward with the plan.",
        "Legal has reviewed and signed off. We're cleared to proceed.",
    ]
    return [
        EmailMessage(
            sender="allen-p@enron.com",
            recipients=["colleague@enron.com"],
            subject=f"Re: Topic {i}",
            body=templates[i % len(templates)],
            timestamp=datetime(2001, 6, (i % 28) + 1, 9, 0, tzinfo=timezone.utc),
            folder="Sent Items",
        )
        for i in range(n)
    ]


def _make_chunks(n: int = 10) -> list[KnowledgeChunk]:
    """Build n KnowledgeChunk instances (placeholder embeddings, replaced by build_index)."""
    return [
        build_valid_knowledge_chunk(
            index=i,
            content=(
                f"Machine learning concept {i}: gradient descent, optimization, "
                "and neural network architectures minimize a loss function "
                "by iteratively adjusting model parameters in the direction "
                "of the negative gradient."
            ),
            source_topic="machine_learning",
            source_field="computer science",
        )
        for i in range(n)
    ]


# ── Module-scope fixture ──────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def pipeline() -> PlannerAgent:
    """Full PlannerAgent with real agents and a FAISS index from sample data.

    Builds once per module. The SentenceTransformer model is reused from its
    singleton cache (embeddings.py), so subsequent tests are fast.
    """
    emails = _make_emails(20)
    chunks = _make_chunks(10)

    style_agent = ChatStyleAgent("allen-p")
    style_agent.build_profile(emails)

    # Bypass HuggingFace download: build the index directly from sample chunks.
    rag_agent = RAGAgent()
    rag_agent._index, rag_agent._chunks = build_index(chunks)

    return PlannerAgent(
        style_agent,
        rag_agent,
        EvaluatorAgent(),
        FallbackAgent(employee_name="allen-p"),
    )


# ── LLM mock factories ────────────────────────────────────────────────────────

def _deliver_mocks():
    """Patch all LLM calls with high-quality outputs that should score > 0.75."""
    rag = patch(
        "agents.rag.generator.call_llm",
        return_value=RAGResponse(
            response=(
                "Gradient descent is an optimization algorithm that iteratively "
                "adjusts model parameters to minimize a loss function. At each "
                "step the gradient of the loss is computed and parameters are "
                "moved in the opposite direction by the learning rate."
            ),
            citations=["computer science: machine_learning"],
        ),
    )
    ground = patch(
        "agents.evaluator.groundedness_scorer.call_llm",
        return_value=GroundednessJudgment(
            score=0.85,
            reasoning="Response is well-grounded in retrieved context.",
        ),
    )
    summary = patch(
        "agents.fallback.summarizer.call_llm",
        return_value=ContextSummary(summary="User asked about gradient descent."),
    )
    return rag, ground, summary


def _fallback_mocks():
    """Patch all LLM calls with low-quality outputs that guarantee final score < 0.75."""
    rag = patch(
        "agents.rag.generator.call_llm",
        return_value=RAGResponse(
            response="I think maybe it could be something like that.",
            citations=[],
        ),
    )
    ground = patch(
        "agents.evaluator.groundedness_scorer.call_llm",
        return_value=GroundednessJudgment(
            score=0.10,
            reasoning="Response is not grounded in retrieved context.",
        ),
    )
    summary = patch(
        "agents.fallback.summarizer.call_llm",
        return_value=ContextSummary(summary="User asked a question; low-quality response generated."),
    )
    return rag, ground, summary


# ── Deliver path ──────────────────────────────────────────────────────────────

class TestDeliverPath:
    def test_returns_string_response(self, pipeline):
        rag_m, ground_m, sum_m = _deliver_mocks()
        with rag_m, ground_m, sum_m:
            state = pipeline.run("What is gradient descent?", query_type="factual")
        assert isinstance(state["final_response"], str)
        assert len(state["final_response"]) > 0

    def test_evaluation_decision_is_deliver(self, pipeline):
        rag_m, ground_m, sum_m = _deliver_mocks()
        with rag_m, ground_m, sum_m:
            state = pipeline.run("How does backpropagation work?", query_type="technical")
        assert state["evaluation"].decision == "deliver"

    def test_all_three_scores_are_in_range(self, pipeline):
        rag_m, ground_m, sum_m = _deliver_mocks()
        with rag_m, ground_m, sum_m:
            state = pipeline.run("What is a neural network?", query_type="factual")
        ev = state["evaluation"]
        assert 0.0 <= ev.style_score <= 1.0
        assert 0.0 <= ev.groundedness_score <= 1.0
        assert 0.0 <= ev.confidence_score <= 1.0

    def test_timing_recorded(self, pipeline):
        rag_m, ground_m, sum_m = _deliver_mocks()
        with rag_m, ground_m, sum_m:
            state = pipeline.run("What is ML?", query_type="factual")
        assert state["timing"]["total_ms"] > 0

    def test_query_type_preserved(self, pipeline):
        rag_m, ground_m, sum_m = _deliver_mocks()
        with rag_m, ground_m, sum_m:
            state = pipeline.run("What is optimization?", query_type="technical")
        assert state["query_type"] == "technical"

    def test_retrieved_chunks_populated(self, pipeline):
        """Real FAISS retrieval fills retrieved_chunks even for mocked LLM."""
        rag_m, ground_m, sum_m = _deliver_mocks()
        with rag_m, ground_m, sum_m:
            state = pipeline.run("Explain gradient descent", query_type="factual")
        chunks = state.get("retrieved_chunks", [])
        assert isinstance(chunks, list)
        assert len(chunks) > 0  # FAISS returns results from 10-chunk index


# ── Fallback path ─────────────────────────────────────────────────────────────

class TestFallbackPath:
    def test_low_score_returns_fallback_response(self, pipeline):
        rag_m, ground_m, sum_m = _fallback_mocks()
        with rag_m, ground_m, sum_m:
            state = pipeline.run("What is machine learning?", query_type="factual")
        assert isinstance(state["final_response"], FallbackResponse)

    def test_booking_query_triggers_user_request(self, pipeline):
        """Booking classifier intent short-circuits to user_request fallback, skipping RAG."""
        classifier_m = patch(
            "agents.query_classifier.call_llm",
            return_value=QueryClassification(intent="booking", reasoning="Scheduling request."),
        )
        sum_m = patch(
            "agents.fallback.summarizer.call_llm",
            return_value=ContextSummary(summary="User wants to schedule a call."),
        )
        with classifier_m, sum_m:
            state = pipeline.run(
                "Can we schedule a call to discuss this?",
                query_type="booking",
            )
        fb = state["final_response"]
        assert isinstance(fb, FallbackResponse)
        assert fb.trigger_reason == "user_request"

    def test_fallback_has_calendar_link(self, pipeline):
        rag_m, ground_m, sum_m = _fallback_mocks()
        with rag_m, ground_m, sum_m:
            state = pipeline.run("What is entropy?", query_type="technical")
        fb = state["final_response"]
        if isinstance(fb, FallbackResponse):
            assert fb.calendar_link.startswith("https://")

    def test_fallback_has_available_slots(self, pipeline):
        rag_m, ground_m, sum_m = _fallback_mocks()
        with rag_m, ground_m, sum_m:
            state = pipeline.run("Explain backprop", query_type="technical")
        fb = state["final_response"]
        if isinstance(fb, FallbackResponse):
            assert len(fb.available_slots) >= 2

    def test_fallback_has_context_summary(self, pipeline):
        rag_m, ground_m, sum_m = _fallback_mocks()
        with rag_m, ground_m, sum_m:
            state = pipeline.run("What is a loss function?", query_type="technical")
        fb = state["final_response"]
        if isinstance(fb, FallbackResponse):
            assert len(fb.context_summary) > 0


# ── Edge cases ────────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_empty_query_raises_value_error(self, pipeline):
        with pytest.raises(ValueError, match="empty"):
            pipeline.run("", query_type="factual")

    def test_whitespace_only_query_raises_value_error(self, pipeline):
        with pytest.raises(ValueError, match="empty"):
            pipeline.run("   ", query_type="factual")

    def test_off_topic_query_falls_back(self, pipeline):
        """Very low groundedness (0.05) guarantees final score < 0.75 → fallback."""
        rag_m = patch(
            "agents.rag.generator.call_llm",
            return_value=RAGResponse(
                response="I'm not sure about this topic.",
                citations=[],
            ),
        )
        ground_m = patch(
            "agents.evaluator.groundedness_scorer.call_llm",
            return_value=GroundednessJudgment(
                score=0.05,
                reasoning="Response is not grounded in context.",
            ),
        )
        sum_m = patch(
            "agents.fallback.summarizer.call_llm",
            return_value=ContextSummary(summary="Query on out-of-scope topic."),
        )
        with rag_m, ground_m, sum_m:
            state = pipeline.run("What is the recipe for croissants?", query_type="off_topic")
        assert isinstance(state["final_response"], FallbackResponse)

    def test_unbuilt_profile_routes_to_system_error_fallback(self):
        """Style profile not built → evaluator crashes → system_error fallback."""
        unbuilt_style = ChatStyleAgent("no-profile")
        # _profile is None — build_profile() never called

        rag_agent = MagicMock()
        rag_agent.query.return_value = MagicMock(
            response="Some response about machine learning.",
            retrieved_chunks=[],
        )

        planner = PlannerAgent(
            unbuilt_style,
            rag_agent,
            EvaluatorAgent(),
            FallbackAgent(),
        )

        # Only the summarizer is called — rag is mocked, groundedness returns
        # 0.0 early (empty chunks), style scoring crashes before groundedness.
        with patch(
            "agents.fallback.summarizer.call_llm",
            return_value=ContextSummary(summary="Profile not available."),
        ):
            state = planner.run("What is machine learning?")

        assert isinstance(state["final_response"], FallbackResponse)
        assert state["final_response"].trigger_reason == "system_error"
