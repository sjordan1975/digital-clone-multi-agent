"""Tests for LangGraph state definition.

TDD=Yes: State shape is deterministic.
Tests verify field existence, types, and LangGraph compatibility.
"""

from typing import get_type_hints

import pytest


class TestDigitalCloneStateShape:
    """Tests for DigitalCloneState field definition."""

    def test_state_importable(self):
        """DigitalCloneState is importable from graph.state."""
        from graph.state import DigitalCloneState
        assert DigitalCloneState is not None

    def test_state_is_typed_dict(self):
        """DigitalCloneState is a TypedDict (dict subclass with __annotations__)."""
        from graph.state import DigitalCloneState
        assert hasattr(DigitalCloneState, "__annotations__")
        assert issubclass(DigitalCloneState, dict)

    def test_state_has_all_pipeline_fields(self):
        """State has all 10 required pipeline fields."""
        from graph.state import DigitalCloneState

        expected_fields = {
            "query",
            "query_type",
            "query_intent",
            "style_profile",
            "retrieved_chunks",
            "raw_response",
            "styled_response",
            "evaluation",
            "final_response",
            "timing",
            "error",
        }

        annotations = DigitalCloneState.__annotations__
        for field in expected_fields:
            assert field in annotations, f"Missing field: {field}"

    def test_state_has_exactly_eleven_fields(self):
        """State has exactly 11 fields — no undocumented additions."""
        from graph.state import DigitalCloneState
        assert len(DigitalCloneState.__annotations__) == 11


class TestDigitalCloneStateUsage:
    """Tests for DigitalCloneState as a usable dict."""

    def test_state_usable_as_dict(self):
        """A minimal state dict can be created with only entry fields."""
        from graph.state import DigitalCloneState

        state: DigitalCloneState = {
            "query": "What is machine learning?",
            "query_type": "general",
        }

        assert state["query"] == "What is machine learning?"
        assert state["query_type"] == "general"

    def test_state_optional_fields_accept_none(self):
        """Optional fields (style_profile, evaluation, final_response, error) accept None."""
        from graph.state import DigitalCloneState

        state: DigitalCloneState = {
            "query": "test",
            "query_type": "general",
            "style_profile": None,
            "evaluation": None,
            "final_response": None,
            "error": None,
        }

        assert state["style_profile"] is None
        assert state["evaluation"] is None
        assert state["final_response"] is None
        assert state["error"] is None

    def test_timing_field_is_dict_type(self):
        """Timing field is annotated as dict[str, float] for latency tracking."""
        from graph.state import DigitalCloneState

        hints = get_type_hints(DigitalCloneState)
        timing_hint = hints["timing"]

        # dict[str, float] has __origin__ == dict
        origin = getattr(timing_hint, "__origin__", None)
        assert origin is dict, f"Expected dict origin, got {origin}"

    def test_state_accepts_full_pipeline_data(self):
        """A fully-populated state dict can be created."""
        from datetime import datetime
        from graph.state import DigitalCloneState
        from models import StyleProfile, EvaluationResult

        style_profile = StyleProfile(
            employee_name="Test Employee",
            style_features={
                "avg_sentence_length": 15.0,
                "vocabulary_richness": 0.7,
                "formality_score": 0.6,
                "punctuation_density": 0.05,
                "capitalization_rate": 0.1,
                "response_length_mean": 200.0,
                "question_frequency": 0.1,
                "exclamation_frequency": 0.05,
                "greeting_frequency": 0.3,
                "closing_frequency": 0.3,
                "technical_term_density": 0.2,
            },
            style_embedding=[0.0] * 384,
            last_updated=datetime.now(),
        )
        evaluation = EvaluationResult(
            style_score=0.85,
            groundedness_score=0.72,
            confidence_score=0.90,
            final_score=0.81,
            decision="deliver",
        )

        state: DigitalCloneState = {
            "query": "Explain neural networks",
            "query_type": "technical",
            "style_profile": style_profile,
            "retrieved_chunks": [],
            "raw_response": "Neural networks are...",
            "styled_response": "Per my last email, neural networks are...",
            "evaluation": evaluation,
            "final_response": "Per my last email, neural networks are...",
            "timing": {"style_agent": 0.12, "rag_agent": 0.45},
            "error": None,
        }

        assert state["query"] == "Explain neural networks"
        assert state["evaluation"].final_score == 0.81
        assert state["timing"]["rag_agent"] == 0.45


class TestLangGraphCompatibility:
    """Tests for LangGraph StateGraph integration."""

    def test_state_compatible_with_langgraph_state_graph(self):
        """StateGraph accepts DigitalCloneState as its schema."""
        from langgraph.graph import StateGraph
        from graph.state import DigitalCloneState

        # Will raise if the TypedDict is not a valid LangGraph state schema
        graph = StateGraph(DigitalCloneState)
        assert graph is not None
