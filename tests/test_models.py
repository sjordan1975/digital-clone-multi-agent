"""Tests for Pydantic data models.

TDD approach: these tests define the contract before implementation.
Models are from _instructions.md lines 308-318.
"""

from datetime import datetime

import numpy as np
import pytest
from pydantic import ValidationError


# =============================================================================
# StyleProfile Tests
# =============================================================================

class TestStyleProfile:
    """StyleProfile: learned communication patterns for an employee."""

    def test_valid_construction(self):
        """StyleProfile accepts valid data with all required fields."""
        from agents.style.embedder import embed_style_features
        from models import StyleProfile

        features = {
            "avg_message_length": 85.3,
            "greeting_patterns": 0.4,
            "punctuation_patterns": 0.3,
            "capitalization_ratio": 0.05,
            "question_frequency": 1.2,
            "vocabulary_richness": 0.65,
            "common_phrases": 0.1,
            "reasoning_patterns": 0.2,
            "sentiment_distribution": 0.4,
            "formality_level": 0.72,
            "technical_terminology": 0.15,
        }
        profile = StyleProfile(
            employee_name="kay.mann",
            style_features=features,
            style_embedding=embed_style_features(features),
            last_updated=datetime.now(),
        )
        assert profile.employee_name == "kay.mann"
        assert len(profile.style_features) >= 11

    def test_style_features_minimum_count(self):
        """StyleProfile requires at least 11 style features."""
        from agents.style.embedder import embed_style_features
        from models import StyleProfile

        with pytest.raises(ValidationError) as exc_info:
            StyleProfile(
                employee_name="test",
                style_features={"only_one": 1.0},  # Too few
                style_embedding=embed_style_features({"only_one": 1.0}),
                last_updated=datetime.now(),
            )
        assert "style_features" in str(exc_info.value).lower()

    def test_embedding_dimension(self):
        """StyleProfile embedding is an L2-normalized style feature vector."""
        from agents.style.embedder import STYLE_EMBEDDING_DIM, embed_style_features
        from models import StyleProfile

        features = {f"feature_{i}": float(i) for i in range(11)}
        embedding = embed_style_features(features)
        profile = StyleProfile(
            employee_name="test",
            style_features=features,
            style_embedding=embedding,
            last_updated=datetime.now(),
        )
        assert len(profile.style_embedding) == STYLE_EMBEDDING_DIM


# =============================================================================
# EmailMessage Tests
# =============================================================================

class TestEmailMessage:
    """EmailMessage: parsed Enron email fields."""

    def test_valid_construction(self):
        """EmailMessage accepts valid email data."""
        from models import EmailMessage

        email = EmailMessage(
            sender="kay.mann@enron.com",
            recipients=["john.doe@enron.com", "jane.doe@enron.com"],
            subject="RE: Contract Review",
            body="Please review the attached contract.",
            timestamp=datetime(2001, 5, 15, 10, 30),
            folder="Sent Items",
        )
        assert email.sender == "kay.mann@enron.com"
        assert len(email.recipients) == 2
        assert email.folder == "Sent Items"

    def test_empty_body_allowed(self):
        """EmailMessage allows empty body (some emails have only subject)."""
        from models import EmailMessage

        email = EmailMessage(
            sender="test@enron.com",
            recipients=["other@enron.com"],
            subject="Quick note",
            body="",
            timestamp=datetime.now(),
            folder="Sent",
        )
        assert email.body == ""

    def test_recipients_can_be_empty(self):
        """EmailMessage allows empty recipients list (drafts, etc.)."""
        from models import EmailMessage

        email = EmailMessage(
            sender="test@enron.com",
            recipients=[],
            subject="Draft",
            body="Draft content",
            timestamp=datetime.now(),
            folder="Drafts",
        )
        assert email.recipients == []


# =============================================================================
# KnowledgeChunk Tests
# =============================================================================

class TestKnowledgeChunk:
    """KnowledgeChunk: textbook content unit for RAG."""

    def test_valid_construction(self):
        """KnowledgeChunk accepts valid chunk data."""
        from models import KnowledgeChunk

        chunk = KnowledgeChunk(
            content="TCP/IP is a protocol suite used for internet communication.",
            source_topic="networking",
            source_field="computer science",
            chunk_index=42,
            embedding=[0.1] * 384,
        )
        assert chunk.chunk_index == 42
        assert chunk.source_field == "computer science"

    def test_chunk_index_non_negative(self):
        """KnowledgeChunk chunk_index must be non-negative."""
        from models import KnowledgeChunk

        with pytest.raises(ValidationError):
            KnowledgeChunk(
                content="Test content",
                source_topic="test",
                source_field="test",
                chunk_index=-1,  # Invalid
                embedding=[0.1] * 384,
            )

    def test_content_not_empty(self):
        """KnowledgeChunk content must not be empty."""
        from models import KnowledgeChunk

        with pytest.raises(ValidationError):
            KnowledgeChunk(
                content="",  # Invalid
                source_topic="test",
                source_field="test",
                chunk_index=0,
                embedding=[0.1] * 384,
            )


# =============================================================================
# EvaluationResult Tests
# =============================================================================

class TestEvaluationResult:
    """EvaluationResult: quality scores from evaluator."""

    def test_valid_construction(self):
        """EvaluationResult accepts valid score data."""
        from models import EvaluationResult

        result = EvaluationResult(
            style_score=0.92,
            groundedness_score=0.71,
            confidence_score=0.85,
            final_score=0.83,
            decision="deliver",
        )
        assert result.decision == "deliver"
        assert result.final_score == 0.83

    def test_scores_in_valid_range(self):
        """EvaluationResult scores must be between 0 and 1."""
        from models import EvaluationResult

        with pytest.raises(ValidationError):
            EvaluationResult(
                style_score=1.5,  # Invalid: > 1
                groundedness_score=0.7,
                confidence_score=0.8,
                final_score=0.8,
                decision="deliver",
            )

    def test_decision_valid_values(self):
        """EvaluationResult decision must be 'deliver' or 'fallback'."""
        from models import EvaluationResult

        with pytest.raises(ValidationError):
            EvaluationResult(
                style_score=0.9,
                groundedness_score=0.7,
                confidence_score=0.8,
                final_score=0.8,
                decision="invalid",  # Invalid
            )

    def test_fallback_decision(self):
        """EvaluationResult accepts 'fallback' decision."""
        from models import EvaluationResult

        result = EvaluationResult(
            style_score=0.88,
            groundedness_score=0.45,
            confidence_score=0.60,
            final_score=0.66,
            decision="fallback",
        )
        assert result.decision == "fallback"


# =============================================================================
# FallbackResponse Tests
# =============================================================================

class TestFallbackResponse:
    """FallbackResponse: calendar booking when confidence is low."""

    def test_valid_construction(self):
        """FallbackResponse accepts valid fallback data."""
        from models import FallbackResponse

        response = FallbackResponse(
            trigger_reason="low_confidence",
            context_summary="User asked about quantum computing, which is outside the knowledge base.",
            calendar_link="https://cal.com/kay-mann/30min",
            available_slots=["2026-04-10 10:00", "2026-04-10 14:00"],
        )
        assert response.trigger_reason == "low_confidence"
        assert len(response.available_slots) == 2

    def test_trigger_reason_valid_values(self):
        """FallbackResponse trigger_reason must be a known reason."""
        from models import FallbackResponse

        # Valid reasons per _instructions.md lines 398-411
        valid_reasons = ["low_confidence", "user_request", "system_error", "uncertainty"]

        for reason in valid_reasons:
            response = FallbackResponse(
                trigger_reason=reason,
                context_summary="Test",
                calendar_link="https://example.com",
                available_slots=[],
            )
            assert response.trigger_reason == reason

    def test_available_slots_can_be_empty(self):
        """FallbackResponse allows empty available_slots."""
        from models import FallbackResponse

        response = FallbackResponse(
            trigger_reason="system_error",
            context_summary="System encountered an error.",
            calendar_link="https://cal.com/fallback",
            available_slots=[],
        )
        assert response.available_slots == []
