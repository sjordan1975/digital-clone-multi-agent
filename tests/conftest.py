"""Shared test fixtures for the Digital Clone test suite.

Provides:
  - build_valid_*() factory functions for Pydantic models (importable by tests)
  - build_minimal_state() for LangGraph state dicts
  - sample_emails: 10 EmailMessage instances
  - sample_chunks: 50 KnowledgeChunk instances (zero embeddings)
  - sample_chunks_with_embeddings: 10 chunks with real L2-normalized embeddings
  - mock_llm: patches llm.call_llm for unit tests without API calls
"""

from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np
import pytest

from agents.style.embedder import FEATURE_KEYS, embed_style_features
from models import (
    EmailMessage,
    EvaluationResult,
    FallbackResponse,
    KnowledgeChunk,
    StyleProfile,
)


# ──────────────────────────────────────────────
# Build helpers (importable in test files)
# ──────────────────────────────────────────────

def build_valid_style_profile(**overrides) -> StyleProfile:
    """Create a valid StyleProfile with all 11 required style features."""
    _features = {
        "avg_sentence_length": 14.3,
        "vocabulary_richness": 0.68,
        "formality_score": 0.55,
        "punctuation_density": 0.04,
        "capitalization_rate": 0.08,
        "response_length_mean": 185.0,
        "question_frequency": 0.12,
        "exclamation_frequency": 0.03,
        "greeting_frequency": 0.25,
        "closing_frequency": 0.28,
        "technical_term_density": 0.18,
    }
    defaults = {
        "employee_name": "allen-p",
        "style_features": _features,
        "style_embedding": embed_style_features(_features),
        "last_updated": datetime(2024, 1, 1, tzinfo=timezone.utc),
    }
    defaults.update(overrides)
    return StyleProfile(**defaults)


def build_valid_email_message(**overrides) -> EmailMessage:
    """Create a valid EmailMessage representing a sent Enron email."""
    defaults = {
        "sender": "allen-p@enron.com",
        "recipients": ["jane.doe@enron.com"],
        "subject": "Re: Q4 projections",
        "body": "Thanks for the update. I'll review and get back to you by end of week.",
        "timestamp": datetime(2001, 6, 15, 9, 30, tzinfo=timezone.utc),
        "folder": "Sent Items",
    }
    defaults.update(overrides)
    return EmailMessage(**defaults)


def build_valid_knowledge_chunk(index: int = 0, **overrides) -> KnowledgeChunk:
    """Create a valid KnowledgeChunk with a zero embedding."""
    defaults = {
        "content": f"This is a textbook passage covering machine learning fundamentals. Chunk {index}.",
        "source_topic": "machine_learning",
        "source_field": "computer_science",
        "chunk_index": index,
        "embedding": [0.0] * 384,
    }
    defaults.update(overrides)
    return KnowledgeChunk(**defaults)


def build_valid_evaluation_result(**overrides) -> EvaluationResult:
    """Create a valid EvaluationResult with deliver decision above threshold."""
    defaults = {
        "style_score": 0.82,
        "groundedness_score": 0.75,
        "confidence_score": 0.88,
        "final_score": 0.80,
        "decision": "deliver",
    }
    defaults.update(overrides)
    return EvaluationResult(**defaults)


def build_valid_fallback_response(**overrides) -> FallbackResponse:
    """Create a valid FallbackResponse for low-confidence fallback."""
    defaults = {
        "trigger_reason": "low_confidence",
        "context_summary": "The query exceeded my confidence threshold on this topic.",
        "calendar_link": "https://cal.example.com/book/allen-p",
        "available_slots": ["2024-01-15 14:00 UTC", "2024-01-16 10:00 UTC"],
    }
    defaults.update(overrides)
    return FallbackResponse(**defaults)


def build_minimal_state(**overrides) -> dict:
    """Create a minimal DigitalCloneState dict with required entry fields.

    Useful for testing graph nodes that expect a populated state.
    """
    defaults = {
        "query": "What is machine learning?",
        "query_type": "general",
    }
    defaults.update(overrides)
    return defaults


# ──────────────────────────────────────────────
# Pytest fixtures
# ──────────────────────────────────────────────

@pytest.fixture
def sample_emails() -> list[EmailMessage]:
    """10 EmailMessage instances for testing email loading and style extraction."""
    subjects = [
        "Re: Pipeline update",
        "FW: Budget review",
        "Re: Meeting tomorrow",
        "Q4 projections",
        "Re: Compliance report",
        "FW: Client feedback",
        "Re: System downtime",
        "Weekly update",
        "Re: Headcount approval",
        "FW: Legal review",
    ]
    bodies = [
        "Thanks for the heads up. I'll take a look this afternoon.",
        "Let me review this with the team and circle back.",
        "Can we push this to Thursday? I have a conflict at 2pm.",
        "The numbers look good. Let's proceed with the plan.",
        "I've reviewed the report. A few items need follow-up.",
        "Appreciate the feedback. We'll incorporate it in the next revision.",
        "The system is back online. Thanks for your patience.",
        "Quick recap: pipeline is on track, budget approved, team is aligned.",
        "I'm supportive of adding two more people to the project.",
        "Legal has signed off. We're good to proceed.",
    ]
    return [
        build_valid_email_message(
            subject=subjects[i],
            body=bodies[i],
            timestamp=datetime(2001, 6, i + 1, 9, 0, tzinfo=timezone.utc),
        )
        for i in range(10)
    ]


@pytest.fixture
def sample_chunks() -> list[KnowledgeChunk]:
    """50 KnowledgeChunk instances (zero embeddings) for testing RAG components."""
    topics = [
        "machine_learning",
        "statistics",
        "optimization",
        "neural_networks",
        "data_structures",
    ]
    fields = ["computer_science", "mathematics", "engineering"]
    return [
        build_valid_knowledge_chunk(
            index=i,
            source_topic=topics[i % len(topics)],
            source_field=fields[i % len(fields)],
            content=(
                f"Textbook passage {i}: This covers {topics[i % len(topics)]} "
                "concepts including key definitions, examples, and applications."
            ),
        )
        for i in range(50)
    ]


@pytest.fixture
def sample_chunks_with_embeddings() -> list[KnowledgeChunk]:
    """10 KnowledgeChunk instances with real L2-normalized embeddings.

    Uses a seeded RNG for determinism. Embeddings are valid unit vectors
    suitable for FAISS IndexFlatIP cosine similarity.
    """
    rng = np.random.default_rng(seed=42)
    chunks = []
    for i in range(10):
        vec = rng.random(384).astype(np.float32)
        vec /= np.linalg.norm(vec)
        chunks.append(
            build_valid_knowledge_chunk(
                index=i,
                source_topic="machine_learning",
                content=f"Normalized embedding chunk {i}: covers core ML concepts.",
                embedding=vec.tolist(),
            )
        )
    return chunks


@pytest.fixture
def mock_llm():
    """Patch llm.call_llm to prevent real API calls in unit tests.

    Usage:
        def test_something(mock_llm):
            mock_llm.return_value = SomeModel(field=value)
            result = function_under_test()
            assert result.field == value

    Note: For modules that do `from llm import call_llm`, patch the
    import in that module instead (e.g., patch("agents.rag.generator.call_llm")).
    """
    with patch("llm.call_llm") as mock:
        yield mock
