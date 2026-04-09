"""Pydantic data models for the Digital Clone multi-agent system.

Models defined per _instructions.md lines 308-318:
- StyleProfile: learned communication patterns
- EmailMessage: parsed Enron email
- KnowledgeChunk: textbook content unit
- EvaluationResult: quality scores
- FallbackResponse: calendar booking
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class StyleProfile(BaseModel):
    """Learned communication patterns for an employee.

    Captures 11+ quantifiable style features extracted from email history,
    converted to an embedding for similarity comparison.
    """

    employee_name: str = Field(..., description="Employee identifier (e.g., 'kay.mann')")
    style_features: dict = Field(
        ...,
        description="Dict of 11+ style features (avg_message_length, greeting_patterns, etc.)",
    )
    style_embedding: list[float] = Field(
        ...,
        description=(
            "L2-normalized style feature vector. Each position corresponds to a "
            "min-max scaled style feature (see embedder.FEATURE_KEYS for order). "
            "Used for cosine similarity comparison against response feature vectors."
        ),
    )
    last_updated: datetime = Field(..., description="When the style profile was last updated")

    @field_validator("style_features")
    @classmethod
    def validate_minimum_features(cls, v: dict) -> dict:
        """Ensure at least 11 style features are present."""
        if len(v) < 11:
            raise ValueError(f"style_features must have at least 11 features, got {len(v)}")
        return v


class EmailMessage(BaseModel):
    """Parsed Enron email with extracted fields.

    Represents a single email from the Enron corpus, filtered for
    sent emails to isolate an employee's writing style.
    """

    sender: str = Field(..., description="Email sender address")
    recipients: list[str] = Field(
        default_factory=list,
        description="List of recipient addresses (To/Cc)",
    )
    subject: str = Field(..., description="Email subject line")
    body: str = Field(..., description="Email body text")
    timestamp: datetime = Field(..., description="When the email was sent")
    folder: str = Field(..., description="Mailbox folder (e.g., 'Sent Items')")


class KnowledgeChunk(BaseModel):
    """Textbook content unit for RAG retrieval.

    A chunk of text from the open-phi/textbooks corpus, embedded
    and indexed in FAISS for semantic search.
    """

    content: str = Field(..., min_length=1, description="Chunk text content")
    source_topic: str = Field(..., description="Topic from the textbook")
    source_field: str = Field(..., description="Field (e.g., 'computer science')")
    chunk_index: int = Field(..., ge=0, description="Index of this chunk in the corpus")
    embedding: list[float] = Field(
        ...,
        description="384-dim embedding from all-MiniLM-L6-v2",
    )


class EvaluationResult(BaseModel):
    """Quality scores from the evaluator agent.

    Combines style, groundedness, and confidence scores using
    the weighted formula: 0.4×Style + 0.4×Groundedness + 0.2×Confidence.
    """

    style_score: float = Field(..., ge=0, le=1, description="Style consistency score")
    groundedness_score: float = Field(..., ge=0, le=1, description="Factual grounding score")
    confidence_score: float = Field(..., ge=0, le=1, description="Confidence level score")
    final_score: float = Field(..., ge=0, le=1, description="Weighted final score")
    decision: Literal["deliver", "fallback"] = Field(
        ...,
        description="Decision based on threshold (≥0.75 deliver, <0.75 fallback)",
    )


class FallbackResponse(BaseModel):
    """Calendar booking response when confidence is low.

    Generated when the system cannot confidently answer, offering
    to schedule a call with the real employee.
    """

    trigger_reason: Literal["low_confidence", "user_request", "system_error", "uncertainty"] = (
        Field(..., description="Why fallback was triggered")
    )
    context_summary: str = Field(..., description="Summary of the conversation context")
    calendar_link: str = Field(..., description="Link to book a call")
    available_slots: list[str] = Field(
        default_factory=list,
        description="Available time slots for booking",
    )
