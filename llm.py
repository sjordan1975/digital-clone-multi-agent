"""LLM wrapper for the Digital Clone system.

Provides a unified interface for LLM calls using LiteLLM + Instructor.
Used by RAG generator, groundedness scorer, and context summarizer.

Design decisions (per CLAUDE.md standard toolkit):
- LiteLLM for model flexibility (not vendor-locked to Anthropic/OpenAI)
- Instructor for structured outputs (Pydantic response models)
- Lazy env loading (.env.local on first use, not at import)
- Model from env var with fallback
"""

import os
from pathlib import Path
from typing import TypeVar

import instructor
import litellm
from pydantic import BaseModel

# Default model per project decision (Anthropic Claude)
DEFAULT_MODEL = "anthropic/claude-sonnet-4-20250514"

# Type variable for response models
T = TypeVar("T", bound=BaseModel)

# Lazy-loaded client
_client: instructor.Instructor | None = None
_env_loaded: bool = False


def _load_env() -> None:
    """Load environment variables from .env.local on first use.

    Lazy loading ensures env isn't required at import time,
    allowing tests to run without .env.local present.
    """
    global _env_loaded
    if _env_loaded:
        return

    # Look for .env.local in project root
    env_path = Path(__file__).parent / ".env.local"
    if env_path.exists():
        from dotenv import load_dotenv
        load_dotenv(env_path)

    _env_loaded = True


def get_model() -> str:
    """Get the LLM model to use.

    Returns LLM_MODEL env var if set, otherwise DEFAULT_MODEL.
    """
    _load_env()
    return os.environ.get("LLM_MODEL", DEFAULT_MODEL)


def get_client() -> instructor.Instructor:
    """Get or create the Instructor-patched LiteLLM client.

    Singleton pattern ensures client is created once and reused.
    """
    global _client
    if _client is None:
        _load_env()
        _client = instructor.from_litellm(litellm.completion)
    return _client


def call_llm(
    response_model: type[T],
    messages: list[dict[str, str]],
    model: str | None = None,
    max_retries: int = 2,
) -> T:
    """Call an LLM and return a structured response.

    Args:
        response_model: Pydantic model class for the response.
        messages: List of message dicts with 'role' and 'content'.
        model: Optional model override. Defaults to get_model().
        max_retries: Number of retries for validation errors.

    Returns:
        Instance of response_model populated by the LLM.

    Example:
        class Summary(BaseModel):
            text: str
            confidence: float

        result = call_llm(
            response_model=Summary,
            messages=[{"role": "user", "content": "Summarize: ..."}]
        )
    """
    client = get_client()
    model = model or get_model()

    return client.chat.completions.create(
        model=model,
        messages=messages,
        response_model=response_model,
        max_retries=max_retries,
    )
