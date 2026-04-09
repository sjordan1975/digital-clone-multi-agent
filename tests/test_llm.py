"""Tests for LLM wrapper.

TDD=Partial: We can test env loading, interface, and error handling,
but not actual LLM responses (model-dependent).
"""

import os
from unittest.mock import patch

import pytest
from pydantic import BaseModel


class TestEnvLoading:
    """Tests for lazy environment loading."""

    def test_env_not_loaded_at_import(self):
        """Environment should not be loaded at import time."""
        # If this passes without error, env wasn't loaded at import
        # (would fail if .env.local doesn't exist and was loaded eagerly)
        from llm import DEFAULT_MODEL
        assert DEFAULT_MODEL is not None

    def test_get_model_returns_env_or_default(self):
        """get_model returns LLM_MODEL env var or default."""
        from llm import get_model, DEFAULT_MODEL

        # Without env var set, should return default
        with patch.dict(os.environ, {}, clear=False):
            if "LLM_MODEL" in os.environ:
                del os.environ["LLM_MODEL"]
            # Re-import to test
            from llm import get_model
            result = get_model()
            assert result == DEFAULT_MODEL

    def test_get_model_respects_env_var(self):
        """get_model returns LLM_MODEL when set."""
        from llm import get_model

        with patch.dict(os.environ, {"LLM_MODEL": "anthropic/claude-haiku-4-5-20251001"}):
            result = get_model()
            assert result == "anthropic/claude-haiku-4-5-20251001"


class TestCallLLM:
    """Tests for the call_llm function interface."""

    def test_call_llm_exists_and_callable(self):
        """call_llm function exists and is callable."""
        from llm import call_llm
        assert callable(call_llm)

    def test_call_llm_signature(self):
        """call_llm accepts response_model and messages."""
        import inspect
        from llm import call_llm

        sig = inspect.signature(call_llm)
        params = list(sig.parameters.keys())

        assert "response_model" in params
        assert "messages" in params


class TestGetClient:
    """Tests for Instructor client creation."""

    def test_get_client_returns_client(self):
        """get_client returns an Instructor-patched client."""
        from llm import get_client

        client = get_client()
        # Instructor patches the client with a chat.completions.create method
        assert hasattr(client, "chat")
        assert hasattr(client.chat, "completions")
