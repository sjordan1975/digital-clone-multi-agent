"""Tests for shared embedding service.

TDD=Partial: We can test the interface (shape, normalization) but not
exact embedding values (model-dependent).
"""

import numpy as np
import pytest


class TestEmbedTexts:
    """Tests for the embed_texts function."""

    def test_returns_numpy_array(self):
        """embed_texts returns a numpy array."""
        from embeddings import embed_texts

        result = embed_texts(["Hello world"])
        assert isinstance(result, np.ndarray)

    def test_correct_shape_single_text(self):
        """Single text returns shape (1, 384) for all-MiniLM-L6-v2."""
        from embeddings import embed_texts

        result = embed_texts(["Hello world"])
        assert result.shape == (1, 384)

    def test_correct_shape_multiple_texts(self):
        """Multiple texts return shape (n, 384)."""
        from embeddings import embed_texts

        texts = ["Hello", "World", "Test"]
        result = embed_texts(texts)
        assert result.shape == (3, 384)

    def test_embeddings_are_l2_normalized(self):
        """Embeddings should be L2-normalized (unit vectors)."""
        from embeddings import embed_texts

        result = embed_texts(["Hello world", "Another test"])

        # Each row should have L2 norm ≈ 1.0
        norms = np.linalg.norm(result, axis=1)
        np.testing.assert_allclose(norms, 1.0, rtol=1e-5)

    def test_empty_list_returns_empty_array(self):
        """Empty input returns empty array with correct shape."""
        from embeddings import embed_texts

        result = embed_texts([])
        assert result.shape == (0, 384)

    def test_deterministic_for_same_input(self):
        """Same input produces same embedding."""
        from embeddings import embed_texts

        text = ["Consistent input"]
        result1 = embed_texts(text)
        result2 = embed_texts(text)

        np.testing.assert_array_equal(result1, result2)


class TestModelSingleton:
    """Tests for lazy model loading."""

    def test_model_loaded_lazily(self):
        """Model should not be loaded at import time."""
        # This is hard to test directly, but we can verify
        # that get_model returns the same instance
        from embeddings import get_model

        model1 = get_model()
        model2 = get_model()

        assert model1 is model2, "get_model should return singleton"
