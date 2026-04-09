"""Tests for loaders/textbook_loader.py.

TDD=Yes: Filtering and caching logic are fully deterministic.
HuggingFace calls are mocked via patching _fetch_raw — tests never
hit the network.

Loader contract:
  - Returns list[dict] with keys: text, topic, field, subfield
  - Filters by field (case-insensitive) at fetch time (cached per field)
  - Filters by topics in-memory after cache load
  - max_entries limits the final result count
  - cache_dir=None disables caching
"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest


# ──────────────────────────────────────────────
# Mock data: mirrors open-phi/textbooks schema after parsing
# ──────────────────────────────────────────────

MOCK_ENTRIES = [
    {
        "text": "Algorithms and data structures cover sorting, searching, and graph traversal.",
        "topic": "algorithms",
        "field": "computer science",
        "subfield": "theoretical",
    },
    {
        "text": "Machine learning covers supervised and unsupervised learning paradigms.",
        "topic": "machine learning",
        "field": "computer science",
        "subfield": "applied",
    },
    {
        "text": "Classical mechanics describes motion using Newton's laws of motion.",
        "topic": "mechanics",
        "field": "physics",
        "subfield": "classical",
    },
    {
        "text": "Electromagnetic theory unifies electricity and magnetism via Maxwell's equations.",
        "topic": "electromagnetism",
        "field": "physics",
        "subfield": "modern",
    },
    {
        "text": "Optimization methods find minima and maxima of objective functions.",
        "topic": "optimization",
        "field": "mathematics",
        "subfield": "applied",
    },
]

CS_ENTRIES = [e for e in MOCK_ENTRIES if e["field"] == "computer science"]
PHYSICS_ENTRIES = [e for e in MOCK_ENTRIES if e["field"] == "physics"]


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestTextbookLoaderInterface:
    """load_textbook_entries is importable with correct signature."""

    def test_function_importable(self):
        from loaders.textbook_loader import load_textbook_entries
        assert callable(load_textbook_entries)

    def test_has_field_parameter(self):
        import inspect
        from loaders.textbook_loader import load_textbook_entries
        params = inspect.signature(load_textbook_entries).parameters
        assert "field" in params

    def test_has_topics_parameter(self):
        import inspect
        from loaders.textbook_loader import load_textbook_entries
        params = inspect.signature(load_textbook_entries).parameters
        assert "topics" in params

    def test_has_max_entries_parameter(self):
        import inspect
        from loaders.textbook_loader import load_textbook_entries
        params = inspect.signature(load_textbook_entries).parameters
        assert "max_entries" in params

    def test_has_cache_dir_parameter(self):
        import inspect
        from loaders.textbook_loader import load_textbook_entries
        params = inspect.signature(load_textbook_entries).parameters
        assert "cache_dir" in params

    def test_default_field_is_computer_science(self):
        import inspect
        from loaders.textbook_loader import load_textbook_entries
        default = inspect.signature(load_textbook_entries).parameters["field"].default
        assert default == "computer science"

    def test_returns_list(self):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES):
            result = load_textbook_entries(cache_dir=None)
        assert isinstance(result, list)


# ──────────────────────────────────────────────
# Return schema
# ──────────────────────────────────────────────

class TestReturnSchema:
    """Each entry has the required keys with string values."""

    def test_each_entry_has_text_key(self):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES):
            result = load_textbook_entries(cache_dir=None)
        for entry in result:
            assert "text" in entry

    def test_each_entry_has_topic_key(self):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES):
            result = load_textbook_entries(cache_dir=None)
        for entry in result:
            assert "topic" in entry

    def test_each_entry_has_field_key(self):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES):
            result = load_textbook_entries(cache_dir=None)
        for entry in result:
            assert "field" in entry

    def test_each_entry_has_subfield_key(self):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES):
            result = load_textbook_entries(cache_dir=None)
        for entry in result:
            assert "subfield" in entry

    def test_text_is_non_empty_string(self):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES):
            result = load_textbook_entries(cache_dir=None)
        for entry in result:
            assert isinstance(entry["text"], str)
            assert len(entry["text"]) > 0


# ──────────────────────────────────────────────
# Field filtering
# ──────────────────────────────────────────────

class TestFieldFilter:
    """Field filter is applied at fetch time; only matching entries are returned."""

    def test_field_filter_returns_only_matching(self):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES):
            result = load_textbook_entries(field="computer science", cache_dir=None)
        assert all(e["field"] == "computer science" for e in result)
        assert len(result) == 2

    def test_field_none_returns_all_fields(self):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=MOCK_ENTRIES):
            result = load_textbook_entries(field=None, cache_dir=None)
        assert len(result) == len(MOCK_ENTRIES)

    def test_unknown_field_returns_empty_list(self):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=[]):
            result = load_textbook_entries(field="nonexistent", cache_dir=None)
        assert result == []

    def test_fetch_raw_called_with_field_argument(self):
        """_fetch_raw receives the field so it can filter during streaming."""
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES) as mock_fetch:
            load_textbook_entries(field="computer science", cache_dir=None)
        mock_fetch.assert_called_once_with("computer science")


# ──────────────────────────────────────────────
# Topics filter
# ──────────────────────────────────────────────

class TestTopicsFilter:
    """Topics filter is applied in-memory after fetch/cache load."""

    def test_topics_filter_returns_matching(self):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES):
            result = load_textbook_entries(
                field="computer science",
                topics=["algorithms"],
                cache_dir=None,
            )
        assert len(result) == 1
        assert result[0]["topic"] == "algorithms"

    def test_topics_filter_multiple_matches(self):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES):
            result = load_textbook_entries(
                field="computer science",
                topics=["algorithms", "machine learning"],
                cache_dir=None,
            )
        assert len(result) == 2

    def test_topics_none_returns_all(self):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES):
            result = load_textbook_entries(
                field="computer science",
                topics=None,
                cache_dir=None,
            )
        assert len(result) == 2

    def test_topics_no_match_returns_empty(self):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES):
            result = load_textbook_entries(
                field="computer science",
                topics=["quantum_computing"],
                cache_dir=None,
            )
        assert result == []


# ──────────────────────────────────────────────
# max_entries
# ──────────────────────────────────────────────

class TestMaxEntries:
    """max_entries caps the returned list."""

    def test_max_entries_limits_result(self):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=MOCK_ENTRIES):
            result = load_textbook_entries(field=None, max_entries=2, cache_dir=None)
        assert len(result) == 2

    def test_max_entries_none_returns_all(self):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=MOCK_ENTRIES):
            result = load_textbook_entries(field=None, max_entries=None, cache_dir=None)
        assert len(result) == len(MOCK_ENTRIES)

    def test_max_entries_larger_than_dataset_returns_all(self):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES):
            result = load_textbook_entries(field="computer science", max_entries=1000, cache_dir=None)
        assert len(result) == 2


# ──────────────────────────────────────────────
# Caching
# ──────────────────────────────────────────────

class TestCaching:
    """Cache stores field-filtered results; subsequent calls skip _fetch_raw."""

    def test_cache_miss_calls_fetch_raw(self, tmp_path):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES) as mock_fetch:
            load_textbook_entries(field="computer science", cache_dir=tmp_path)
        mock_fetch.assert_called_once()

    def test_cache_miss_writes_file(self, tmp_path):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES):
            load_textbook_entries(field="computer science", cache_dir=tmp_path)
        cache_file = tmp_path / "textbooks_computer_science.json"
        assert cache_file.exists()

    def test_cache_hit_skips_fetch(self, tmp_path):
        from loaders.textbook_loader import load_textbook_entries
        # Warm the cache
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES):
            load_textbook_entries(field="computer science", cache_dir=tmp_path)
        # Second call — _fetch_raw should not be called
        with patch("loaders.textbook_loader._fetch_raw") as mock_fetch:
            load_textbook_entries(field="computer science", cache_dir=tmp_path)
        mock_fetch.assert_not_called()

    def test_cache_hit_returns_correct_data(self, tmp_path):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES):
            first = load_textbook_entries(field="computer science", cache_dir=tmp_path)
        with patch("loaders.textbook_loader._fetch_raw", return_value=[]):  # wrong data
            second = load_textbook_entries(field="computer science", cache_dir=tmp_path)
        assert len(first) == len(second)
        assert first[0]["text"] == second[0]["text"]

    def test_cache_dir_none_disables_caching(self, tmp_path):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES):
            load_textbook_entries(field="computer science", cache_dir=None)
        # No cache files should be written
        assert list(tmp_path.iterdir()) == []

    def test_different_fields_use_different_cache_files(self, tmp_path):
        from loaders.textbook_loader import load_textbook_entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES):
            load_textbook_entries(field="computer science", cache_dir=tmp_path)
        with patch("loaders.textbook_loader._fetch_raw", return_value=PHYSICS_ENTRIES):
            load_textbook_entries(field="physics", cache_dir=tmp_path)
        files = {f.name for f in tmp_path.iterdir()}
        assert "textbooks_computer_science.json" in files
        assert "textbooks_physics.json" in files

    def test_topics_filter_applied_from_cache(self, tmp_path):
        """Topics filter is in-memory: cache stores full field entries."""
        from loaders.textbook_loader import load_textbook_entries
        # Warm cache with all CS entries
        with patch("loaders.textbook_loader._fetch_raw", return_value=CS_ENTRIES):
            load_textbook_entries(field="computer science", cache_dir=tmp_path)
        # Load from cache with topics filter
        with patch("loaders.textbook_loader._fetch_raw"):
            result = load_textbook_entries(
                field="computer science",
                topics=["algorithms"],
                cache_dir=tmp_path,
            )
        assert len(result) == 1
        assert result[0]["topic"] == "algorithms"
