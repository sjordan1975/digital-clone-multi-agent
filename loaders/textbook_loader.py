"""Textbook loader for the Digital Clone RAG knowledge base.

Loads entries from the open-phi/textbooks dataset on HuggingFace,
filters by field and/or topic, and caches results locally to avoid
re-downloading on every run.

Returns a list of dicts (one per textbook entry) with keys:
  text      — full markdown content (the chunk source)
  topic     — e.g. "algorithms", "machine learning"
  field     — e.g. "computer science", "physics"
  subfield  — e.g. "theoretical", "applied"

These are NOT yet chunked — chunking happens in agents/rag/chunker.py.

Cache strategy:
  - Cache key = field (e.g. "textbooks_computer_science.json")
  - Cache stores all entries for that field; topic filter is applied in-memory
  - Pass cache_dir=None to disable caching (always fetches from HuggingFace)

Data source: https://huggingface.co/datasets/open-phi/textbooks
Key columns: markdown, topic, field, subfield, concepts, outline, model
"""

import json
from pathlib import Path

DEFAULT_CACHE_DIR = Path(__file__).parent.parent / "data"


# ──────────────────────────────────────────────
# HuggingFace fetch (patchable for tests)
# ──────────────────────────────────────────────

def _fetch_raw(field: str | None) -> list[dict]:
    """Stream open-phi/textbooks from HuggingFace, filtering by field.

    Uses streaming=True to avoid downloading the full 135 MB dataset.
    Only keeps entries whose field matches (case-insensitive).
    If field is None, all entries are returned.

    This function is intentionally kept thin so tests can patch it.
    """
    from datasets import load_dataset  # lazy import — heavy dependency

    dataset = load_dataset("open-phi/textbooks", split="train", streaming=True)
    entries = []
    for row in dataset:
        row_field = row.get("field", "").strip().lower()
        if field is None or row_field == field.strip().lower():
            entries.append({
                "text": row.get("markdown", ""),
                "topic": row.get("topic", ""),
                "field": row.get("field", ""),
                "subfield": row.get("subfield", ""),
            })
    return entries


# ──────────────────────────────────────────────
# Cache helpers
# ──────────────────────────────────────────────

def _cache_path(cache_dir: Path, field: str | None) -> Path:
    """Return the cache file path for a given field."""
    key = field.strip().lower().replace(" ", "_") if field else "all"
    return cache_dir / f"textbooks_{key}.json"


def _load_cache(cache_file: Path) -> list[dict]:
    """Load entries from a JSON cache file."""
    with open(cache_file) as f:
        return json.load(f)


def _save_cache(cache_file: Path, entries: list[dict]) -> None:
    """Persist entries to a JSON cache file."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w") as f:
        json.dump(entries, f, indent=2)


# ──────────────────────────────────────────────
# In-memory filtering
# ──────────────────────────────────────────────

def _filter_and_limit(
    entries: list[dict],
    topics: list[str] | None,
    max_entries: int | None,
) -> list[dict]:
    """Apply topics filter and max_entries cap."""
    if topics is not None:
        topics_lower = {t.lower() for t in topics}
        entries = [e for e in entries if e["topic"].lower() in topics_lower]
    return entries[:max_entries] if max_entries is not None else entries


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def load_textbook_entries(
    field: str | None = "computer science",
    topics: list[str] | None = None,
    max_entries: int | None = None,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
) -> list[dict]:
    """Load textbook entries from the open-phi/textbooks dataset.

    Checks the local cache first (keyed by field). On a cache miss, streams
    the dataset from HuggingFace and saves the field-filtered result.

    Topic filtering and max_entries are always applied in-memory so they
    don't invalidate the cache when changed between calls.

    Args:
        field: Filter entries to this field (e.g. "computer science"). Case-
               insensitive. None returns all fields.
        topics: Further filter to these specific topics (e.g. ["algorithms",
                "machine learning"]). Case-insensitive. None returns all topics.
        max_entries: Cap on the number of entries returned. None returns all.
        cache_dir: Directory for the JSON cache file. None disables caching.

    Returns:
        List of dicts with keys: text, topic, field, subfield.
    """
    cache_file = _cache_path(cache_dir, field) if cache_dir is not None else None

    if cache_file is not None and cache_file.exists():
        entries = _load_cache(cache_file)
    else:
        entries = _fetch_raw(field)
        if cache_file is not None:
            _save_cache(cache_file, entries)

    return _filter_and_limit(entries, topics, max_entries)
