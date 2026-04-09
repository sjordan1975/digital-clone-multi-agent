"""Email loader for the Digital Clone system.

Loads sent emails for an Enron employee from the enronarchive/mail dataset
on HuggingFace. Filters for Sent Items, strips HTML bodies, and maps to
EmailMessage Pydantic models.

Cache behaviour:
  - On first run: fetches mail/{employee}/index.json from HuggingFace,
    filters + parses, saves plain-text result to data/{employee}_sent.json.
  - On subsequent runs: loads directly from the cache file (fast, no network).
  - Pass cache_dir=None to disable caching (always fetches from HuggingFace).

Data source: https://huggingface.co/datasets/enronarchive/mail
  File path: mail/{employee}/index.json  (not mailbox.json as spec describes)

Design notes:
  - The 'from' field in raw data is Exchange internal format (display name only),
    not a real email address. Sender is constructed as {employee}@enron.com.
  - Body is Outlook HTML — stripped to plain text via html.parser.
  - Exchange internal addresses (/O=ENRON/...) are filtered from recipients.
"""

import html
import json
import re
import ssl
import urllib.request
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

from models import EmailMessage

# HuggingFace dataset base URL
_HF_BASE = "https://huggingface.co/datasets/enronarchive/mail/resolve/main"

# Default cache location: data/ directory next to project root
DEFAULT_CACHE_DIR = Path(__file__).parent.parent / "data"


# ──────────────────────────────────────────────
# HTML stripping
# ──────────────────────────────────────────────

class _TextExtractor(HTMLParser):
    """Extracts plain text from HTML, skipping script and style blocks."""

    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []
        self._skip: bool = False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag.lower() in ("script", "style"):
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style"):
            self._skip = False

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self._parts.append(data)

    def get_text(self) -> str:
        return " ".join(self._parts)


def _strip_html(html_text: str) -> str:
    """Extract plain text from an HTML email body.

    Strips tags, decodes HTML entities (&amp; → &), normalises whitespace.
    """
    if not html_text:
        return ""
    extractor = _TextExtractor()
    extractor.feed(html_text)
    text = extractor.get_text()
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


# ──────────────────────────────────────────────
# Field mapping helpers
# ──────────────────────────────────────────────

def _extract_recipients(to_list: list[dict]) -> list[str]:
    """Extract real email addresses from the to[] field.

    Filters out Exchange internal addresses (/O=ENRON/...) and entries
    without an @ sign (display-name-only values from Outlook).
    """
    return [
        item["email"]
        for item in to_list
        if "@" in item.get("email", "") and not item["email"].startswith("/O=")
    ]


def _parse_email(raw: dict, sender: str) -> EmailMessage:
    """Map a raw index.json email dict to an EmailMessage."""
    return EmailMessage(
        sender=sender,
        recipients=_extract_recipients(raw.get("to", [])),
        subject=raw.get("subject", ""),
        body=_strip_html(raw.get("body", "")),
        timestamp=datetime.fromisoformat(raw["date"]),
        folder=raw["folder"],
    )


# ──────────────────────────────────────────────
# Cache I/O
# ──────────────────────────────────────────────

def _load_from_cache(cache_file: Path, max_emails: int | None) -> list[EmailMessage]:
    """Load EmailMessage list from a JSON cache file."""
    with open(cache_file) as f:
        records = json.load(f)
    emails = [EmailMessage.model_validate(r) for r in records]
    return emails[:max_emails] if max_emails is not None else emails


def _save_to_cache(cache_file: Path, emails: list[EmailMessage]) -> None:
    """Serialize EmailMessage list to a JSON cache file."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w") as f:
        json.dump([e.model_dump(mode="json") for e in emails], f, indent=2)


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def load_sent_emails(
    employee: str = "allen-p",
    max_emails: int | None = None,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
) -> list[EmailMessage]:
    """Load sent emails for an Enron employee.

    Checks the local cache first; fetches from HuggingFace on cache miss
    and saves the result for future runs.

    Args:
        employee: Mailbox username (e.g., 'allen-p').
        max_emails: Cap on number of emails returned. None returns all.
        cache_dir: Directory for the JSON cache. None disables caching.

    Returns:
        List of EmailMessage instances from the employee's Sent Items.
    """
    # Cache hit
    if cache_dir is not None:
        cache_file = cache_dir / f"{employee}_sent.json"
        if cache_file.exists():
            return _load_from_cache(cache_file, max_emails)

    # Fetch from HuggingFace
    url = f"{_HF_BASE}/mail/{employee}/index.json"
    ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={"User-Agent": "digital-clone/1.0"})

    with urllib.request.urlopen(req, timeout=30, context=ctx) as response:
        data = json.load(response)

    sender = f"{employee}@enron.com"
    sent_emails = [
        _parse_email(e, sender)
        for e in data["emails"]
        if "Sent" in e.get("folder", "") and "Draft" not in e.get("folder", "")
    ]

    # Cache miss → save for next run
    if cache_dir is not None:
        _save_to_cache(cache_dir / f"{employee}_sent.json", sent_emails)

    return sent_emails[:max_emails] if max_emails is not None else sent_emails
