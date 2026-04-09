"""Tests for email_loader.

TDD=Yes: Field mapping and filtering are deterministic.
Network calls are mocked — tests never hit HuggingFace.

All test calls pass cache_dir=None to bypass disk cache and always
exercise the fetch + parse path via the mocked urlopen.
"""

import io
import json
from datetime import datetime
from unittest.mock import patch

import pytest

from models import EmailMessage


# ──────────────────────────────────────────────
# Mock data: mirrors the real enronarchive/mail index.json schema
# ──────────────────────────────────────────────

MOCK_INDEX = {
    "mailbox": "allen-p",
    "total_emails": 5,
    "folders": {
        "zl_allen-p_000/Sent Items": ["id1", "id2", "id3"],
        "zl_allen-p_000/Inbox": ["id4"],
        "zl_allen-p_000/Drafts": ["id5"],
    },
    "emails": [
        {
            "id": "id1",
            "from": {"email": "Philip Allen", "name": "Philip Allen"},
            "to": [{"email": "john.doe@enron.com", "name": "John Doe"}],
            "cc": [],
            "subject": "Q4 Gas Contracts",
            "date": "2001-06-15T09:30:00-05:00",
            "folder": "zl_allen-p_000/Sent Items",
            "body": "<html><body><p>Please review the attached contracts.</p></body></html>",
            "has_attachments": False,
            "attachments": [],
        },
        {
            "id": "id2",
            "from": {"email": "Philip Allen", "name": "Philip Allen"},
            "to": [
                {"email": "jane.smith@enron.com", "name": "Jane Smith"},
                {"email": "/O=ENRON/OU=NA/CN=RECIPIENTS/CN=internal", "name": "Internal"},
            ],
            "cc": [],
            "subject": "Re: Trading Update",
            "date": "2001-07-20T14:15:00-05:00",
            "folder": "zl_allen-p_000/Sent Items",
            "body": "<html><body>Thanks for the update. Looks good.</body></html>",
            "has_attachments": False,
            "attachments": [],
        },
        {
            "id": "id3",
            "from": {"email": "Philip Allen", "name": "Philip Allen"},
            "to": [{"email": "team@enron.com", "name": "Team"}],
            "cc": [],
            "subject": "Weekly Wrap",
            "date": "2001-08-01T17:00:00-05:00",
            "folder": "zl_allen-p_000/Sent Items",
            "body": "<html><body><b>Summary:</b> all items closed.</body></html>",
            "has_attachments": False,
            "attachments": [],
        },
        {
            "id": "id4",
            "from": {"email": "boss@enron.com", "name": "Boss"},
            "to": [{"email": "allen-p@enron.com", "name": "Philip"}],
            "cc": [],
            "subject": "Budget meeting",
            "date": "2001-07-21T10:00:00-05:00",
            "folder": "zl_allen-p_000/Inbox",
            "body": "<html><body>Can we meet tomorrow?</body></html>",
            "has_attachments": False,
            "attachments": [],
        },
        {
            "id": "id5",
            "from": {"email": "Philip Allen", "name": "Philip Allen"},
            "to": [],
            "cc": [],
            "subject": "Draft",
            "date": "2001-07-22T11:00:00-05:00",
            "folder": "zl_allen-p_000/Drafts",
            "body": "<html><body>Draft content not sent.</body></html>",
            "has_attachments": False,
            "attachments": [],
        },
    ],
}


def _mock_urlopen(data: dict):
    """Context manager that patches urlopen to return JSON data."""
    content = json.dumps(data).encode("utf-8")
    bio = io.BytesIO(content)
    return patch("urllib.request.urlopen", return_value=bio)


# ──────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────

class TestLoadSentEmailsInterface:
    """load_sent_emails exists and has correct signature."""

    def test_function_importable(self):
        from loaders.email_loader import load_sent_emails
        assert callable(load_sent_emails)

    def test_accepts_employee_and_max_emails_and_cache_dir(self):
        import inspect
        from loaders.email_loader import load_sent_emails
        params = inspect.signature(load_sent_emails).parameters
        assert "employee" in params
        assert "max_emails" in params
        assert "cache_dir" in params

    def test_default_employee_is_allen_p(self):
        import inspect
        from loaders.email_loader import load_sent_emails
        default = inspect.signature(load_sent_emails).parameters["employee"].default
        assert default == "allen-p"

    def test_default_max_emails_is_none(self):
        import inspect
        from loaders.email_loader import load_sent_emails
        default = inspect.signature(load_sent_emails).parameters["max_emails"].default
        assert default is None


class TestLoadSentEmailsFiltering:
    """Filtering: only Sent Items, not Inbox or Drafts."""

    def test_returns_list_of_email_messages(self):
        with _mock_urlopen(MOCK_INDEX):
            from loaders.email_loader import load_sent_emails
            result = load_sent_emails(cache_dir=None)
        assert isinstance(result, list)
        assert all(isinstance(e, EmailMessage) for e in result)

    def test_returns_only_sent_items(self):
        with _mock_urlopen(MOCK_INDEX):
            from loaders.email_loader import load_sent_emails
            result = load_sent_emails(cache_dir=None)
        assert len(result) == 3  # id1, id2, id3 only

    def test_excludes_inbox(self):
        with _mock_urlopen(MOCK_INDEX):
            from loaders.email_loader import load_sent_emails
            result = load_sent_emails(cache_dir=None)
        assert "Budget meeting" not in [e.subject for e in result]

    def test_excludes_drafts(self):
        with _mock_urlopen(MOCK_INDEX):
            from loaders.email_loader import load_sent_emails
            result = load_sent_emails(cache_dir=None)
        assert "Draft" not in [e.subject for e in result]

    def test_max_emails_caps_results(self):
        with _mock_urlopen(MOCK_INDEX):
            from loaders.email_loader import load_sent_emails
            result = load_sent_emails(max_emails=2, cache_dir=None)
        assert len(result) == 2

    def test_max_emails_none_returns_all_sent(self):
        with _mock_urlopen(MOCK_INDEX):
            from loaders.email_loader import load_sent_emails
            result = load_sent_emails(max_emails=None, cache_dir=None)
        assert len(result) == 3


class TestLoadSentEmailsFieldMapping:
    """Field mapping: sender, recipients, subject, body, timestamp, folder."""

    def test_sender_constructed_from_employee_name(self):
        with _mock_urlopen(MOCK_INDEX):
            from loaders.email_loader import load_sent_emails
            result = load_sent_emails(cache_dir=None)
        assert all(e.sender == "allen-p@enron.com" for e in result)

    def test_subject_preserved(self):
        with _mock_urlopen(MOCK_INDEX):
            from loaders.email_loader import load_sent_emails
            result = load_sent_emails(cache_dir=None)
        assert result[0].subject == "Q4 Gas Contracts"

    def test_folder_preserved(self):
        with _mock_urlopen(MOCK_INDEX):
            from loaders.email_loader import load_sent_emails
            result = load_sent_emails(cache_dir=None)
        assert all("Sent Items" in e.folder for e in result)

    def test_recipients_extracted_from_to_field(self):
        with _mock_urlopen(MOCK_INDEX):
            from loaders.email_loader import load_sent_emails
            result = load_sent_emails(cache_dir=None)
        assert "john.doe@enron.com" in result[0].recipients

    def test_internal_exchange_addresses_filtered(self):
        """Addresses starting with /O= are Exchange internals, not real emails."""
        with _mock_urlopen(MOCK_INDEX):
            from loaders.email_loader import load_sent_emails
            result = load_sent_emails(cache_dir=None)
        assert "jane.smith@enron.com" in result[1].recipients
        assert not any(r.startswith("/O=") for r in result[1].recipients)

    def test_timestamp_is_datetime_with_timezone(self):
        with _mock_urlopen(MOCK_INDEX):
            from loaders.email_loader import load_sent_emails
            result = load_sent_emails(cache_dir=None)
        assert isinstance(result[0].timestamp, datetime)
        assert result[0].timestamp.tzinfo is not None

    def test_timestamp_values_correct(self):
        with _mock_urlopen(MOCK_INDEX):
            from loaders.email_loader import load_sent_emails
            result = load_sent_emails(cache_dir=None)
        assert result[0].timestamp.year == 2001
        assert result[0].timestamp.month == 6
        assert result[0].timestamp.day == 15


class TestHtmlStripping:
    """Body: HTML tags removed, plain text preserved."""

    def test_html_tags_removed(self):
        with _mock_urlopen(MOCK_INDEX):
            from loaders.email_loader import load_sent_emails
            result = load_sent_emails(cache_dir=None)
        for email in result:
            assert "<html>" not in email.body.lower()
            assert "<body>" not in email.body.lower()
            assert "<p>" not in email.body

    def test_text_content_preserved(self):
        with _mock_urlopen(MOCK_INDEX):
            from loaders.email_loader import load_sent_emails
            result = load_sent_emails(cache_dir=None)
        assert "Please review the attached contracts." in result[0].body

    def test_bold_tags_stripped_text_kept(self):
        with _mock_urlopen(MOCK_INDEX):
            from loaders.email_loader import load_sent_emails
            result = load_sent_emails(cache_dir=None)
        assert "<b>" not in result[2].body
        assert "Summary:" in result[2].body


class TestCaching:
    """Cache: load from disk when present, save after fetch."""

    def test_cache_file_loaded_when_present(self, tmp_path):
        """If cache file exists, urlopen is never called."""
        from loaders.email_loader import load_sent_emails

        # Write a minimal cache with 1 email
        cache_file = tmp_path / "allen-p_sent.json"
        cached = [
            {
                "sender": "allen-p@enron.com",
                "recipients": ["cached@enron.com"],
                "subject": "From Cache",
                "body": "This came from cache.",
                "timestamp": "2001-01-01T00:00:00+00:00",
                "folder": "Sent Items",
            }
        ]
        cache_file.write_text(json.dumps(cached))

        with patch("urllib.request.urlopen") as mock_urlopen:
            result = load_sent_emails(cache_dir=tmp_path)
            mock_urlopen.assert_not_called()

        assert len(result) == 1
        assert result[0].subject == "From Cache"

    def test_cache_written_after_fetch(self, tmp_path):
        """After fetching from HuggingFace, emails are saved to cache."""
        with _mock_urlopen(MOCK_INDEX):
            from loaders.email_loader import load_sent_emails
            load_sent_emails(cache_dir=tmp_path)

        cache_file = tmp_path / "allen-p_sent.json"
        assert cache_file.exists()
        saved = json.loads(cache_file.read_text())
        assert len(saved) == 3  # 3 sent emails from MOCK_INDEX
