"""Tests for feature_extractor.

TDD=Yes: Feature extraction from email bodies is deterministic — fixed input
produces fixed output. Tests verify interface, shape, types, numeric ranges,
and specific computed values from controlled inputs.

Feature keys align with conftest.build_valid_style_profile (11 scalar floats).
"""

from datetime import datetime, timezone

import pytest

from models import EmailMessage, StyleProfile


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _email(body: str) -> EmailMessage:
    """Create a minimal EmailMessage with the given body."""
    return EmailMessage(
        sender="allen-p@enron.com",
        recipients=["jane.doe@enron.com"],
        subject="Test",
        body=body,
        timestamp=datetime(2001, 6, 15, 9, 0, tzinfo=timezone.utc),
        folder="Sent Items",
    )


# Controlled test corpus (3 emails with variety)
_SAMPLE_CORPUS = [
    _email("Hi there, I wanted to follow up on the contract."),
    _email("The report looks good. Let me know if you have questions. Thanks"),
    _email("Can you review this? Is the schedule correct? Let me know."),
]


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestExtractFeaturesInterface:
    """extract_features is importable with correct signature."""

    def test_function_importable(self):
        from agents.style.feature_extractor import extract_features
        assert callable(extract_features)

    def test_accepts_emails_parameter(self):
        import inspect
        from agents.style.feature_extractor import extract_features
        params = inspect.signature(extract_features).parameters
        assert "emails" in params

    def test_returns_dict(self):
        from agents.style.feature_extractor import extract_features
        result = extract_features(_SAMPLE_CORPUS)
        assert isinstance(result, dict)


# ──────────────────────────────────────────────
# Output shape
# ──────────────────────────────────────────────

class TestExtractFeaturesShape:
    """11 required keys present; dict is valid as StyleProfile.style_features."""

    def test_has_at_least_11_features(self):
        from agents.style.feature_extractor import extract_features
        result = extract_features(_SAMPLE_CORPUS)
        assert len(result) >= 11

    def test_has_all_required_feature_keys(self):
        from agents.style.feature_extractor import extract_features
        result = extract_features(_SAMPLE_CORPUS)
        required = {
            "avg_sentence_length",
            "vocabulary_richness",
            "formality_score",
            "punctuation_density",
            "capitalization_rate",
            "response_length_mean",
            "question_frequency",
            "exclamation_frequency",
            "greeting_frequency",
            "closing_frequency",
            "technical_term_density",
        }
        assert required.issubset(set(result.keys()))

    def test_result_valid_for_style_profile(self):
        """Feature dict passes StyleProfile.style_features validator (>=11 entries)."""
        from agents.style.feature_extractor import extract_features
        result = extract_features(_SAMPLE_CORPUS)
        profile = StyleProfile(
            employee_name="allen-p",
            style_features=result,
            style_embedding=[0.0] * 384,
            last_updated=datetime(2024, 1, 1, tzinfo=timezone.utc),
        )
        assert len(profile.style_features) >= 11


# ──────────────────────────────────────────────
# Types
# ──────────────────────────────────────────────

class TestFeatureTypes:
    """All 11 features are numeric (int or float)."""

    def test_all_features_are_numeric(self):
        from agents.style.feature_extractor import extract_features
        result = extract_features(_SAMPLE_CORPUS)
        for key, value in result.items():
            assert isinstance(value, (int, float)), (
                f"{key} returned {type(value).__name__}, expected numeric"
            )


# ──────────────────────────────────────────────
# Numeric ranges
# ──────────────────────────────────────────────

class TestFeatureRanges:
    """Ratio features in [0, 1]; count/length features non-negative."""

    @pytest.mark.parametrize("key", [
        "vocabulary_richness",
        "formality_score",
        "capitalization_rate",
        "greeting_frequency",
        "closing_frequency",
        "technical_term_density",
    ])
    def test_ratio_feature_in_unit_interval(self, key):
        from agents.style.feature_extractor import extract_features
        result = extract_features(_SAMPLE_CORPUS)
        assert 0.0 <= result[key] <= 1.0, f"{key} = {result[key]} not in [0, 1]"

    @pytest.mark.parametrize("key", [
        "avg_sentence_length",
        "response_length_mean",
        "question_frequency",
        "exclamation_frequency",
        "punctuation_density",
    ])
    def test_nonnegative_feature(self, key):
        from agents.style.feature_extractor import extract_features
        result = extract_features(_SAMPLE_CORPUS)
        assert result[key] >= 0.0, f"{key} = {result[key]} is negative"


# ──────────────────────────────────────────────
# Computed values (deterministic)
# ──────────────────────────────────────────────

class TestFeatureComputation:
    """Specific values computed correctly from controlled inputs."""

    def test_question_frequency_averages_question_marks(self):
        """2 emails: 2 questions + 0 questions → avg = 1.0."""
        from agents.style.feature_extractor import extract_features
        emails = [
            _email("Are you there? Can you help?"),
            _email("I will send the report."),
        ]
        result = extract_features(emails)
        assert result["question_frequency"] == pytest.approx(1.0, abs=0.01)

    def test_exclamation_frequency_counts_exclamation_marks(self):
        """Single email with 3 `!` → frequency = 3.0."""
        from agents.style.feature_extractor import extract_features
        result = extract_features([_email("Great! Good job! Well done!")])
        assert result["exclamation_frequency"] == pytest.approx(3.0, abs=0.01)

    def test_response_length_mean_averages_word_counts(self):
        """3-word email + 5-word email → mean = 4.0."""
        from agents.style.feature_extractor import extract_features
        emails = [
            _email("one two three"),
            _email("four five six seven eight"),
        ]
        result = extract_features(emails)
        assert result["response_length_mean"] == pytest.approx(4.0, abs=0.01)

    def test_vocabulary_richness_penalises_repeated_words(self):
        """'the the the': 1 unique / 3 total = 0.333."""
        from agents.style.feature_extractor import extract_features
        result = extract_features([_email("the the the")])
        assert result["vocabulary_richness"] == pytest.approx(1 / 3, abs=0.01)

    def test_capitalization_rate_all_lowercase(self):
        """All-lowercase body → rate = 0.0."""
        from agents.style.feature_extractor import extract_features
        result = extract_features([_email("hello world everyone")])
        assert result["capitalization_rate"] == pytest.approx(0.0, abs=0.01)

    def test_capitalization_rate_all_uppercase(self):
        """All-uppercase body → rate = 1.0."""
        from agents.style.feature_extractor import extract_features
        result = extract_features([_email("HELLO WORLD EVERYONE")])
        assert result["capitalization_rate"] == pytest.approx(1.0, abs=0.01)

    def test_greeting_frequency_detects_hi(self):
        """Email starting with 'Hi' → greeting_frequency = 1.0."""
        from agents.style.feature_extractor import extract_features
        result = extract_features([_email("Hi there, can you review this?")])
        assert result["greeting_frequency"] == pytest.approx(1.0, abs=0.01)

    def test_greeting_frequency_no_greeting(self):
        """Email not starting with greeting → greeting_frequency = 0.0."""
        from agents.style.feature_extractor import extract_features
        result = extract_features([_email("The contract has been reviewed.")])
        assert result["greeting_frequency"] == pytest.approx(0.0, abs=0.01)

    def test_closing_frequency_detects_thanks(self):
        """Email ending with 'Thanks' → closing_frequency = 1.0."""
        from agents.style.feature_extractor import extract_features
        result = extract_features([_email("Please send the report. Thanks")])
        assert result["closing_frequency"] == pytest.approx(1.0, abs=0.01)

    def test_closing_frequency_no_closing(self):
        """Email not ending with closing phrase → closing_frequency = 0.0."""
        from agents.style.feature_extractor import extract_features
        result = extract_features([_email("The schedule has been updated for tomorrow.")])
        assert result["closing_frequency"] == pytest.approx(0.0, abs=0.01)


# ──────────────────────────────────────────────
# Edge cases
# ──────────────────────────────────────────────

class TestEdgeCases:
    """Empty input, single email, empty body."""

    def test_empty_email_list_returns_dict_with_numeric_values(self):
        """Empty list → valid dict with numeric values (no crash)."""
        from agents.style.feature_extractor import extract_features
        result = extract_features([])
        assert isinstance(result, dict)
        assert len(result) >= 11
        for value in result.values():
            assert isinstance(value, (int, float))

    def test_single_email_works(self):
        from agents.style.feature_extractor import extract_features
        result = extract_features([_email("Hello, thanks for your help.")])
        assert len(result) >= 11

    def test_empty_body_does_not_crash(self):
        from agents.style.feature_extractor import extract_features
        result = extract_features([_email("")])
        assert len(result) >= 11
        for value in result.values():
            assert isinstance(value, (int, float))

    def test_sample_emails_fixture_works(self, sample_emails):
        """Standard 10-email corpus processes without error."""
        from agents.style.feature_extractor import extract_features
        result = extract_features(sample_emails)
        assert len(result) >= 11
