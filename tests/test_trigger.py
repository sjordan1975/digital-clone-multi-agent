"""Tests for agents/fallback/trigger.py.

TDD=Full: trigger detection is deterministic — no LLM calls.

Trigger contract:
  - Returns None when no condition is met
  - Priority: system_error > user_request > low_confidence > uncertainty
  - system_error:    any non-None error argument
  - user_request:    query_intent == 'booking' (set by LLM classifier upstream)
  - low_confidence:  final_score is not None and final_score < threshold (default 0.75)
  - uncertainty:     query contains multiple hedging phrases (reuses confidence scorer phrases)
  - Configurable threshold
"""

import pytest


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestTriggerInterface:
    """detect_trigger and constants are importable."""

    def test_function_importable(self):
        from agents.fallback.trigger import detect_trigger
        assert callable(detect_trigger)

    def test_default_threshold_exported(self):
        from agents.fallback.trigger import DEFAULT_THRESHOLD
        assert DEFAULT_THRESHOLD == 0.75

    def test_returns_none_or_string(self):
        from agents.fallback.trigger import detect_trigger
        result = detect_trigger("What is machine learning?", final_score=0.9)
        assert result is None or isinstance(result, str)


# ──────────────────────────────────────────────
# No trigger
# ──────────────────────────────────────────────

class TestNoTrigger:
    """Returns None when no condition is met."""

    def test_high_score_no_trigger(self):
        from agents.fallback.trigger import detect_trigger
        assert detect_trigger("What is machine learning?", final_score=0.9) is None

    def test_at_threshold_no_trigger(self):
        """Score exactly at threshold (0.75) should deliver, not fallback."""
        from agents.fallback.trigger import detect_trigger
        assert detect_trigger("What is TCP/IP?", final_score=0.75) is None

    def test_no_score_no_error_no_intent_no_trigger(self):
        from agents.fallback.trigger import detect_trigger
        assert detect_trigger("Tell me about algorithms.") is None

    def test_neutral_query_no_trigger(self):
        from agents.fallback.trigger import detect_trigger
        result = detect_trigger("Explain gradient descent.", final_score=0.85)
        assert result is None


# ──────────────────────────────────────────────
# system_error
# ──────────────────────────────────────────────

class TestSystemError:
    """Any non-None error triggers system_error."""

    def test_exception_triggers_system_error(self):
        from agents.fallback.trigger import detect_trigger
        result = detect_trigger("Some query.", error=RuntimeError("timeout"))
        assert result == "system_error"

    def test_any_exception_type_triggers(self):
        from agents.fallback.trigger import detect_trigger
        assert detect_trigger("query", error=ValueError("bad input")) == "system_error"

    def test_system_error_overrides_low_score(self):
        """system_error takes priority over low_confidence."""
        from agents.fallback.trigger import detect_trigger
        result = detect_trigger("query", final_score=0.2, error=RuntimeError("fail"))
        assert result == "system_error"

    def test_system_error_overrides_user_request(self):
        from agents.fallback.trigger import detect_trigger
        result = detect_trigger("query", query_intent="booking", error=RuntimeError("fail"))
        assert result == "system_error"


# ──────────────────────────────────────────────
# user_request
# ──────────────────────────────────────────────

class TestUserRequest:
    """query_intent='booking' triggers user_request.

    The LLM classifier is the single source of truth for booking intent.
    detect_trigger does not perform phrase matching — it reads intent from state.
    """

    def test_booking_intent_triggers_user_request(self):
        from agents.fallback.trigger import detect_trigger
        assert detect_trigger("Can I schedule a call?", query_intent="booking") == "user_request"

    def test_booking_intent_with_no_score(self):
        """Booking triggers user_request even when evaluation never ran."""
        from agents.fallback.trigger import detect_trigger
        assert detect_trigger("Let's set up a meeting.", query_intent="booking") == "user_request"

    def test_booking_intent_overrides_low_confidence(self):
        """user_request takes priority over low_confidence."""
        from agents.fallback.trigger import detect_trigger
        result = detect_trigger("schedule a call", final_score=0.2, query_intent="booking")
        assert result == "user_request"

    def test_no_intent_does_not_trigger_user_request(self):
        """Without query_intent='booking', no user_request fires — even with booking phrases."""
        from agents.fallback.trigger import detect_trigger
        result = detect_trigger("Can I schedule a call?", final_score=0.9)
        assert result != "user_request"

    def test_non_booking_intent_does_not_trigger_user_request(self):
        from agents.fallback.trigger import detect_trigger
        result = detect_trigger("What is ML?", query_intent="knowledge", final_score=0.9)
        assert result != "user_request"


# ──────────────────────────────────────────────
# low_confidence
# ──────────────────────────────────────────────

class TestLowConfidence:
    """final_score below threshold triggers low_confidence."""

    def test_below_threshold_triggers(self):
        from agents.fallback.trigger import detect_trigger
        assert detect_trigger("query", final_score=0.74) == "low_confidence"

    def test_well_below_threshold_triggers(self):
        from agents.fallback.trigger import detect_trigger
        assert detect_trigger("query", final_score=0.3) == "low_confidence"

    def test_none_score_does_not_trigger(self):
        """No score provided means evaluation didn't run — not a low_confidence case."""
        from agents.fallback.trigger import detect_trigger
        result = detect_trigger("query", final_score=None)
        assert result != "low_confidence"

    def test_custom_threshold(self):
        from agents.fallback.trigger import detect_trigger
        assert detect_trigger("query", final_score=0.7, threshold=0.8) == "low_confidence"

    def test_custom_threshold_no_trigger(self):
        from agents.fallback.trigger import detect_trigger
        assert detect_trigger("query", final_score=0.7, threshold=0.6) is None


# ──────────────────────────────────────────────
# uncertainty
# ──────────────────────────────────────────────

class TestUncertainty:
    """Query with multiple hedging phrases triggers uncertainty."""

    def test_single_hedging_phrase_no_trigger(self):
        """One hedging phrase is normal human language — not a trigger."""
        from agents.fallback.trigger import detect_trigger
        result = detect_trigger("I think gradient descent works?")
        assert result != "uncertainty"

    def test_multiple_hedging_phrases_triggers(self):
        from agents.fallback.trigger import detect_trigger
        result = detect_trigger("I'm not sure, maybe it could be related to this topic?")
        assert result == "uncertainty"

    def test_uncertainty_is_lowest_priority(self):
        """uncertainty fires only if no higher-priority condition is met."""
        from agents.fallback.trigger import detect_trigger
        # Low score + hedging → low_confidence wins
        result = detect_trigger(
            "I think maybe this is unclear?",
            final_score=0.3,
        )
        assert result == "low_confidence"

    @pytest.mark.parametrize("query", [
        "I'm not sure, maybe it could be something?",
        "Perhaps this might be unclear to me.",
        "I don't know, possibly it is uncertain.",
    ])
    def test_parametrized_uncertain_queries(self, query):
        from agents.fallback.trigger import detect_trigger
        result = detect_trigger(query)
        assert result == "uncertainty"
