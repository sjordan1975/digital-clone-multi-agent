"""Tests for agents/fallback/calendar.py.

TDD=Full: calendar generation is deterministic — no LLM calls.

Contract:
  generate_calendar_link(employee_name) → URL string containing employee name
  generate_available_slots(n)           → list of n*2 slot strings (AM + PM per day)
                                          in 'YYYY-MM-DD HH:MM UTC' format,
                                          on business days only (Mon–Fri)
"""

import pytest
import re
from datetime import datetime, timezone


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestCalendarInterface:
    """Both functions are importable and callable."""

    def test_generate_link_importable(self):
        from agents.fallback.calendar import generate_calendar_link
        assert callable(generate_calendar_link)

    def test_generate_slots_importable(self):
        from agents.fallback.calendar import generate_available_slots
        assert callable(generate_available_slots)


# ──────────────────────────────────────────────
# generate_calendar_link
# ──────────────────────────────────────────────

class TestGenerateCalendarLink:
    """Returns a URL string that includes the employee name."""

    def test_returns_string(self):
        from agents.fallback.calendar import generate_calendar_link
        result = generate_calendar_link("allen-p")
        assert isinstance(result, str)

    def test_contains_employee_name(self):
        from agents.fallback.calendar import generate_calendar_link
        result = generate_calendar_link("allen-p")
        assert "allen-p" in result

    def test_different_employees_different_links(self):
        from agents.fallback.calendar import generate_calendar_link
        link_allen = generate_calendar_link("allen-p")
        link_other = generate_calendar_link("kay-mann")
        assert link_allen != link_other

    def test_looks_like_url(self):
        from agents.fallback.calendar import generate_calendar_link
        result = generate_calendar_link("allen-p")
        assert result.startswith("https://")


# ──────────────────────────────────────────────
# generate_available_slots
# ──────────────────────────────────────────────

class TestGenerateAvailableSlots:
    """Returns a list of slot strings for the next n business days."""

    def test_returns_list(self):
        from agents.fallback.calendar import generate_available_slots
        result = generate_available_slots(3)
        assert isinstance(result, list)

    def test_default_produces_slots(self):
        from agents.fallback.calendar import generate_available_slots
        result = generate_available_slots()
        assert len(result) > 0

    def test_n_days_produces_two_slots_per_day(self):
        from agents.fallback.calendar import generate_available_slots
        result = generate_available_slots(3)
        assert len(result) == 6  # AM + PM per day

    def test_one_day_produces_two_slots(self):
        from agents.fallback.calendar import generate_available_slots
        result = generate_available_slots(1)
        assert len(result) == 2

    def test_slots_are_strings(self):
        from agents.fallback.calendar import generate_available_slots
        for slot in generate_available_slots(2):
            assert isinstance(slot, str)

    def test_slots_match_datetime_format(self):
        """Slots must be parseable as 'YYYY-MM-DD HH:MM UTC'."""
        from agents.fallback.calendar import generate_available_slots
        pattern = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC$")
        for slot in generate_available_slots(2):
            assert pattern.match(slot), f"Slot '{slot}' does not match expected format"

    def test_slots_are_on_business_days(self):
        """All slots fall Monday–Friday (weekday < 5)."""
        from agents.fallback.calendar import generate_available_slots
        for slot in generate_available_slots(5):
            date_str = slot.split(" ")[0]
            date = datetime.strptime(date_str, "%Y-%m-%d")
            assert date.weekday() < 5, f"Slot '{slot}' falls on a weekend"

    def test_slots_are_in_future(self):
        from agents.fallback.calendar import generate_available_slots
        today = datetime.now(tz=timezone.utc).date()
        for slot in generate_available_slots(3):
            date_str = slot.split(" ")[0]
            slot_date = datetime.strptime(date_str, "%Y-%m-%d").date()
            assert slot_date > today, f"Slot '{slot}' is not in the future"

    def test_slots_are_unique(self):
        from agents.fallback.calendar import generate_available_slots
        slots = generate_available_slots(5)
        assert len(slots) == len(set(slots))
