"""Tests for agents/style_agent.py — ChatStyleAgent.

TDD=Partial: Tests cover interface, structure, and orchestration logic
using synthetic EmailMessage instances. Real Enron data loading is tested
separately in test_email_loader.py.

ChatStyleAgent orchestrates:
  T1.1 (email loading) + T1.2 (feature extraction) +
  T1.3 (embedding) + T1.4 (incremental update)

Returning a StyleProfile after processing a list of EmailMessages.
"""

import inspect

import pytest

from tests.conftest import build_valid_email_message


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _formal_email(**overrides):
    """EmailMessage with formal, structured body."""
    return build_valid_email_message(
        body=(
            "Dear Team, I am writing to provide an update on the current status "
            "of the pipeline. Please review the attached report at your earliest "
            "convenience and provide your feedback. Thank you for your attention. "
            "Best regards."
        ),
        **overrides,
    )


def _casual_email(**overrides):
    """EmailMessage with short, casual body."""
    return build_valid_email_message(
        body="hey! got it, thanks!!",
        **overrides,
    )


FORMAL_EMAILS = [_formal_email() for _ in range(5)]
CASUAL_EMAILS = [_casual_email() for _ in range(5)]


# ──────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────

class TestChatStyleAgentInterface:
    """ChatStyleAgent is importable with correct constructor signature."""

    def test_class_importable(self):
        from agents.style_agent import ChatStyleAgent
        assert callable(ChatStyleAgent)

    def test_constructor_requires_employee(self):
        import inspect
        from agents.style_agent import ChatStyleAgent
        params = inspect.signature(ChatStyleAgent.__init__).parameters
        assert "employee" in params

    def test_default_alpha_is_0_3(self):
        from agents.style_agent import ChatStyleAgent
        params = inspect.signature(ChatStyleAgent.__init__).parameters
        assert params["alpha"].default == pytest.approx(0.3)

    def test_default_batch_size_is_100(self):
        from agents.style_agent import ChatStyleAgent
        params = inspect.signature(ChatStyleAgent.__init__).parameters
        assert params["batch_size"].default == 100

    def test_has_build_profile_method(self):
        from agents.style_agent import ChatStyleAgent
        assert callable(getattr(ChatStyleAgent, "build_profile", None))

    def test_has_update_profile_method(self):
        from agents.style_agent import ChatStyleAgent
        assert callable(getattr(ChatStyleAgent, "update_profile", None))


# ──────────────────────────────────────────────
# build_profile
# ──────────────────────────────────────────────

class TestBuildProfile:
    """build_profile orchestrates extraction, embedding, and returns StyleProfile."""

    def test_returns_style_profile(self, sample_emails):
        from agents.style_agent import ChatStyleAgent
        from models import StyleProfile
        agent = ChatStyleAgent(employee="allen-p")
        result = agent.build_profile(sample_emails)
        assert isinstance(result, StyleProfile)

    def test_employee_name_set_correctly(self, sample_emails):
        from agents.style_agent import ChatStyleAgent
        agent = ChatStyleAgent(employee="kay-mann")
        profile = agent.build_profile(sample_emails)
        assert profile.employee_name == "kay-mann"

    def test_profile_has_11_features(self, sample_emails):
        from agents.style_agent import ChatStyleAgent
        agent = ChatStyleAgent(employee="allen-p")
        profile = agent.build_profile(sample_emails)
        assert len(profile.style_features) == 11

    def test_embedding_has_11_dimensions(self, sample_emails):
        from agents.style.embedder import STYLE_EMBEDDING_DIM
        from agents.style_agent import ChatStyleAgent
        agent = ChatStyleAgent(employee="allen-p")
        profile = agent.build_profile(sample_emails)
        assert len(profile.style_embedding) == STYLE_EMBEDDING_DIM

    def test_last_updated_is_set(self, sample_emails):
        from agents.style_agent import ChatStyleAgent
        agent = ChatStyleAgent(employee="allen-p")
        profile = agent.build_profile(sample_emails)
        assert profile.last_updated is not None

    def test_empty_emails_raises(self):
        from agents.style_agent import ChatStyleAgent
        agent = ChatStyleAgent(employee="allen-p")
        with pytest.raises(ValueError, match="empty"):
            agent.build_profile([])

    def test_single_email_works(self):
        """Handles edge case: fewer emails than batch_size."""
        from agents.style_agent import ChatStyleAgent
        agent = ChatStyleAgent(employee="allen-p", batch_size=100)
        profile = agent.build_profile([_formal_email()])
        assert len(profile.style_features) == 11

    def test_multi_batch_completes(self, sample_emails):
        """When batch_size < len(emails), multiple batches are processed."""
        from agents.style_agent import ChatStyleAgent
        agent = ChatStyleAgent(employee="allen-p", batch_size=3)
        profile = agent.build_profile(sample_emails)
        assert len(profile.style_features) == 11

    def test_profile_stored_on_instance(self, sample_emails):
        """build_profile stores the result so update_profile can access it."""
        from agents.style_agent import ChatStyleAgent
        agent = ChatStyleAgent(employee="allen-p")
        profile = agent.build_profile(sample_emails)
        assert agent._profile is profile

    def test_build_profile_is_deterministic(self, sample_emails):
        """Same emails produce the same profile."""
        from agents.style_agent import ChatStyleAgent
        agent1 = ChatStyleAgent(employee="allen-p")
        agent2 = ChatStyleAgent(employee="allen-p")
        p1 = agent1.build_profile(sample_emails)
        p2 = agent2.build_profile(sample_emails)
        for key in p1.style_features:
            assert p1.style_features[key] == pytest.approx(p2.style_features[key])


# ──────────────────────────────────────────────
# update_profile
# ──────────────────────────────────────────────

class TestUpdateProfile:
    """update_profile incrementally updates the existing StyleProfile."""

    def test_update_without_build_raises(self):
        from agents.style_agent import ChatStyleAgent
        agent = ChatStyleAgent(employee="allen-p")
        with pytest.raises(RuntimeError):
            agent.update_profile([_formal_email()])

    def test_update_returns_style_profile(self, sample_emails):
        from agents.style_agent import ChatStyleAgent
        from models import StyleProfile
        agent = ChatStyleAgent(employee="allen-p")
        agent.build_profile(sample_emails)
        result = agent.update_profile([_casual_email()])
        assert isinstance(result, StyleProfile)

    def test_update_changes_features(self):
        """Updating with stylistically different emails shifts the features."""
        from agents.style_agent import ChatStyleAgent
        agent = ChatStyleAgent(employee="allen-p", alpha=0.5)
        original_profile = agent.build_profile(FORMAL_EMAILS)
        original_features = dict(original_profile.style_features)

        agent.update_profile(CASUAL_EMAILS)
        updated_features = agent._profile.style_features

        # At least one feature should change measurably
        changed = any(
            abs(updated_features[k] - original_features[k]) > 1e-9
            for k in original_features
        )
        assert changed, "update_profile should change at least one feature"

    def test_update_stores_updated_profile(self, sample_emails):
        """After update, instance._profile reflects new state."""
        from agents.style_agent import ChatStyleAgent
        agent = ChatStyleAgent(employee="allen-p")
        agent.build_profile(sample_emails)
        updated = agent.update_profile([_formal_email()])
        assert agent._profile is updated

    def test_update_preserves_employee_name(self, sample_emails):
        from agents.style_agent import ChatStyleAgent
        agent = ChatStyleAgent(employee="allen-p")
        agent.build_profile(sample_emails)
        updated = agent.update_profile([_formal_email()])
        assert updated.employee_name == "allen-p"


# ──────────────────────────────────────────────
# Configurability
# ──────────────────────────────────────────────

class TestConfigurability:
    """Alpha and batch_size are respected during profile building."""

    def test_alpha_zero_frozen_on_update(self, sample_emails):
        """α=0 means updates have no effect — profile is frozen."""
        from agents.style_agent import ChatStyleAgent
        agent = ChatStyleAgent(employee="allen-p", alpha=0.0)
        original = agent.build_profile(sample_emails)
        original_features = dict(original.style_features)

        agent.update_profile(CASUAL_EMAILS)
        updated_features = agent._profile.style_features

        for key in original_features:
            assert updated_features[key] == pytest.approx(original_features[key])

    def test_custom_batch_size_produces_valid_profile(self, sample_emails):
        """batch_size=2 processes sample_emails in 5 batches — profile is still valid."""
        from agents.style_agent import ChatStyleAgent
        agent = ChatStyleAgent(employee="allen-p", batch_size=2)
        profile = agent.build_profile(sample_emails)
        assert len(profile.style_features) == 11
        assert len(profile.style_embedding) == 11

    def test_large_batch_size_matches_single_batch(self, sample_emails):
        """If batch_size >= len(emails), behavior is identical to single-batch processing."""
        from agents.style_agent import ChatStyleAgent
        from agents.style.feature_extractor import extract_features
        from agents.style.embedder import embed_style_features

        agent = ChatStyleAgent(employee="allen-p", batch_size=1000)
        profile = agent.build_profile(sample_emails)

        # Direct single-batch computation
        expected_features = extract_features(sample_emails)
        for key in expected_features:
            assert profile.style_features[key] == pytest.approx(expected_features[key])
