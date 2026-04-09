"""ChatStyleAgent — orchestrates the style learning pipeline.

Coordinates Phase 1 components:
  - feature_extractor: extract 11 style features from EmailMessage bodies
  - embedder:          min-max scale + L2 normalize features → 11-dim vector
  - incremental:       weighted averaging to update features across batches

Usage:
    agent = ChatStyleAgent(employee="allen-p", alpha=0.3, batch_size=100)
    profile = agent.build_profile(emails)       # initial build
    profile = agent.update_profile(new_emails)  # incremental update

The agent processes emails in batches to support incremental learning:
  - Batch 1 becomes the initial feature estimate.
  - Each subsequent batch is folded in via the weighted average formula:
        updated = (1 - α) × current + α × new
  - This keeps memory footprint constant regardless of corpus size.
"""

from datetime import datetime, timezone

from models import EmailMessage, StyleProfile
from agents.style.embedder import embed_style_features
from agents.style.feature_extractor import extract_features
from agents.style.incremental import incremental_update


class ChatStyleAgent:
    """Learns and maintains a StyleProfile for a given employee.

    Args:
        employee: Employee identifier (e.g., "allen-p").
        alpha: Incremental learning rate in [0, 1]. Default 0.3 (30% new data,
               70% historical). α=0 freezes the profile; α=1 replaces it entirely.
        batch_size: Number of emails per processing batch. Controls the granularity
                    of incremental averaging across the corpus.
    """

    def __init__(
        self,
        employee: str,
        alpha: float = 0.3,
        batch_size: int = 100,
    ) -> None:
        self.employee = employee
        self.alpha = alpha
        self.batch_size = batch_size
        self._profile: StyleProfile | None = None

    def build_profile(self, emails: list[EmailMessage]) -> StyleProfile:
        """Build a StyleProfile from scratch using a list of EmailMessages.

        Splits emails into batches of size `batch_size`. The first batch
        initializes the feature profile; subsequent batches are folded in
        via incremental weighted averaging.

        Args:
            emails: List of EmailMessage instances to learn style from.

        Returns:
            A StyleProfile with 11 style features and an 11-dim embedding.

        Raises:
            ValueError: If emails is empty.
        """
        if not emails:
            raise ValueError("Cannot build profile from empty email list")

        batches = [
            emails[i : i + self.batch_size]
            for i in range(0, len(emails), self.batch_size)
        ]

        current_features = extract_features(batches[0])
        for batch in batches[1:]:
            new_features = extract_features(batch)
            current_features = incremental_update(
                current_features, new_features, alpha=self.alpha
            )

        self._profile = self._make_profile(current_features)
        return self._profile

    def update_profile(self, new_emails: list[EmailMessage]) -> StyleProfile:
        """Incrementally update the existing profile with new emails.

        Uses the configured alpha to blend new features with the current profile.
        Allows the profile to adapt to new data without reprocessing the full corpus.

        Args:
            new_emails: New EmailMessage instances to incorporate.

        Returns:
            Updated StyleProfile.

        Raises:
            RuntimeError: If build_profile() has not been called yet.
            ValueError: If new_emails is empty.
        """
        if self._profile is None:
            raise RuntimeError(
                "No profile exists. Call build_profile() first to initialize the profile."
            )
        if not new_emails:
            raise ValueError("Cannot update profile from empty email list")

        new_features = extract_features(new_emails)
        updated_features = incremental_update(
            self._profile.style_features, new_features, alpha=self.alpha
        )

        self._profile = self._make_profile(updated_features)
        return self._profile

    def _make_profile(self, features: dict) -> StyleProfile:
        """Build a StyleProfile from a feature dict."""
        return StyleProfile(
            employee_name=self.employee,
            style_features=features,
            style_embedding=embed_style_features(features),
            last_updated=datetime.now(timezone.utc),
        )
