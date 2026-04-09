"""Incremental style learning for the Digital Clone system.

Updates a style profile using exponential weighted averaging as new
email batches arrive, without reprocessing the full corpus.

Formula (per feature):
    updated = (1 - α) × current + α × new

Where α (alpha) controls the learning rate:
    α = 0.3  →  70% historical, 30% new  (default — stable)
    α → 1.0  →  fast adaptation, more volatile
    α → 0.0  →  frozen profile, ignores new data

This mirrors how streaming systems update statistics incrementally:
the profile converges toward the true mean as more batches arrive,
without ever needing to hold all emails in memory at once.
"""


def incremental_update(
    current_features: dict,
    new_features: dict,
    alpha: float = 0.3,
) -> dict:
    """Update a style feature profile with a new batch using weighted averaging.

    Applies (1 - α) × current + α × new independently to each feature value.
    If a key is present in current_features but missing from new_features,
    the current value is preserved unchanged (equivalent to α=0 for that key).

    Args:
        current_features: Existing style feature dict (11 scalar floats).
        new_features: Features extracted from the new email batch.
        alpha: Learning rate in [0, 1]. Default 0.3 (30% new, 70% historical).

    Returns:
        Updated feature dict with the same keys as current_features.

    Raises:
        ValueError: If alpha is outside [0, 1].
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    return {
        key: (1 - alpha) * current_val + alpha * new_features.get(key, current_val)
        for key, current_val in current_features.items()
    }
