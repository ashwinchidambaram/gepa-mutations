"""Convergence / stagnation detection."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from card_stamp.config import CardStampConfig


def check_convergence(
    stagnation_count: int,
    config: CardStampConfig,
    round_idx: int = 0,
) -> bool:
    """Check if optimization should terminate.

    Returns True if any termination condition is met:
    - Stagnation patience exceeded
    - Max rounds reached
    """
    if stagnation_count >= config.stagnation_patience:
        return True
    if round_idx >= config.max_rounds - 1:
        return True
    return False
