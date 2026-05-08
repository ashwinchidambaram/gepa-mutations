"""Tests for convergence detection."""

from __future__ import annotations

import pytest

from card_stamp.config import CardStampConfig
from card_stamp.optimization.convergence import check_convergence


@pytest.fixture
def config():
    return CardStampConfig(max_rounds=120, stagnation_patience=10)


class TestConvergence:
    def test_no_convergence_early(self, config):
        """No convergence when stagnation is low and rounds are early."""
        assert not check_convergence(stagnation_count=0, config=config, round_idx=5)

    def test_stagnation_triggers_convergence(self, config):
        """Convergence when stagnation_count >= stagnation_patience."""
        assert check_convergence(stagnation_count=10, config=config, round_idx=50)

    def test_max_rounds_triggers_convergence(self, config):
        """Convergence at max_rounds - 1."""
        assert check_convergence(stagnation_count=0, config=config, round_idx=119)

    def test_below_patience_no_convergence(self, config):
        """Just below patience should not converge."""
        assert not check_convergence(stagnation_count=9, config=config, round_idx=50)

    def test_custom_patience(self):
        """Custom patience values work."""
        config = CardStampConfig(stagnation_patience=3, max_rounds=100)
        assert not check_convergence(stagnation_count=2, config=config, round_idx=10)
        assert check_convergence(stagnation_count=3, config=config, round_idx=10)
