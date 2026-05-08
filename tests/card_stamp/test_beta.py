"""Tests for adaptive beta (compression pressure) updates."""

from __future__ import annotations

import pytest

from card_stamp.config import CardStampConfig
from card_stamp.optimization.beta import BetaState, update_beta_state
from card_stamp.optimization.candidate import PromptCandidate


@pytest.fixture
def config():
    return CardStampConfig(
        initial_beta=0.0005,
        beta_min=0.0,
        beta_max=0.01,
        beta_update_rate=0.15,
    )


@pytest.fixture
def beta_state(config):
    return BetaState(global_beta=config.initial_beta)


class TestBetaUpdate:
    def test_initial_state(self, beta_state):
        """Initial beta state has global beta set."""
        assert beta_state.global_beta == 0.0005
        assert beta_state.beta_by_cluster_type == {}
        assert beta_state.history == []

    def test_no_results_no_change(self, beta_state, config):
        """No validated results -> no beta change."""
        original = beta_state.global_beta
        updated = update_beta_state(beta_state, [], [], config)
        assert updated.global_beta == original

    def test_expansion_success_reduces_beta(self, beta_state, config):
        """Successful expansions should reduce beta for that cluster type."""
        # Create fake validated results with expansion success
        results = [
            PromptCandidate(
                prompt="expanded",
                mutation_type="expand",
                score_mean=0.8,
                metadata={"cluster_type": "reasoning"},
            ),
        ]
        updated = update_beta_state(beta_state, results, [], config)
        # Beta for reasoning should decrease (multiply by 0.85)
        assert "reasoning" in updated.beta_by_cluster_type
        assert updated.beta_by_cluster_type["reasoning"] < 0.0005

    def test_compression_success_increases_beta(self, beta_state, config):
        """Successful compressions should increase beta for that cluster type."""
        results = [
            PromptCandidate(
                prompt="compressed",
                mutation_type="compress",
                score_mean=0.8,
                metadata={"cluster_type": "format"},
            ),
        ]
        updated = update_beta_state(beta_state, results, [], config)
        assert "format" in updated.beta_by_cluster_type
        assert updated.beta_by_cluster_type["format"] > 0.0005

    def test_beta_clamped_to_bounds(self, config):
        """Beta should never exceed beta_max or go below beta_min."""
        state = BetaState(global_beta=0.009)
        state.beta_by_cluster_type["format"] = 0.009

        # Many compression successes should try to push beta up
        results = [
            PromptCandidate(
                prompt=f"c{i}",
                mutation_type="compress",
                score_mean=0.9,
                metadata={"cluster_type": "format"},
            )
            for i in range(10)
        ]

        for _ in range(20):
            state = update_beta_state(state, results, [], config)

        assert state.beta_by_cluster_type["format"] <= config.beta_max
        assert state.global_beta <= config.beta_max

    def test_beta_does_not_go_negative(self, config):
        """Beta should never go below beta_min (0)."""
        state = BetaState(global_beta=0.0001)
        state.beta_by_cluster_type["reasoning"] = 0.0001

        # Many expansion successes should try to reduce beta
        results = [
            PromptCandidate(
                prompt=f"e{i}",
                mutation_type="expand",
                score_mean=0.9,
                metadata={"cluster_type": "reasoning"},
            )
            for i in range(10)
        ]

        for _ in range(50):
            state = update_beta_state(state, results, [], config)

        assert state.beta_by_cluster_type["reasoning"] >= config.beta_min
        assert state.global_beta >= config.beta_min

    def test_history_grows(self, beta_state, config):
        """Each update appends to history."""
        results = [
            PromptCandidate(
                prompt="x", mutation_type="expand",
                score_mean=0.8, metadata={"cluster_type": "reasoning"},
            ),
        ]
        for _ in range(3):
            beta_state = update_beta_state(beta_state, results, [], config)
        assert len(beta_state.history) == 3

    def test_get_beta_for_cluster_fallback(self, beta_state):
        """get_beta_for_cluster falls back to global when cluster type not set."""
        assert beta_state.get_beta_for_cluster("unknown") == beta_state.global_beta
        beta_state.beta_by_cluster_type["format"] = 0.003
        assert beta_state.get_beta_for_cluster("format") == 0.003
