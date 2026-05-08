"""Tests for the rule-based mutation router."""

from __future__ import annotations

import pytest

from card_stamp.config import CardStampConfig
from card_stamp.optimization.beta import BetaState
from card_stamp.optimization.candidate import PromptCandidate
from card_stamp.optimization.pareto import ParetoFrontier
from card_stamp.routing.clusterer import FailureCluster
from card_stamp.routing.router import MutationRouter
from card_stamp.routing.signal_estimator import ComplexitySignals


@pytest.fixture
def config():
    return CardStampConfig(parallel_workers=1)


@pytest.fixture
def router(config):
    return MutationRouter(config)


@pytest.fixture
def base_candidate():
    return PromptCandidate(
        candidate_id="base",
        prompt="You are a helpful assistant. Think carefully.",
        token_count=100,
        score_mean=0.7,
    )


@pytest.fixture
def signals():
    return ComplexitySignals(
        output_entropy=0.5,
        failure_cluster_entropy=1.0,
        diagnostic_score_variance=0.05,
        noisy_screening=False,
    )


@pytest.fixture
def beta_state():
    return BetaState(global_beta=0.0005)


@pytest.fixture
def frontier(config):
    return ParetoFrontier(config)


class TestRouterDecisions:
    def test_format_cluster_routes_to_compress(self, router, base_candidate, signals, beta_state, frontier):
        """Format failures should route to compress."""
        cluster = FailureCluster(cluster_type="format", recurrence_count=3, estimated_severity=0.5)
        decision = router.decide(base_candidate, cluster, signals, beta_state, frontier)
        assert decision.mode == "compress"

    def test_label_normalization_routes_to_compress(self, router, base_candidate, signals, beta_state, frontier):
        """Label normalization failures should route to compress."""
        cluster = FailureCluster(cluster_type="label_normalization", recurrence_count=2, estimated_severity=0.3)
        decision = router.decide(base_candidate, cluster, signals, beta_state, frontier)
        assert decision.mode == "compress"

    def test_schema_cluster_routes_to_compress(self, router, base_candidate, signals, beta_state, frontier):
        """Schema failures should route to compress."""
        cluster = FailureCluster(cluster_type="schema", recurrence_count=2, estimated_severity=0.4)
        decision = router.decide(base_candidate, cluster, signals, beta_state, frontier)
        assert decision.mode == "compress"

    def test_reasoning_recurring_routes_to_expand(self, router, base_candidate, signals, beta_state, frontier):
        """Recurring reasoning failures should route to expand."""
        cluster = FailureCluster(cluster_type="reasoning", recurrence_count=3, estimated_severity=0.6)
        decision = router.decide(base_candidate, cluster, signals, beta_state, frontier)
        assert decision.mode == "expand"

    def test_evidence_recurring_routes_to_expand(self, router, base_candidate, signals, beta_state, frontier):
        """Recurring evidence failures should route to expand."""
        cluster = FailureCluster(cluster_type="evidence", recurrence_count=2, estimated_severity=0.4)
        decision = router.decide(base_candidate, cluster, signals, beta_state, frontier)
        assert decision.mode == "expand"

    def test_noisy_signal_low_severity_preserves(self, router, base_candidate, beta_state, frontier):
        """Noisy signal with low severity should preserve."""
        signals = ComplexitySignals(noisy_screening=True)
        cluster = FailureCluster(cluster_type="unknown", recurrence_count=1, estimated_severity=0.1)
        decision = router.decide(base_candidate, cluster, signals, beta_state, frontier)
        assert decision.mode == "preserve"

    def test_high_severity_long_prompt_reallocates(self, router, signals, beta_state, frontier):
        """Long prompt with high-severity non-format cluster -> reallocate."""
        base = PromptCandidate(
            candidate_id="long", prompt="x " * 100,
            token_count=100, score_mean=0.7,
        )
        cluster = FailureCluster(cluster_type="unknown", recurrence_count=3, estimated_severity=0.5)
        decision = router.decide(base, cluster, signals, beta_state, frontier)
        assert decision.mode == "reallocate"

    def test_disabled_compression_preserves(self, base_candidate, signals, beta_state, frontier):
        """When compression disabled, format clusters should preserve."""
        config = CardStampConfig(enable_compression_mutations=False, parallel_workers=1)
        router = MutationRouter(config)
        cluster = FailureCluster(cluster_type="format", recurrence_count=3, estimated_severity=0.5)
        decision = router.decide(base_candidate, cluster, signals, beta_state, frontier)
        assert decision.mode == "preserve"

    def test_disabled_expansion_preserves(self, base_candidate, signals, beta_state, frontier):
        """When expansion disabled, reasoning clusters should preserve."""
        config = CardStampConfig(enable_expansion_mutations=False, parallel_workers=1)
        router = MutationRouter(config)
        cluster = FailureCluster(cluster_type="reasoning", recurrence_count=3, estimated_severity=0.6)
        decision = router.decide(base_candidate, cluster, signals, beta_state, frontier)
        assert decision.mode == "preserve"

    def test_decision_includes_beta(self, router, base_candidate, signals, beta_state, frontier):
        """Decision should include the beta value used."""
        cluster = FailureCluster(cluster_type="format", recurrence_count=2, estimated_severity=0.4)
        decision = router.decide(base_candidate, cluster, signals, beta_state, frontier)
        assert decision.beta_used == beta_state.global_beta
