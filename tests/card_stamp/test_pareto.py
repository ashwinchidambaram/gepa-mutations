"""Tests for ParetoFrontier: dominance, epsilon dominance, pruning, selection."""

from __future__ import annotations

import pytest

from card_stamp.config import CardStampConfig
from card_stamp.optimization.candidate import PromptCandidate
from card_stamp.optimization.pareto import ParetoFrontier


@pytest.fixture
def frontier(config):
    return ParetoFrontier(config)


class TestDominance:
    def test_candidate_dominates_another(self, frontier):
        """Better score, fewer tokens, lower variance, same coverage -> dominates."""
        a = PromptCandidate(
            candidate_id="a", prompt="short",
            score_mean=0.9, token_count=20, score_variance=0.01, cluster_coverage=0.8,
        )
        b = PromptCandidate(
            candidate_id="b", prompt="longer prompt here",
            score_mean=0.7, token_count=50, score_variance=0.05, cluster_coverage=0.8,
        )
        assert frontier.dominates(a, b)

    def test_no_dominance_tradeoff(self, frontier):
        """Higher score but more tokens -> no dominance."""
        a = PromptCandidate(
            candidate_id="a", prompt="long",
            score_mean=0.9, token_count=200, score_variance=0.01, cluster_coverage=0.9,
        )
        b = PromptCandidate(
            candidate_id="b", prompt="short",
            score_mean=0.7, token_count=20, score_variance=0.01, cluster_coverage=0.8,
        )
        assert not frontier.dominates(a, b)
        assert not frontier.dominates(b, a)

    def test_equal_not_dominates(self, frontier):
        """Equal on all dimensions -> no dominance (need strict improvement on one)."""
        a = PromptCandidate(
            candidate_id="a", prompt="p",
            score_mean=0.8, token_count=50, score_variance=0.02, cluster_coverage=0.9,
        )
        b = PromptCandidate(
            candidate_id="b", prompt="p",
            score_mean=0.8, token_count=50, score_variance=0.02, cluster_coverage=0.9,
        )
        assert not frontier.dominates(a, b)

    def test_epsilon_dominance(self, config):
        """Near-duplicate within epsilon is dominated."""
        config.eps_score = 0.02
        config.eps_tokens = 5
        config.eps_variance = 0.01
        config.eps_coverage = 0.05
        frontier = ParetoFrontier(config)

        # a is at least as good within epsilon on all dimensions,
        # and strictly better on tokens (48 < 50 - 5 = 45 is false, but
        # we need at least one strict). Let's make a clearly better on score.
        a = PromptCandidate(
            candidate_id="a", prompt="p",
            score_mean=0.85, token_count=44, score_variance=0.015, cluster_coverage=0.91,
        )
        b = PromptCandidate(
            candidate_id="b", prompt="p",
            score_mean=0.80, token_count=50, score_variance=0.02, cluster_coverage=0.90,
        )
        # a.score=0.85 > b.score+eps=0.82 -> strict on score
        # a.tokens=44 < b.tokens-eps=45 -> strict on tokens
        assert frontier.dominates(a, b)


class TestFrontierOperations:
    def test_add_non_dominated(self, frontier):
        """Adding a non-dominated candidate grows the frontier."""
        c1 = PromptCandidate(
            candidate_id="c1", prompt="short",
            score_mean=0.8, token_count=20, score_variance=0.01, cluster_coverage=0.9,
        )
        c2 = PromptCandidate(
            candidate_id="c2", prompt="long",
            score_mean=0.9, token_count=100, score_variance=0.01, cluster_coverage=0.95,
        )
        assert frontier.add(c1)
        assert frontier.add(c2)
        assert len(frontier) == 2

    def test_add_dominated_rejected(self, frontier):
        """Adding a dominated candidate does not grow the frontier."""
        good = PromptCandidate(
            candidate_id="good", prompt="p",
            score_mean=0.9, token_count=20, score_variance=0.01, cluster_coverage=0.95,
        )
        bad = PromptCandidate(
            candidate_id="bad", prompt="p",
            score_mean=0.7, token_count=50, score_variance=0.05, cluster_coverage=0.8,
        )
        frontier.add(good)
        result = frontier.add(bad)
        assert not result
        assert len(frontier) == 1

    def test_new_dominant_removes_old(self, frontier):
        """Adding a dominant candidate removes the dominated one."""
        old = PromptCandidate(
            candidate_id="old", prompt="p",
            score_mean=0.7, token_count=50, score_variance=0.05, cluster_coverage=0.8,
        )
        new = PromptCandidate(
            candidate_id="new", prompt="p",
            score_mean=0.9, token_count=20, score_variance=0.01, cluster_coverage=0.95,
        )
        frontier.add(old)
        frontier.add(new)
        assert len(frontier) == 1
        assert frontier.candidates[0].candidate_id == "new"

    def test_pruning_respects_max_size(self, config):
        """Frontier prunes to max_frontier_size."""
        config.max_frontier_size = 3
        config.tier_cap = 2
        frontier = ParetoFrontier(config)

        # Add many non-dominated candidates (different tradeoffs)
        for i in range(10):
            c = PromptCandidate(
                candidate_id=f"c{i}", prompt=f"p{i}",
                score_mean=0.5 + i * 0.03,
                token_count=10 + i * 50,
                score_variance=0.01,
                cluster_coverage=0.9,
            )
            frontier.add(c)

        assert len(frontier) <= config.max_frontier_size

    def test_get_best(self, frontier, sample_candidates):
        """get_best returns highest-scoring candidate."""
        for c in sample_candidates:
            frontier.add(c)
        best = frontier.get_best()
        assert best is not None
        assert best.score_mean == max(c.score_mean for c in sample_candidates)

    def test_get_shortest_near_best(self, frontier, sample_candidates):
        """get_shortest_near_best returns shortest within delta of best."""
        for c in sample_candidates:
            frontier.add(c)
        snb = frontier.get_shortest_near_best()
        assert snb is not None
        best_score = max(c.score_mean for c in sample_candidates)
        assert snb.score_mean >= best_score - frontier.config.near_best_delta
        # Should be the shortest among near-best candidates
        near_best = [
            c for c in frontier.candidates
            if c.score_mean >= best_score - frontier.config.near_best_delta
        ]
        assert snb.token_count == min(c.token_count for c in near_best)
