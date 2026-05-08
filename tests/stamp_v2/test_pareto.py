"""Tests for Pareto frontier utilities."""

from stamp_v2.optimization.pareto import (
    dominates,
    select_best_by_budget,
    select_shortest_near_best,
    update_pareto_frontier,
)
from stamp_v2.optimization.prompt_candidate import PromptCandidate


def _make_candidate(id: str, score: float, tokens: int) -> PromptCandidate:
    c = PromptCandidate(id=id, base_rules=["x"])
    c.score_mean = score
    c.token_count = tokens
    return c


class TestDominates:
    def test_higher_score_fewer_tokens(self):
        a = _make_candidate("a", 0.8, 100)
        b = _make_candidate("b", 0.7, 200)
        assert dominates(a, b)

    def test_same_score_fewer_tokens(self):
        a = _make_candidate("a", 0.8, 100)
        b = _make_candidate("b", 0.8, 200)
        assert dominates(a, b)

    def test_higher_score_same_tokens(self):
        a = _make_candidate("a", 0.9, 100)
        b = _make_candidate("b", 0.8, 100)
        assert dominates(a, b)

    def test_equal_does_not_dominate(self):
        a = _make_candidate("a", 0.8, 100)
        b = _make_candidate("b", 0.8, 100)
        assert not dominates(a, b)

    def test_tradeoff_no_domination(self):
        a = _make_candidate("a", 0.9, 200)  # Better score, more tokens
        b = _make_candidate("b", 0.7, 100)  # Worse score, fewer tokens
        assert not dominates(a, b)
        assert not dominates(b, a)


class TestUpdateParetoFrontier:
    def test_new_candidate_enters_frontier(self):
        existing = [_make_candidate("a", 0.7, 200)]
        new = [_make_candidate("b", 0.8, 100)]
        frontier = update_pareto_frontier(existing, new)
        assert len(frontier) == 1
        assert frontier[0].id == "b"

    def test_non_dominated_preserved(self):
        existing = [_make_candidate("a", 0.9, 300)]
        new = [_make_candidate("b", 0.7, 100)]
        frontier = update_pareto_frontier(existing, new)
        assert len(frontier) == 2

    def test_dominated_removed(self):
        existing = [
            _make_candidate("a", 0.7, 200),
            _make_candidate("b", 0.8, 100),
        ]
        new = [_make_candidate("c", 0.9, 80)]
        frontier = update_pareto_frontier(existing, new)
        # c dominates both a and b
        assert len(frontier) == 1
        assert frontier[0].id == "c"

    def test_empty_new_candidates(self):
        existing = [_make_candidate("a", 0.7, 200)]
        frontier = update_pareto_frontier(existing, [])
        assert len(frontier) == 1


class TestSelectBestByBudget:
    def test_selects_best_within_budget(self):
        frontier = [
            _make_candidate("small", 0.6, 50),
            _make_candidate("medium", 0.8, 200),
            _make_candidate("large", 0.9, 500),
        ]
        result = select_best_by_budget(frontier, [100, 300, 1000])
        assert result[100].id == "small"
        assert result[300].id == "medium"
        assert result[1000].id == "large"

    def test_no_candidate_fits_budget(self):
        frontier = [_make_candidate("big", 0.9, 500)]
        result = select_best_by_budget(frontier, [100])
        assert result[100] is None


class TestSelectShortestNearBest:
    def test_picks_shortest_within_delta(self):
        frontier = [
            _make_candidate("short", 0.88, 50),
            _make_candidate("long", 0.90, 500),
        ]
        result = select_shortest_near_best(frontier, delta=0.03)
        assert result.id == "short"

    def test_picks_best_when_delta_tight(self):
        frontier = [
            _make_candidate("short", 0.70, 50),
            _make_candidate("long", 0.90, 500),
        ]
        result = select_shortest_near_best(frontier, delta=0.01)
        assert result.id == "long"

    def test_empty_frontier(self):
        result = select_shortest_near_best([], delta=0.02)
        assert result is None
