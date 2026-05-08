"""Tests for budget-aware UCB selection."""

from stamp_v2.optimization.budget_selection import budget_aware_ucb, select_candidate
from stamp_v2.optimization.prompt_candidate import PromptCandidate


def _make_candidate(id: str, score: float, tokens: int, evals: int = 1) -> PromptCandidate:
    c = PromptCandidate(id=id, base_rules=["x"])
    c.score_mean = score
    c.token_count = tokens
    c.eval_count = evals
    return c


class TestBudgetAwareUCB:
    def test_penalizes_over_budget(self):
        c = _make_candidate("a", 0.8, 300, evals=5)
        # Under budget: no penalty
        score_under = budget_aware_ucb(c, budget=500, total_evals=10)
        # Over budget: penalty applied
        score_over = budget_aware_ucb(c, budget=100, total_evals=10)
        assert score_under > score_over

    def test_exploration_bonus_for_less_evaluated(self):
        often = _make_candidate("often", 0.8, 100, evals=50)
        rarely = _make_candidate("rarely", 0.8, 100, evals=1)
        score_often = budget_aware_ucb(often, budget=200, total_evals=100)
        score_rarely = budget_aware_ucb(rarely, budget=200, total_evals=100)
        assert score_rarely > score_often

    def test_higher_score_preferred(self):
        good = _make_candidate("good", 0.9, 100, evals=5)
        bad = _make_candidate("bad", 0.5, 100, evals=5)
        assert budget_aware_ucb(good, 200, 10) > budget_aware_ucb(bad, 200, 10)


class TestSelectCandidate:
    def test_rotates_through_budgets(self):
        frontier = [
            _make_candidate("small", 0.7, 50, evals=5),
            _make_candidate("large", 0.9, 500, evals=5),
        ]
        budgets = [100, 1000]

        # Step 0 targets budget=100, should prefer small
        selected_0 = select_candidate(frontier, budgets, step=0, total_evals=10)
        # Step 1 targets budget=1000, should prefer large
        selected_1 = select_candidate(frontier, budgets, step=1, total_evals=10)

        assert selected_0.id == "small"
        assert selected_1.id == "large"

    def test_single_candidate(self):
        frontier = [_make_candidate("only", 0.8, 100)]
        selected = select_candidate(frontier, [100], step=0, total_evals=5)
        assert selected.id == "only"
