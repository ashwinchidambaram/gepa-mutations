"""Budget-aware candidate selection for STAMP-V2."""

from __future__ import annotations

import math

from stamp_v2.optimization.prompt_candidate import PromptCandidate


def budget_aware_ucb(
    candidate: PromptCandidate,
    budget: int,
    total_evals: int,
    alpha: float = 0.2,
    lambda_t: float = 0.001,
) -> float:
    """Compute budget-aware UCB score for candidate selection.

    UCB(p; B) = S_hat(p) - λ_t * max(0, T(p) - B) + α * sqrt(log(N) / n_p)

    Args:
        candidate: Prompt candidate to score.
        budget: Target token budget for this selection step.
        total_evals: Total evaluations so far.
        alpha: Exploration weight.
        lambda_t: Budget overflow penalty weight.

    Returns:
        UCB score (higher = should explore/exploit this candidate).
    """
    score = candidate.score_mean or 0.0
    tokens = candidate.token_count or 1
    evals = max(candidate.eval_count, 1)

    # Penalty for exceeding budget
    overflow_penalty = lambda_t * max(0, tokens - budget)

    # Exploration bonus (UCB1)
    exploration = alpha * math.sqrt(math.log(max(total_evals, 2)) / evals)

    return score - overflow_penalty + exploration


def select_candidate(
    frontier: list[PromptCandidate],
    budgets: list[int],
    step: int,
    total_evals: int,
    alpha: float = 0.2,
    lambda_t: float = 0.001,
) -> PromptCandidate:
    """Select candidate from frontier using budget-rotating UCB.

    Rotates through target budgets each round to ensure all parts of the
    Pareto frontier get explored.

    Args:
        frontier: Current Pareto frontier candidates.
        budgets: List of token budgets to rotate through.
        step: Current optimization step (for rotation).
        total_evals: Total evaluations so far.
        alpha: UCB exploration weight.
        lambda_t: Budget overflow penalty weight.

    Returns:
        Selected candidate for this round.
    """
    if not frontier:
        raise ValueError("Cannot select from empty frontier")

    if len(frontier) == 1:
        return frontier[0]

    # Rotate through budgets
    budget = budgets[step % len(budgets)]

    return max(
        frontier,
        key=lambda c: budget_aware_ucb(c, budget, total_evals, alpha, lambda_t),
    )
