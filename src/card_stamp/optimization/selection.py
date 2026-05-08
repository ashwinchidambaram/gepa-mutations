"""Budget-aware UCB candidate selection."""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

from card_stamp.optimization.candidate import PromptCandidate

if TYPE_CHECKING:
    from card_stamp.config import CardStampConfig
    from card_stamp.optimization.pareto import ParetoFrontier


def select_candidate_budget_aware_ucb(
    frontier: ParetoFrontier,
    config: CardStampConfig,
    round_idx: int = 0,
    total_evals: int = 1,
) -> PromptCandidate:
    """Select a candidate using budget-aware UCB.

    UCB(c) = score_c + alpha * sqrt(log(N) / n_c) - lambda_B * max(0, tokens_c - B_t) - eta * variance_c

    Budget target rotates through config.budget_targets.
    """
    if not frontier.candidates:
        raise ValueError("Cannot select from empty frontier")

    if len(frontier.candidates) == 1:
        c = frontier.candidates[0]
        c.eval_count += 1
        return c

    # Current budget target (rotate through tiers)
    budget_idx = round_idx % len(config.budget_targets)
    current_budget = config.budget_targets[budget_idx]

    best_ucb = float("-inf")
    best_candidate = frontier.candidates[0]

    for c in frontier.candidates:
        n_c = max(c.eval_count, 1)
        exploration = config.ucb_alpha * math.sqrt(math.log(max(total_evals, 1)) / n_c)
        budget_penalty = config.budget_penalty_lambda * max(0, c.token_count - current_budget)
        variance_penalty = config.variance_eta * c.score_variance

        ucb = c.score_mean + exploration - budget_penalty - variance_penalty

        if ucb > best_ucb:
            best_ucb = ucb
            best_candidate = c

    best_candidate.eval_count += 1
    return best_candidate
