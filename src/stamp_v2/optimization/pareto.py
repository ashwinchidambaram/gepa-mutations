"""Pareto frontier utilities for STAMP-V2."""

from __future__ import annotations

from stamp_v2.optimization.prompt_candidate import PromptCandidate


def dominates(a: PromptCandidate, b: PromptCandidate) -> bool:
    """Check if candidate `a` Pareto-dominates candidate `b`.

    Domination: a is at least as good on all dimensions AND strictly
    better on at least one.

    Dimensions: score (higher=better), token_count (lower=better).
    """
    a_score = a.score_mean or 0.0
    b_score = b.score_mean or 0.0
    a_tokens = a.token_count or 0
    b_tokens = b.token_count or 0

    # At least as good on both
    score_ok = a_score >= b_score
    tokens_ok = a_tokens <= b_tokens

    if not (score_ok and tokens_ok):
        return False

    # Strictly better on at least one
    strictly_better = a_score > b_score or a_tokens < b_tokens
    return strictly_better


def update_pareto_frontier(
    frontier: list[PromptCandidate],
    new_candidates: list[PromptCandidate],
) -> list[PromptCandidate]:
    """Update Pareto frontier with new candidates.

    Returns a new frontier containing only non-dominated candidates.
    """
    combined = list(frontier) + list(new_candidates)

    # Filter to only candidates with scores
    scored = [c for c in combined if c.score_mean is not None]
    if not scored:
        return list(frontier)

    new_frontier = []
    for candidate in scored:
        is_dominated = any(
            dominates(other, candidate)
            for other in scored
            if other.id != candidate.id
        )
        if not is_dominated:
            new_frontier.append(candidate)

    # Deduplicate by ID
    seen_ids: set[str] = set()
    deduped = []
    for c in new_frontier:
        if c.id not in seen_ids:
            seen_ids.add(c.id)
            deduped.append(c)

    return deduped


def select_best_by_budget(
    frontier: list[PromptCandidate],
    budgets: list[int],
) -> dict[int, PromptCandidate | None]:
    """Select best candidate for each token budget.

    For each budget B, returns argmax score where token_count <= B.
    """
    result: dict[int, PromptCandidate | None] = {}

    for budget in budgets:
        eligible = [
            c for c in frontier
            if c.token_count is not None and c.token_count <= budget
        ]
        if eligible:
            result[budget] = max(eligible, key=lambda c: c.score_mean or 0.0)
        else:
            result[budget] = None

    return result


def select_shortest_near_best(
    frontier: list[PromptCandidate],
    delta: float = 0.02,
) -> PromptCandidate | None:
    """Select shortest prompt within delta of best score.

    Returns the prompt with fewest tokens among those scoring
    within `delta` of the best observed validation score.
    """
    scored = [c for c in frontier if c.score_mean is not None]
    if not scored:
        return None

    best_score = max(c.score_mean for c in scored)  # type: ignore
    eligible = [c for c in scored if (c.score_mean or 0.0) >= best_score - delta]

    if not eligible:
        return None

    return min(eligible, key=lambda c: c.token_count or float("inf"))
