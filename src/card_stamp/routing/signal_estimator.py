"""Complexity signal estimation for routing decisions."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from card_stamp.optimization.beta import BetaState
    from card_stamp.optimization.candidate import PromptCandidate
    from card_stamp.optimization.pareto import ParetoFrontier
    from card_stamp.routing.clusterer import ExecutionResult, FailureCluster


class ComplexitySignals(BaseModel):
    """Signals used by the mutation router to decide actions."""

    output_entropy: float = 0.0
    failure_cluster_entropy: float = 0.0
    diagnostic_score_variance: float = 0.0
    compression_sensitivity: float = 0.0
    marginal_token_utility: float | None = None
    best_short_prompt_score: float | None = None
    best_long_prompt_score: float | None = None
    token_utility_curve: list[tuple[int, float]] = Field(default_factory=list)
    noisy_screening: bool = False
    recommended_diagnostic_size: int = 32


class ComplexitySignalEstimator:
    """Computes complexity signals for the mutation router.

    V1: Uses cheap proxies computed from diagnostic results and frontier state.
    No LLM calls — only heuristic computation.
    """

    def estimate(
        self,
        base_candidate: PromptCandidate,
        diagnostic_results: list[ExecutionResult],
        clusters: list[FailureCluster],
        frontier: ParetoFrontier,
        beta_state: BetaState,
    ) -> ComplexitySignals:
        """Compute complexity signals from current state."""
        scores = [r.score for r in diagnostic_results]

        # Output entropy: low = constrained output space
        output_entropy = self._compute_output_entropy(diagnostic_results)

        # Failure cluster entropy: high = many different failure types
        cluster_entropy = self._compute_cluster_entropy(clusters)

        # Diagnostic score variance
        score_variance = self._compute_variance(scores)

        # Marginal token utility from frontier
        marginal_util = self._compute_marginal_token_utility(frontier)

        # Token utility curve from frontier candidates
        token_curve = self._build_token_curve(frontier)

        # Best short and long prompt scores from frontier
        best_short = None
        best_long = None
        if frontier.candidates:
            short_candidates = [c for c in frontier.candidates if c.token_count <= 64]
            long_candidates = [c for c in frontier.candidates if c.token_count > 128]
            if short_candidates:
                best_short = max(c.score_mean for c in short_candidates)
            if long_candidates:
                best_long = max(c.score_mean for c in long_candidates)

        # Noisy screening detection
        noisy = score_variance > 0.1

        # Recommended diagnostic size
        rec_size = 32
        if noisy:
            rec_size = 48
        if score_variance > 0.15:
            rec_size = 64

        return ComplexitySignals(
            output_entropy=output_entropy,
            failure_cluster_entropy=cluster_entropy,
            diagnostic_score_variance=score_variance,
            compression_sensitivity=0.0,  # Computed via probe (every 5 rounds)
            marginal_token_utility=marginal_util,
            best_short_prompt_score=best_short,
            best_long_prompt_score=best_long,
            token_utility_curve=token_curve,
            noisy_screening=noisy,
            recommended_diagnostic_size=rec_size,
        )

    def _compute_output_entropy(self, results: list) -> float:
        """Compute entropy of output distribution (proxy: unique predictions / total)."""
        if not results:
            return 0.0
        predictions = [r.prediction for r in results]
        unique = len(set(predictions))
        total = len(predictions)
        if total == 0 or unique == 0:
            return 0.0
        # Normalized entropy: 0 = all same, 1 = all different
        p = unique / total
        if p <= 0 or p >= 1:
            return 0.0
        return -p * math.log2(p) - (1 - p) * math.log2(1 - p)

    def _compute_cluster_entropy(self, clusters: list) -> float:
        """Compute entropy over cluster sizes."""
        if not clusters:
            return 0.0
        total = sum(c.recurrence_count for c in clusters)
        if total == 0:
            return 0.0
        entropy = 0.0
        for c in clusters:
            p = c.recurrence_count / total
            if p > 0:
                entropy -= p * math.log2(p)
        return entropy

    def _compute_variance(self, scores: list[float]) -> float:
        """Compute variance of a list of scores."""
        if len(scores) < 2:
            return 0.0
        mean = sum(scores) / len(scores)
        return sum((s - mean) ** 2 for s in scores) / (len(scores) - 1)

    def _compute_marginal_token_utility(self, frontier) -> float | None:
        """Estimate marginal token utility from frontier candidates."""
        candidates = frontier.candidates
        if len(candidates) < 2:
            return None

        # Sort by token count and compute average delta_score / delta_tokens
        sorted_c = sorted(candidates, key=lambda c: c.token_count)
        deltas = []
        for i in range(1, len(sorted_c)):
            dt = sorted_c[i].token_count - sorted_c[i - 1].token_count
            ds = sorted_c[i].score_mean - sorted_c[i - 1].score_mean
            if dt > 0:
                deltas.append(ds / dt)

        if not deltas:
            return None
        return sum(deltas) / len(deltas)

    def _build_token_curve(self, frontier) -> list[tuple[int, float]]:
        """Build (token_count, score) curve from frontier."""
        if not frontier.candidates:
            return []
        sorted_c = sorted(frontier.candidates, key=lambda c: c.token_count)
        return [(c.token_count, c.score_mean) for c in sorted_c]
