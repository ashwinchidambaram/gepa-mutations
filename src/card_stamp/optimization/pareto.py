"""ParetoFrontier with epsilon dominance and tier caps."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from card_stamp.optimization.candidate import PromptCandidate

if TYPE_CHECKING:
    from card_stamp.config import CardStampConfig

logger = logging.getLogger(__name__)


class ParetoFrontier:
    """Maintains non-dominated candidates across score, tokens, variance, coverage.

    Features:
    - Epsilon dominance to remove near-duplicates
    - Tier caps (max candidates per budget tier)
    - Reserved slots for special candidates (best, shortest-near-best, low-variance)
    """

    def __init__(self, config: CardStampConfig):
        self.config = config
        self.candidates: list[PromptCandidate] = []

    def dominates(self, a: PromptCandidate, b: PromptCandidate) -> bool:
        """Check if candidate a epsilon-dominates candidate b.

        a dominates b if a is at least as good on all objectives
        (within epsilon) and strictly better on at least one.
        """
        eps = self.config

        score_ok = a.score_mean >= b.score_mean - eps.eps_score
        tokens_ok = a.token_count <= b.token_count + eps.eps_tokens
        variance_ok = a.score_variance <= b.score_variance + eps.eps_variance
        coverage_ok = a.cluster_coverage >= b.cluster_coverage - eps.eps_coverage

        if not (score_ok and tokens_ok and variance_ok and coverage_ok):
            return False

        # At least one strictly better
        strict_score = a.score_mean > b.score_mean + eps.eps_score
        strict_tokens = a.token_count < b.token_count - eps.eps_tokens
        strict_variance = a.score_variance < b.score_variance - eps.eps_variance
        strict_coverage = a.cluster_coverage > b.cluster_coverage + eps.eps_coverage

        return strict_score or strict_tokens or strict_variance or strict_coverage

    def add(self, candidate: PromptCandidate) -> bool:
        """Add candidate to frontier if non-dominated. Returns True if frontier changed."""
        # Check if new candidate is dominated by any existing
        for existing in self.candidates:
            if self.dominates(existing, candidate):
                return False

        # Remove existing candidates dominated by the new one
        new_frontier = [c for c in self.candidates if not self.dominates(candidate, c)]
        changed = len(new_frontier) < len(self.candidates) or True  # New candidate added

        new_frontier.append(candidate)
        self.candidates = new_frontier

        # Prune if over max size
        if len(self.candidates) > self.config.max_frontier_size:
            self._prune()

        return changed

    def update(self, candidates: list[PromptCandidate]) -> bool:
        """Add multiple candidates, return True if frontier changed."""
        changed = False
        for c in candidates:
            if self.add(c):
                changed = True
        return changed

    def _prune(self) -> None:
        """Prune frontier to max_frontier_size respecting tier caps and reserved slots."""
        if len(self.candidates) <= self.config.max_frontier_size:
            return

        # Identify special candidates to preserve
        preserved: set[str] = set()

        # Best score
        if self.candidates:
            best = max(self.candidates, key=lambda c: c.score_mean)
            preserved.add(best.candidate_id)

        # Shortest near best
        snb = self.get_shortest_near_best()
        if snb:
            preserved.add(snb.candidate_id)

        # Lowest variance
        if self.candidates:
            lowest_var = min(self.candidates, key=lambda c: c.score_variance)
            preserved.add(lowest_var.candidate_id)

        # Best per budget tier
        for tier_best in self._best_per_tier():
            preserved.add(tier_best.candidate_id)

        # Group by tier and apply tier caps
        tiers: dict[int, list[PromptCandidate]] = {}
        for c in self.candidates:
            tier = self._get_tier(c.token_count)
            tiers.setdefault(tier, []).append(c)

        # Sort each tier by score, keep tier_cap per tier
        kept: list[PromptCandidate] = []
        for tier, candidates in tiers.items():
            candidates.sort(key=lambda c: c.score_mean, reverse=True)
            tier_kept = []
            for c in candidates:
                if c.candidate_id in preserved or len(tier_kept) < self.config.tier_cap:
                    tier_kept.append(c)
            kept.extend(tier_kept)

        # If still over, remove lowest-scoring non-preserved
        if len(kept) > self.config.max_frontier_size:
            kept.sort(key=lambda c: (c.candidate_id in preserved, c.score_mean), reverse=True)
            kept = kept[: self.config.max_frontier_size]

        self.candidates = kept

    def _get_tier(self, token_count: int) -> int:
        """Map token count to budget tier."""
        for tier in self.config.budget_targets:
            if token_count <= tier:
                return tier
        return self.config.budget_targets[-1]

    def _best_per_tier(self) -> list[PromptCandidate]:
        """Get best candidate per budget tier."""
        tiers: dict[int, PromptCandidate] = {}
        for c in self.candidates:
            tier = self._get_tier(c.token_count)
            if tier not in tiers or c.score_mean > tiers[tier].score_mean:
                tiers[tier] = c
        return list(tiers.values())

    def get_best(self) -> PromptCandidate | None:
        """Get highest-scoring candidate."""
        if not self.candidates:
            return None
        return max(self.candidates, key=lambda c: c.score_mean)

    def get_shortest_near_best(self) -> PromptCandidate | None:
        """Get shortest candidate within near_best_delta of best score."""
        if not self.candidates:
            return None
        best_score = max(c.score_mean for c in self.candidates)
        threshold = best_score - self.config.near_best_delta
        near_best = [c for c in self.candidates if c.score_mean >= threshold]
        if not near_best:
            return None
        return min(near_best, key=lambda c: c.token_count)

    def __len__(self) -> int:
        return len(self.candidates)

    def __iter__(self):
        return iter(self.candidates)
