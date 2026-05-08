"""Rule-based mutation router (V1: no LLM router)."""

from __future__ import annotations

from typing import Literal, TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from card_stamp.optimization.beta import BetaState
    from card_stamp.optimization.candidate import PromptCandidate
    from card_stamp.optimization.pareto import ParetoFrontier
    from card_stamp.routing.clusterer import FailureCluster
    from card_stamp.routing.signal_estimator import ComplexitySignals
    from card_stamp.config import CardStampConfig


MutationMode = Literal["compress", "expand", "merge", "reallocate", "preserve"]


class MutationDecision(BaseModel):
    """Decision from the mutation router for one failure cluster."""

    cluster_id: str = ""
    mode: MutationMode = "preserve"
    confidence: float = 0.0
    expected_delta_score: float = 0.0
    expected_delta_tokens: int = 0
    expected_net_value: float = 0.0
    beta_used: float = 0.0
    rationale: str = ""


class MutationRouter:
    """Rule-based mutation router.

    Routing policy (from spec):
    - Format/label_normalization failures, low output entropy -> compress
    - Redundant generic prompt text detected -> compress
    - Multi-hop/evidence failures recurring -> expand
    - Complementary candidates on frontier -> merge
    - Low-density text + cluster needs targeted guidance -> reallocate
    - Noisy/contradictory signal -> preserve
    """

    def __init__(self, config: CardStampConfig):
        self.config = config

    def decide(
        self,
        base_candidate: PromptCandidate,
        cluster: FailureCluster,
        signals: ComplexitySignals,
        beta_state: BetaState,
        frontier: ParetoFrontier,
    ) -> MutationDecision:
        """Route a failure cluster to the best mutation mode."""
        beta = beta_state.get_beta_for_cluster(cluster.cluster_type)

        # Check if signal is too noisy
        if signals.noisy_screening and cluster.estimated_severity < 0.2:
            return MutationDecision(
                cluster_id=cluster.cluster_id,
                mode="preserve",
                confidence=0.3,
                beta_used=beta,
                rationale="Signal too noisy and cluster severity low",
            )

        # Format / label normalization -> compress
        if cluster.cluster_type in ("format", "label_normalization", "schema"):
            if not self.config.enable_compression_mutations:
                return self._preserve(cluster, beta, "compression disabled")
            return MutationDecision(
                cluster_id=cluster.cluster_id,
                mode="compress",
                confidence=0.8,
                expected_delta_score=0.02,
                expected_delta_tokens=-20,
                expected_net_value=0.02 + beta * 20,
                beta_used=beta,
                rationale=f"Format/schema failure ({cluster.cluster_type}) — compress",
            )

        # Reasoning / evidence / hallucination with recurrence -> expand
        if cluster.cluster_type in ("reasoning", "evidence", "hallucination"):
            if cluster.recurrence_count >= 2:
                if not self.config.enable_expansion_mutations:
                    return self._preserve(cluster, beta, "expansion disabled")
                return MutationDecision(
                    cluster_id=cluster.cluster_id,
                    mode="expand",
                    confidence=0.7,
                    expected_delta_score=0.03,
                    expected_delta_tokens=30,
                    expected_net_value=0.03 - beta * 30,
                    beta_used=beta,
                    rationale=f"Recurring {cluster.cluster_type} failure — expand with bundle",
                )

        # Check if reallocation is appropriate:
        # base prompt is long enough AND cluster needs targeted guidance
        if (
            base_candidate.token_count > 64
            and cluster.estimated_severity > 0.3
            and cluster.cluster_type not in ("format", "label_normalization", "schema")
        ):
            if not self.config.enable_reallocation_mutations:
                return self._preserve(cluster, beta, "reallocation disabled")
            return MutationDecision(
                cluster_id=cluster.cluster_id,
                mode="reallocate",
                confidence=0.6,
                expected_delta_score=0.02,
                expected_delta_tokens=0,
                expected_net_value=0.02,
                beta_used=beta,
                rationale="Long prompt with high-severity cluster — reallocate tokens",
            )

        # Check for merge opportunity: complementary candidates on frontier
        if self._has_complementary_candidates(frontier, base_candidate, cluster):
            if not self.config.enable_merge_mutations:
                return self._preserve(cluster, beta, "merge disabled")
            return MutationDecision(
                cluster_id=cluster.cluster_id,
                mode="merge",
                confidence=0.5,
                expected_delta_score=0.02,
                expected_delta_tokens=15,
                expected_net_value=0.02 - beta * 15,
                beta_used=beta,
                rationale="Complementary candidate exists — merge",
            )

        # Default: if cluster is small/low severity, expand if enabled
        if cluster.recurrence_count >= 1 and cluster.estimated_severity > 0.1:
            if self.config.enable_expansion_mutations:
                return MutationDecision(
                    cluster_id=cluster.cluster_id,
                    mode="expand",
                    confidence=0.4,
                    expected_delta_score=0.01,
                    expected_delta_tokens=20,
                    expected_net_value=0.01 - beta * 20,
                    beta_used=beta,
                    rationale="Default expansion for non-trivial cluster",
                )

        return self._preserve(cluster, beta, "No clear action — preserve")

    def _preserve(self, cluster: FailureCluster, beta: float, reason: str) -> MutationDecision:
        return MutationDecision(
            cluster_id=cluster.cluster_id,
            mode="preserve",
            confidence=0.5,
            beta_used=beta,
            rationale=reason,
        )

    def _has_complementary_candidates(
        self, frontier: ParetoFrontier, base: PromptCandidate, cluster: FailureCluster
    ) -> bool:
        """Check if there's a complementary candidate on the frontier."""
        if len(frontier.candidates) < 2:
            return False

        # Look for candidates with different token counts but reasonable scores
        short_candidates = [
            c for c in frontier.candidates
            if c.token_count < base.token_count * 0.7
            and c.score_mean > base.score_mean * 0.8
            and c.candidate_id != base.candidate_id
        ]
        long_candidates = [
            c for c in frontier.candidates
            if c.token_count > base.token_count * 1.3
            and c.score_mean > base.score_mean
            and c.candidate_id != base.candidate_id
        ]

        return bool(short_candidates or long_candidates)
