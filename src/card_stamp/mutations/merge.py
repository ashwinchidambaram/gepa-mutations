"""Merge mutation — combine complementary candidates."""

from __future__ import annotations

from typing import TYPE_CHECKING

from card_stamp.optimization.candidate import PromptCandidate

if TYPE_CHECKING:
    from card_stamp.reflection.reflector import Reflector
    from card_stamp.optimization.pareto import ParetoFrontier
    from card_stamp.routing.clusterer import FailureCluster


def merge_mutation(
    reflector: "Reflector",
    base_candidate: PromptCandidate,
    frontier: "ParetoFrontier",
    cluster: FailureCluster,
    round_idx: int = 0,
) -> list[PromptCandidate]:
    """Generate merged candidates from complementary frontier members.

    Finds a complementary candidate and asks reflector to merge.
    Uses the concise candidate as base, imports only high-density rules
    from the detailed candidate.
    """
    # Find complementary candidate
    complement = _find_complement(base_candidate, frontier)
    if complement is None:
        return []

    # Determine which is concise and which is detailed
    if base_candidate.token_count <= complement.token_count:
        concise = base_candidate
        detailed = complement
    else:
        concise = complement
        detailed = base_candidate

    result = reflector.merge(
        concise_prompt=concise.prompt,
        detailed_prompt=detailed.prompt,
        cluster=cluster,
    )

    if result is None:
        return []

    merged_prompt = result.get("new_prompt", "").strip()
    if not merged_prompt:
        return []

    child = PromptCandidate(
        prompt=merged_prompt,
        parent_ids=[concise.candidate_id, detailed.candidate_id],
        mutation_type="merge",
        token_count=len(merged_prompt.split()),
        created_round=round_idx,
        metadata={
            "cluster_type": cluster.cluster_type,
            "concise_id": concise.candidate_id,
            "detailed_id": detailed.candidate_id,
        },
    )
    return [child]


def _find_complement(
    base: PromptCandidate, frontier: "ParetoFrontier"
) -> PromptCandidate | None:
    """Find a complementary candidate on the frontier.

    Complementary = different token count, reasonable score, different strengths.
    """
    best_complement = None
    best_diversity = 0.0

    for c in frontier.candidates:
        if c.candidate_id == base.candidate_id:
            continue

        # Diversity score based on token count difference and score difference
        token_diff = abs(c.token_count - base.token_count) / max(base.token_count, 1)
        score_ok = c.score_mean > base.score_mean * 0.7

        if not score_ok:
            continue

        diversity = token_diff
        if diversity > best_diversity:
            best_diversity = diversity
            best_complement = c

    # Only return if sufficient diversity
    if best_diversity > 0.3:
        return best_complement
    return None
