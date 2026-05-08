"""Reallocation mutation — remove low-value text, add targeted high-value guidance.

Decomposed pipeline (V1):
1. Heuristic removal of generic/low-density text
2. Bundle expansion for the target failure cluster
3. Deterministic compose into new prompt
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from card_stamp.optimization.candidate import PromptCandidate

if TYPE_CHECKING:
    from card_stamp.reflection.reflector import Reflector
    from card_stamp.routing.clusterer import FailureCluster


def reallocate_mutation(
    reflector: "Reflector",
    base_candidate: PromptCandidate,
    cluster: FailureCluster,
    round_idx: int = 0,
) -> list[PromptCandidate]:
    """Generate reallocated variants: remove low-value, add targeted guidance.

    Steps (decomposed pipeline, NOT one LLM call):
    1. Heuristic identification of removable text
    2. Reflector generates targeted expansion for the cluster
    3. Deterministic composition
    """
    result = reflector.reallocate(
        base_prompt=base_candidate.prompt,
        cluster=cluster,
    )

    if result is None:
        return []

    new_prompt = result.get("new_prompt", "").strip()
    if not new_prompt or new_prompt == base_candidate.prompt:
        return []

    child = PromptCandidate(
        prompt=new_prompt,
        parent_ids=[base_candidate.candidate_id],
        mutation_type="reallocate",
        removed_sections=result.get("removed_text", []),
        token_count=len(new_prompt.split()),
        created_round=round_idx,
        metadata={
            "cluster_type": cluster.cluster_type,
            "added_text": result.get("added_text", []),
            "net_token_delta": result.get("net_token_delta_estimate", 0),
            "rationale": result.get("rationale", ""),
        },
    )
    return [child]
