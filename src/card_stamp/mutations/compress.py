"""Compression mutation — remove redundant/low-value prompt text."""

from __future__ import annotations

from typing import TYPE_CHECKING

from card_stamp.optimization.candidate import PromptCandidate

if TYPE_CHECKING:
    from card_stamp.models.base import BaseModelClient
    from card_stamp.reflection.reflector import Reflector
    from card_stamp.routing.clusterer import FailureCluster


def compress_mutation(
    reflector: "Reflector",
    base_candidate: PromptCandidate,
    cluster: FailureCluster,
    target_budget: int | None = None,
    round_idx: int = 0,
) -> list[PromptCandidate]:
    """Generate compressed variants of the base prompt.

    Steps:
    1. Identify protected sections (labels, schema, high-density bundles)
    2. Ask reflector to compress
    3. Return compressed candidate(s)
    """
    result = reflector.compress(
        base_prompt=base_candidate.prompt,
        cluster=cluster,
        target_budget=target_budget or base_candidate.token_count // 2,
    )

    if result is None:
        return []

    new_prompt = result.get("new_prompt", "").strip()
    if not new_prompt or new_prompt == base_candidate.prompt:
        return []

    child = PromptCandidate(
        prompt=new_prompt,
        parent_ids=[base_candidate.candidate_id],
        mutation_type="compress",
        removed_sections=result.get("removed_sections", []),
        token_count=len(new_prompt.split()),
        created_round=round_idx,
        metadata={
            "cluster_type": cluster.cluster_type,
            "rationale": result.get("rationale", ""),
        },
    )
    return [child]
