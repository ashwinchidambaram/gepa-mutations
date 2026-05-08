"""Expansion mutation — add STAMP-style instruction bundles."""

from __future__ import annotations

from typing import TYPE_CHECKING

from card_stamp.optimization.candidate import PatchBundle, PromptCandidate

if TYPE_CHECKING:
    from card_stamp.reflection.reflector import Reflector
    from card_stamp.routing.clusterer import FailureCluster


def expand_mutation(
    reflector: "Reflector",
    base_candidate: PromptCandidate,
    cluster: FailureCluster,
    round_idx: int = 0,
) -> list[PromptCandidate]:
    """Generate expanded variants by adding instruction bundles.

    Steps:
    1. Ask reflector for 2-3 bundles targeting the failure cluster
    2. Apply each bundle independently to base prompt
    3. Return expanded candidates
    """
    bundles = reflector.propose_bundles(
        base_prompt=base_candidate.prompt,
        cluster=cluster,
    )

    if not bundles:
        return []

    children = []
    for bundle_data in bundles:
        # Build the expanded prompt by appending bundle patches
        patches = bundle_data.get("patches", [])
        if not patches:
            continue

        expanded_prompt = base_candidate.prompt.rstrip()
        for patch in patches:
            expanded_prompt += "\n" + patch.strip()

        bundle = PatchBundle(
            bundle_name=bundle_data.get("bundle_name", "unnamed"),
            failure_cluster=cluster.cluster_type,
            patches=patches,
            rationale=bundle_data.get("rationale", ""),
            expected_token_cost=bundle_data.get("expected_token_cost", 0),
            expected_failure_fix=bundle_data.get("expected_failure_fix", ""),
        )

        child = PromptCandidate(
            prompt=expanded_prompt,
            parent_ids=[base_candidate.candidate_id],
            mutation_type="expand",
            bundles=base_candidate.bundles + [bundle],
            token_count=len(expanded_prompt.split()),
            created_round=round_idx,
            metadata={
                "cluster_type": cluster.cluster_type,
                "bundle_name": bundle.bundle_name,
            },
        )
        children.append(child)

    return children
