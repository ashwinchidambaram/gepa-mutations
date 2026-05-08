"""Adaptive beta (compression pressure) management."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from card_stamp.config import CardStampConfig
    from card_stamp.routing.clusterer import FailureCluster


class BetaState(BaseModel):
    """Tracks adaptive compression pressure globally and per cluster."""

    global_beta: float = 0.0005
    beta_by_cluster_type: dict[str, float] = Field(default_factory=dict)
    beta_by_cluster_id: dict[str, float] = Field(default_factory=dict)
    history: list[dict] = Field(default_factory=list)

    def get_beta_for_cluster(self, cluster_type: str) -> float:
        """Get beta for a specific cluster type, falling back to global."""
        return self.beta_by_cluster_type.get(cluster_type, self.global_beta)


def update_beta_state(
    beta_state: BetaState,
    validated_results: list,
    clusters: list,
    config: CardStampConfig,
) -> BetaState:
    """Update beta state based on observed mutation outcomes.

    Rules:
    - If expansions produce high net value -> reduce beta for that cluster type
    - If expansions fail or compression preserves utility -> increase beta
    - Clamp to [beta_min, beta_max]
    """
    # Track which cluster types had successful expansions vs compressions
    expansion_successes: dict[str, int] = {}
    expansion_failures: dict[str, int] = {}
    compression_successes: dict[str, int] = {}

    for result in validated_results:
        if not hasattr(result, "mutation_type"):
            continue

        cluster_type = getattr(result, "metadata", {}).get("cluster_type", "unknown")

        if result.mutation_type == "expand":
            if result.score_mean > 0:
                expansion_successes[cluster_type] = expansion_successes.get(cluster_type, 0) + 1
            else:
                expansion_failures[cluster_type] = expansion_failures.get(cluster_type, 0) + 1
        elif result.mutation_type == "compress":
            if result.score_mean > 0:
                compression_successes[cluster_type] = compression_successes.get(cluster_type, 0) + 1

    # Update per-cluster betas
    all_cluster_types = set(
        list(expansion_successes.keys())
        + list(expansion_failures.keys())
        + list(compression_successes.keys())
    )

    for cluster_type in all_cluster_types:
        current_beta = beta_state.beta_by_cluster_type.get(
            cluster_type, beta_state.global_beta
        )

        exp_success = expansion_successes.get(cluster_type, 0)
        exp_fail = expansion_failures.get(cluster_type, 0)
        comp_success = compression_successes.get(cluster_type, 0)

        if exp_success > exp_fail:
            # Expansions help — reduce beta (allow more tokens)
            new_beta = current_beta * 0.85
        elif comp_success > 0 or exp_fail > exp_success:
            # Compressions safe or expansions failing — increase beta
            new_beta = current_beta * 1.15
        else:
            new_beta = current_beta

        # Clamp
        new_beta = max(config.beta_min, min(config.beta_max, new_beta))
        beta_state.beta_by_cluster_type[cluster_type] = new_beta

    # Update global beta via EMA
    if validated_results:
        cluster_betas = list(beta_state.beta_by_cluster_type.values())
        if cluster_betas:
            avg_cluster_beta = sum(cluster_betas) / len(cluster_betas)
            beta_state.global_beta = (
                (1 - config.beta_update_rate) * beta_state.global_beta
                + config.beta_update_rate * avg_cluster_beta
            )
            beta_state.global_beta = max(
                config.beta_min, min(config.beta_max, beta_state.global_beta)
            )

    # Record history
    beta_state.history.append(
        {
            "global_beta": beta_state.global_beta,
            "cluster_betas": dict(beta_state.beta_by_cluster_type),
        }
    )

    return beta_state
