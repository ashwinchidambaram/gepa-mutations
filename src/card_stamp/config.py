"""CARD-STAMP configuration (Pydantic BaseModel with all V1 defaults from spec)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CardStampConfig(BaseModel):
    """Full CARD-STAMP V1 configuration."""

    # Optimization loop
    max_rounds: int = 120
    stagnation_patience: int = 10

    # Evaluation batch sizes
    diagnostic_batch_size: int = 32
    validation_batch_size: int = 64
    adaptive_diagnostic: bool = True
    diagnostic_batch_max: int = 64

    # Token budget tiers
    budget_targets: list[int] = Field(
        default_factory=lambda: [32, 64, 128, 256, 512, 1024]
    )
    conditional_ultra_short: int = 16  # Only for constrained tasks

    # Frontier
    max_frontier_size: int = 60
    tier_cap: int = 6  # Max candidates per budget tier
    reserved_slots: int = 6  # For special candidates (best, shortest-near-best, etc.)

    # Selection (budget-aware UCB)
    ucb_alpha: float = 0.2
    budget_penalty_lambda: float = 0.001

    # Adaptive beta (compression pressure)
    initial_beta: float = 0.0005
    beta_update_rate: float = 0.15
    beta_min: float = 0.0
    beta_max: float = 0.01

    # Regularization
    complexity_gamma: float = 0.0001
    variance_eta: float = 0.05

    # Screening thresholds
    min_delta_score: float = 0.005
    max_examples_regressed: int = 4
    min_examples_improved: int = 1
    compression_tolerance: float = 0.005

    # Mutation toggles
    enable_compression_mutations: bool = True
    enable_expansion_mutations: bool = True
    enable_merge_mutations: bool = True
    enable_reallocation_mutations: bool = True

    # Reflector
    num_bundles_per_reflection: int = 3
    max_patches_per_bundle: int = 4

    # Parallelism
    parallel_workers: int = 16

    # Final selection
    final_selection: Literal[
        "best_raw",
        "shortest_near_best",
        "best_under_budget",
        "pareto_all",
    ] = "shortest_near_best"
    near_best_delta: float = 0.01

    # Epsilon dominance
    eps_score: float = 0.005
    eps_tokens: int = 10
    eps_variance: float = 0.01
    eps_coverage: float = 0.05

    # Seed prompt
    seed_prompt: str = "You are a helpful assistant."
