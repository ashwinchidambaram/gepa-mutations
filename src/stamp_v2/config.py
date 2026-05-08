"""STAMP-V2 configuration."""

from __future__ import annotations

from pathlib import Path
import yaml
from pydantic import BaseModel


class ModelConfig(BaseModel):
    """Model configuration for Ollama."""

    provider: str = "ollama"
    base_url: str = "http://localhost:11434"
    model_name: str = "qwen3:8b"
    temperature: float = 0.6
    top_p: float = 0.95
    max_tokens: int = 1024
    timeout: float = 120.0


class DiagnosticConfig(BaseModel):
    """Diagnostic screening configuration."""

    use_confidence_screening: bool = True
    bootstrap_samples: int = 500
    bootstrap_alpha: float = 0.10
    min_confidence_delta: float = 0.0


class CompressionConfig(BaseModel):
    """Compression configuration (Phase 3, disabled for MVP)."""

    enabled: bool = False
    frequency_rounds: int = 5
    only_if_tokens_above: int = 256
    max_candidates: int = 2
    epsilon: float = 0.01
    min_remaining_eval_budget: int = 10


class StampConfig(BaseModel):
    """Full STAMP-V2 configuration."""

    experiment_name: str = "stamp_v2_mvp"
    random_seed: int = 42

    # Models
    task_model: ModelConfig = ModelConfig(temperature=0.6)
    reflector_model: ModelConfig = ModelConfig(temperature=0.6)
    compressor_model: ModelConfig = ModelConfig(temperature=0.6)

    # Budget
    rollout_budget_candidate_evals: int = 200
    max_candidate_evals_per_round: int = 3
    max_example_evals_total: int | None = None

    # Convergence / early stopping
    stagnation_patience: int = 0  # 0 = disabled (V2 default); >0 = stop after N rounds with no frontier change

    # Batch sizes
    diagnostic_batch_size: int = 16
    validation_batch_size: int = 64

    # Reflection
    num_bundles_per_reflection: int = 3
    max_patches_per_bundle: int = 4
    max_bundles_to_validate_per_round: int = 1

    # Screening thresholds
    bundle_utility_threshold: float = 0.0005
    min_delta_score: float = 0.005
    diagnostic_min_examples_improved: int = 2
    diagnostic_max_examples_regressed: int = 1

    # Diagnostic confidence
    diagnostic: DiagnosticConfig = DiagnosticConfig()

    # Token budgets
    token_budget_targets: list[int] = [64, 128, 256, 512, 1024]
    budget_penalty: float = 0.001
    ucb_alpha: float = 0.2

    # Parallelism
    parallel_workers: int = 1  # 1 = sequential, >1 = parallel batch evaluation

    # Final selection
    final_delta: float = 0.02
    max_prompt_tokens: int = 1024

    # Compression (disabled for Phase 1)
    compression: CompressionConfig = CompressionConfig()

    # Seed prompt
    seed_prompt: list[str] = ["Answer accurately.", "Follow all explicit constraints."]

    @classmethod
    def load_from_yaml(cls, path: str | Path) -> StampConfig:
        """Load config from YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def to_yaml(self, path: str | Path) -> None:
        """Save config to YAML file."""
        with open(path, "w") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False, sort_keys=False)


def stamp_v3_defaults(**overrides) -> StampConfig:
    """Create a StampConfig with STAMP-V3 defaults.

    V3 changes vs V2:
    - Budget reduced from 200 to 120 candidate-evals
    - Diagnostic batch increased from 16 to 32 (less noisy screening)
    - Stagnation patience = 10 (early stop if frontier unchanged for 10 rounds)
    - Parallel workers = 16 (always parallel; no quality loss vs sequential)
    """
    defaults = dict(
        rollout_budget_candidate_evals=120,
        diagnostic_batch_size=32,
        stagnation_patience=10,
        parallel_workers=16,
    )
    defaults.update(overrides)
    return StampConfig(**defaults)
