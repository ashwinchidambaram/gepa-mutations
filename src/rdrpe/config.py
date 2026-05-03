"""RDRPE configuration model.

Hyperparameters sourced from ``src/rdrpe/docs/decisions.md`` (D1-D21).
Defaults mirror ``src/rdrpe/configs/default.yaml``; deviations from those
defaults must be justified by a corresponding decision-log entry.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class RDRPEConfig(BaseModel):
    minibatch_size: int = Field(8, ge=2)
    pareto_pool_max_size: int = Field(12, ge=1)
    initial_seed_pool_size: int = Field(1, ge=1)
    reflector_max_tokens: int = Field(1024, ge=1)
    reflector_temperature: float = Field(0.6, ge=0.0, le=2.0)
    reflector_top_p: float = Field(0.95, gt=0.0, le=1.0)
    rd_asi_separate_call: bool = True  # D17: hard-coded True in v0; toggle is for v1.
    mutation_compression_prob: float = Field(0.7, ge=0.0, le=1.0)
    budget_currency: Literal["total_lm_tokens"] = "total_lm_tokens"
    early_stop_stagnant_generations: int = Field(10, ge=1)
    seed_prompt: str = "You are a helpful assistant."
    run_dir_template: str = (
        "experiments/04-rdrpe-v0-2026-05/runs/{method}/{benchmark}/seed-{seed}"
    )
    seeds: list[int] = Field(default_factory=lambda: [42, 123, 456, 789, 1024])

    @classmethod
    def load_from_yaml(cls, path: Path | str) -> "RDRPEConfig":
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(**data)
