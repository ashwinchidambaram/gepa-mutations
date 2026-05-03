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
    minibatch_size: int = 8
    pareto_pool_max_size: int = 12
    initial_seed_pool_size: int = 1
    reflector_max_tokens: int = 1024
    reflector_temperature: float = 0.6
    reflector_top_p: float = 0.95
    rd_asi_separate_call: bool = True
    mutation_compression_prob: float = Field(0.7, ge=0.0, le=1.0)
    budget_currency: Literal["total_lm_tokens"] = "total_lm_tokens"
    early_stop_stagnant_generations: int = 10
    seed_prompt: str = "You are a helpful assistant."
    run_dir_template: str = (
        "experiments/04-rdrpe-v0-2026-05/runs/{method}/{benchmark}/seed-{seed}"
    )
    seeds: list[int] = [42, 123, 456, 789, 1024]

    @classmethod
    def load_from_yaml(cls, path: Path | str) -> "RDRPEConfig":
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**data)
