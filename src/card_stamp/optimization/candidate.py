"""PromptCandidate and PatchBundle data models."""

from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, Field


class PatchBundle(BaseModel):
    """A group of 2-4 related instruction patches targeting one failure cluster."""

    bundle_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    bundle_name: str = ""
    failure_cluster: str = ""
    patches: list[str] = Field(default_factory=list)
    rationale: str = ""
    expected_token_cost: int = 0
    expected_failure_fix: str = ""


class PromptCandidate(BaseModel):
    """A prompt candidate in the optimization frontier."""

    candidate_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    prompt: str
    parent_ids: list[str] = Field(default_factory=list)
    mutation_type: Literal["seed", "compress", "expand", "merge", "reallocate"] = "seed"
    bundles: list[PatchBundle] = Field(default_factory=list)
    removed_sections: list[str] = Field(default_factory=list)
    token_count: int = 0
    created_round: int = 0
    metadata: dict = Field(default_factory=dict)

    # Evaluation results (filled after evaluation)
    score_mean: float = 0.0
    score_std: float | None = None
    score_variance: float = 0.0
    cluster_coverage: float = 0.0
    eval_count: int = 0  # How many times selected for base

    @classmethod
    def from_seed(cls, prompt: str, round_idx: int = 0) -> PromptCandidate:
        """Create a seed candidate."""
        token_count = len(prompt.split())  # Approximate token count
        return cls(
            prompt=prompt,
            mutation_type="seed",
            token_count=token_count,
            created_round=round_idx,
        )

    def render(self) -> str:
        """Return the prompt text."""
        return self.prompt
