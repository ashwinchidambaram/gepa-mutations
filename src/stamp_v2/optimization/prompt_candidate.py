"""Prompt candidate data structure for STAMP-V2."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from stamp_v2.models.tokenizer import approximate_token_count
from stamp_v2.optimization.patch_bundle import PatchBundle


@dataclass
class PromptCandidate:
    """A prompt candidate on the Pareto frontier.

    Represents a complete system prompt composed of base rules + bundles.
    """

    id: str
    base_rules: list[str]
    bundles: list[PatchBundle] = field(default_factory=list)
    parent_id: str | None = None
    added_bundle_id: str | None = None

    # Evaluation results
    score_mean: float | None = None
    score_std: float | None = None
    token_count: int | None = None
    eval_count: int = 0

    # Optional extended metrics
    robustness_score: float | None = None
    generalization_score: float | None = None

    def render(self) -> str:
        """Render the full prompt text."""
        sections = list(self.base_rules)
        for bundle in self.bundles:
            bundle_text = bundle.render()
            if bundle_text:
                sections.append(bundle_text)
        return "\n".join(sections).strip()

    def compute_token_count(self) -> int:
        """Compute and cache token count."""
        self.token_count = approximate_token_count(self.render())
        return self.token_count

    def with_added_bundle(self, bundle: PatchBundle) -> PromptCandidate:
        """Create a new candidate with an additional bundle."""
        new_id = f"candidate_{uuid.uuid4().hex[:8]}"
        new_candidate = PromptCandidate(
            id=new_id,
            base_rules=list(self.base_rules),
            bundles=list(self.bundles) + [bundle],
            parent_id=self.id,
            added_bundle_id=bundle.id,
        )
        new_candidate.compute_token_count()
        return new_candidate
