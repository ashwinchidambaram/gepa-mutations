"""Patch bundle data structure for STAMP-V2."""

from __future__ import annotations

from dataclasses import dataclass, field

from stamp_v2.optimization.patch import Patch


@dataclass
class PatchBundle:
    """A group of related patches proposed together to address a failure cluster.

    Bundles are the primary optimization unit in STAMP-V2. They capture
    synergy between instructions that may not be effective individually.
    """

    id: str
    name: str
    failure_cluster: str
    patches: list[Patch]
    rationale: str
    style: str  # terse, natural, structured, exemplar

    estimated_token_cost: int = 0
    observed_delta_score: float | None = None
    observed_token_cost: int | None = None
    bundle_utility: float | None = None
    accepted: bool = False

    # Screening details
    examples_improved: int = 0
    examples_regressed: int = 0

    def render(self) -> str:
        """Render bundle as prompt text (join patch texts with newlines)."""
        return "\n".join(p.text for p in self.patches).strip()

    @property
    def token_count(self) -> int:
        """Actual or estimated token cost."""
        return self.observed_token_cost or self.estimated_token_cost


def normalize_text(text: str) -> str:
    """Normalize text for deduplication."""
    return " ".join(text.lower().strip().split())


def bundle_signature(bundle: PatchBundle) -> str:
    """Create a canonical signature for deduplication."""
    patch_texts = sorted(normalize_text(p.text) for p in bundle.patches)
    return " | ".join(patch_texts)


def is_duplicate_bundle(
    new_bundle: PatchBundle, existing_bundles: list[PatchBundle]
) -> bool:
    """Check if a bundle is a duplicate of any existing bundle."""
    new_sig = bundle_signature(new_bundle)
    return any(bundle_signature(b) == new_sig for b in existing_bundles)
