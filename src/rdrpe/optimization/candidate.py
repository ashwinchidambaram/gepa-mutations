"""Frozen ``PromptCandidate`` dataclass — the unit of evolution in RDRPE.

A candidate carries:

- the prompt ``text`` and a content-hash ``id`` derived from it,
- lineage (``parent_ids`` + ``mutation_kind`` + ``generation``),
- the three Pareto axes from D9: ``accuracy`` (higher better),
  ``token_count`` (lower better), and ``consistency`` (higher better,
  per D9: ``1 - var(per_stratum_means)``),
- the per-example score / stratum maps used to recompute consistency in
  later phases or to ablate frontier slices.

Frozen + slotted: candidates are value objects, hashed by ``id``, and may
sit in ``set``/``dict`` keys inside the frontier in later phases.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

MutationKind = Literal["seed", "compress", "merge"]


def count_tokens(text: str) -> int:
    """Whitespace-based token count (v0 placeholder).

    v1 may swap for ``tiktoken`` or the executor model's tokenizer to get
    a more faithful budget number — flagged as a Phase-8 candidate
    refinement in the v0 plan.
    """
    return len(text.split())


@dataclass(frozen=True, slots=True)
class PromptCandidate:
    """Immutable candidate prompt with its latest minibatch evaluation."""

    id: str
    text: str
    parent_ids: tuple[str, ...]
    mutation_kind: MutationKind
    accuracy: float
    token_count: int
    consistency: float
    generation: int
    scores_per_example: dict[str, float]
    strata_per_example: dict[str, str]

    @staticmethod
    def hash_text(text: str) -> str:
        """16-hex-char content hash used as the candidate ``id``."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def from_text(
        cls,
        text: str,
        parent_ids: tuple[str, ...],
        mutation_kind: MutationKind,
        accuracy: float,
        token_count: int,
        consistency: float,
        generation: int,
        scores_per_example: dict[str, float],
        strata_per_example: dict[str, str],
    ) -> "PromptCandidate":
        """Construct a candidate, deriving ``id`` from ``text``."""
        return cls(
            id=cls.hash_text(text),
            text=text,
            parent_ids=parent_ids,
            mutation_kind=mutation_kind,
            accuracy=accuracy,
            token_count=token_count,
            consistency=consistency,
            generation=generation,
            scores_per_example=scores_per_example,
            strata_per_example=strata_per_example,
        )
