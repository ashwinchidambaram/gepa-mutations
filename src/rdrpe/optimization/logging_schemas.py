"""Pydantic schemas for the RDRPE per-generation trajectory log.

One :class:`GenerationRow` is emitted per generation (including the seed at
generation 0). After the loop terminates, exactly one :class:`FinalSummary`
is appended as the last line so downstream readers can detect "this run
finished" by parsing the final row.

Both schemas are kept narrow on purpose: anything ``trajectory.jsonl``
needs for plotting / per-generation diagnostics goes here; richer
artifacts (RD-ASI JSON, full traces) live in sibling files under
``run_dir/generations/``.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel

MutationKindLog = Literal["seed", "compress", "merge"]
DegradedKindLog = Literal["clean", "recovered", "fallback"]
StopReasonLog = Literal["budget_exhausted", "pareto_stagnation", "completed"]


class GenerationRow(BaseModel):
    """One row per generation in trajectory.jsonl."""

    generation: int
    parent_id: str  # the primary parent (compress) or acc-parent (merge)
    parent_ids: list[str]  # full lineage tuple
    child_id: str
    mutation_kind: MutationKindLog
    rd_asi_degraded: bool
    mutation_degraded: DegradedKindLog
    child_accuracy: float
    child_token_count: int
    child_consistency: float
    frontier_size_after: int
    frontier_changed: bool
    cumulative_tokens: int
    minibatch_example_ids: list[str]
    notes: Optional[str] = None


class FinalSummary(BaseModel):
    """Final summary row, written once at end of trajectory.jsonl."""

    stop_reason: StopReasonLog
    total_generations: int
    total_tokens: int
    final_pool_size: int
    final_pool_ids: list[str]
    best_by_accuracy_id: str
    best_by_token_count_id: str
    best_by_consistency_id: str
