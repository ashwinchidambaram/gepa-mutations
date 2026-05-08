"""Pydantic schemas for STAMP-V2 JSONL logging."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class RoundRecord(BaseModel):
    """Logged once per optimization round."""

    event: str = "round_completed"
    round_num: int
    budget_targeted: int
    base_candidate_id: str
    base_diagnostic_score: float
    bundles_proposed: int
    bundles_screened: int
    best_bundle_delta: float | None = None
    promoted_to_validation: bool = False
    validation_score: float | None = None
    frontier_size: int
    candidate_evals_used_total: int
    example_evals_used_total: int
    timestamp: datetime


class CandidateRecord(BaseModel):
    """Logged when a candidate is evaluated."""

    event: str = "candidate_evaluated"
    candidate_id: str
    round_num: int
    prompt_text: str
    token_count: int
    parent_id: str | None = None
    added_bundle_id: str | None = None
    diagnostic_score: float | None = None
    diagnostic_ci_low: float | None = None
    diagnostic_ci_high: float | None = None
    validation_score: float | None = None
    on_pareto_frontier: bool = False
    timestamp: datetime


class BundleRecord(BaseModel):
    """Logged when a bundle is screened."""

    event: str = "bundle_screened"
    bundle_id: str
    round_num: int
    bundle_name: str
    failure_cluster: str
    style: str
    text: str
    base_score: float
    candidate_score: float
    delta_score: float
    token_cost: int
    bundle_utility: float
    examples_improved: int
    examples_regressed: int
    promoted_to_validation: bool
    timestamp: datetime
