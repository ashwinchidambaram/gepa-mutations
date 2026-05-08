"""Patch data structure for STAMP-V2."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Patch:
    """A single atomic instruction proposed by the reflection model."""

    id: str
    text: str
    failure_mode: str
    scope: str  # general, task_specific, formatting, reasoning, retrieval, safety
    style: str  # terse, natural, structured, exemplar
    rationale: str = ""
    estimated_token_cost: int = 0
    risk: str = "low"  # low, medium, high
