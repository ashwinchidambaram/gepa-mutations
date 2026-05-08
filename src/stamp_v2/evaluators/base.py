"""Evaluator protocol for STAMP-V2."""

from __future__ import annotations

from typing import Protocol

from stamp_v2.data.schemas import EvalResult, TaskExample


class Evaluator(Protocol):
    """Protocol for deterministic evaluators."""

    def evaluate(self, example: TaskExample, output: str) -> EvalResult:
        """Evaluate model output against example constraints."""
        ...
