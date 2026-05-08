"""Deterministic constraint evaluator for synthetic instruction-following."""

from __future__ import annotations

import json
import re

from stamp_v2.data.schemas import Constraint, EvalResult, TaskExample


def _check_contains(output: str, value: str) -> tuple[bool, str]:
    """Check if output contains required word (case-insensitive)."""
    if value.lower() in output.lower():
        return True, ""
    return False, f"missing_required_word:{value}"


def _check_forbidden(output: str, value: str) -> tuple[bool, str]:
    """Check if output avoids forbidden word (case-insensitive)."""
    if value.lower() not in output.lower():
        return True, ""
    return False, f"forbidden_word_used:{value}"


def _check_max_words(output: str, value: int) -> tuple[bool, str]:
    """Check if output is within word limit."""
    word_count = len(output.split())
    if word_count <= value:
        return True, ""
    return False, f"too_verbose:{word_count}>{value}"


def _check_exact_sentence_count(output: str, value: int) -> tuple[bool, str]:
    """Check if output has exactly N sentences."""
    # Split on sentence-ending punctuation
    sentences = [s.strip() for s in re.split(r"[.!?]+", output) if s.strip()]
    if len(sentences) == value:
        return True, ""
    return False, f"wrong_sentence_count:{len(sentences)}!={value}"


def _check_json(output: str) -> tuple[bool, str]:
    """Check if output is valid JSON."""
    try:
        json.loads(output.strip())
        return True, ""
    except (json.JSONDecodeError, ValueError):
        return False, "json_parse_error"


def _check_starts_with(output: str, value: str) -> tuple[bool, str]:
    """Check if output starts with required phrase."""
    if output.strip().startswith(value):
        return True, ""
    return False, f"wrong_start"


def _check_ends_with(output: str, value: str) -> tuple[bool, str]:
    """Check if output ends with required phrase."""
    if output.strip().endswith(value):
        return True, ""
    return False, f"wrong_end"


def check_constraint(output: str, constraint: Constraint) -> tuple[bool, str]:
    """Check a single constraint against output.

    Returns:
        (passed, failure_mode) — failure_mode is empty string if passed.
    """
    if constraint.type == "contains":
        return _check_contains(output, constraint.value)
    elif constraint.type == "forbidden":
        return _check_forbidden(output, constraint.value)
    elif constraint.type == "max_words":
        return _check_max_words(output, constraint.value)
    elif constraint.type == "exact_sentence_count":
        return _check_exact_sentence_count(output, constraint.value)
    elif constraint.type == "json":
        return _check_json(output)
    elif constraint.type == "starts_with":
        return _check_starts_with(output, constraint.value)
    elif constraint.type == "ends_with":
        return _check_ends_with(output, constraint.value)
    else:
        # Unknown constraint type — pass by default
        return True, ""


class ConstraintEvaluator:
    """Deterministic evaluator for synthetic constraint-following benchmark.

    Score = fraction of constraints satisfied (0.0 to 1.0).
    """

    def evaluate(self, example: TaskExample, output: str) -> EvalResult:
        """Evaluate model output against all example constraints.

        Args:
            example: Task example with constraints.
            output: Model-generated output text.

        Returns:
            EvalResult with score, pass/fail, feedback, and failure modes.
        """
        if not example.constraints:
            return EvalResult(
                example_id=example.id,
                score=1.0,
                passed=True,
                feedback="No constraints to check.",
                failure_modes=[],
            )

        failures = []
        for constraint in example.constraints:
            passed, failure_mode = check_constraint(output, constraint)
            if not passed:
                failures.append(failure_mode)

        num_constraints = len(example.constraints)
        num_passed = num_constraints - len(failures)
        score = num_passed / num_constraints

        return EvalResult(
            example_id=example.id,
            score=score,
            passed=len(failures) == 0,
            feedback="; ".join(failures) if failures else "All constraints satisfied.",
            failure_modes=failures,
        )
