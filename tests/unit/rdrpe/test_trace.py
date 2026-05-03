"""Unit tests for the ExecutionTrace dataclass."""

from __future__ import annotations

import dataclasses

import pytest

from rdrpe.optimization.trace import ExecutionTrace


def _sample_trace() -> ExecutionTrace:
    return ExecutionTrace(
        example_id="ex-001",
        prompt_id="abcd1234abcd1234",
        input="What is the capital of France?",
        raw_output="Paris.",
        parsed_answer="Paris",
        score=1.0,
        input_tokens=42,
        output_tokens=3,
        stratum="bridge",
    )


def test_to_jsonl_row_round_trips_losslessly() -> None:
    original = _sample_trace()
    line = original.to_jsonl_row()
    restored = ExecutionTrace.from_jsonl_row(line)
    assert restored == original


def test_to_jsonl_row_is_single_line_no_newline() -> None:
    line = _sample_trace().to_jsonl_row()
    assert "\n" not in line


def test_to_jsonl_row_handles_unicode_input() -> None:
    trace = ExecutionTrace(
        example_id="ex-unicode",
        prompt_id="0" * 16,
        input="Café — über naïve",
        raw_output="résumé",
        parsed_answer="résumé",
        score=0.5,
        input_tokens=10,
        output_tokens=4,
        stratum="comparison",
    )
    restored = ExecutionTrace.from_jsonl_row(trace.to_jsonl_row())
    assert restored == trace


def test_frozen_dataclass_disallows_assignment() -> None:
    trace = _sample_trace()
    with pytest.raises(dataclasses.FrozenInstanceError):
        trace.score = 0.0  # type: ignore[misc]


def test_slots_disallows_new_attributes() -> None:
    """Frozen + slots: unknown attribute assignment must raise."""
    trace = _sample_trace()
    # On frozen dataclasses Python raises FrozenInstanceError for known fields;
    # for unknown fields the slot-less __dict__ path raises AttributeError or
    # TypeError depending on how the frozen __setattr__ delegates. Any
    # exception is acceptable — what we care about is "assignment is rejected".
    with pytest.raises((AttributeError, TypeError, dataclasses.FrozenInstanceError)):
        trace.extra_field = "nope"  # type: ignore[attr-defined]
