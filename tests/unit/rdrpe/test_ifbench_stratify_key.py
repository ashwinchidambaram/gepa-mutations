"""Unit tests for IFBench stratify_key (Phase 2, D10)."""

from __future__ import annotations

import dspy

from rdrpe.data.ifbench import stratify_key


def test_first_instruction_id_is_stratum():
    ex = dspy.Example(
        input="prompt",
        answer="",
        instruction_ids=["length_constraints:number_words", "format:json"],
    ).with_inputs("input")

    assert stratify_key(ex) == "length_constraints:number_words"


def test_empty_instruction_ids_returns_misc():
    ex = dspy.Example(
        input="prompt",
        answer="",
        instruction_ids=[],
    ).with_inputs("input")

    assert stratify_key(ex) == "misc"


def test_missing_instruction_ids_returns_misc():
    ex = dspy.Example(input="prompt", answer="").with_inputs("input")
    assert stratify_key(ex) == "misc"
