"""Tests for Reflector MERGE mutation.

Covers clean fenced extraction, prompt-content correctness (both parents
present with their accuracy values), the two-failure degraded fallback (which
returns the ACCURACY-strong parent unchanged), and generation propagation.
"""

from __future__ import annotations

from rdrpe.optimization.candidate import PromptCandidate, count_tokens
from rdrpe.optimization.rd_asi import RDASI
from rdrpe.optimization.reflector import Reflector


class _ScriptedLM:
    """Returns a sequence of canned responses, one per call. Records calls."""

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.calls.append(prompt)
        if not self.responses:
            raise AssertionError("LM called more times than scripted responses provided")
        return self.responses.pop(0)


class _RecordingLM:
    """Records every prompt; returns a fixed valid fenced response."""

    def __init__(self, response: str = "<<<NEW_PROMPT>>>merged.<<<END>>>"):
        self.calls: list[str] = []
        self.response = response

    def __call__(self, prompt: str) -> str:
        self.calls.append(prompt)
        return self.response


def _mk_candidate(
    text: str,
    accuracy: float,
) -> PromptCandidate:
    return PromptCandidate.from_text(
        text=text,
        parent_ids=(),
        mutation_kind="seed",
        accuracy=accuracy,
        token_count=count_tokens(text),
        consistency=1.0,
        generation=0,
        scores_per_example={},
        strata_per_example={},
    )


def _mk_rd_asi() -> RDASI:
    return RDASI(
        utility_gradient="failure mode: model skipped multi-hop chaining.",
        rate_gradient="parent_rate's leading politeness span is filler.",
        degraded=False,
        raw_text=None,
    )


# --- Clean extraction --------------------------------------------------------


def test_clean_merge_extraction():
    parent_acc = _mk_candidate(
        "ACC_PARENT_TEXT_MARKER: think step by step before answering.", accuracy=0.82
    )
    parent_rate = _mk_candidate("RATE_PARENT_TEXT_MARKER: answer.", accuracy=0.40)
    lm = _ScriptedLM(["<<<NEW_PROMPT>>>Think, then answer.<<<END>>>"])
    reflector = Reflector(reflector_lm=lm)

    child, degraded = reflector.mutate_merge(
        parent_acc, parent_rate, _mk_rd_asi(), generation=1
    )

    assert child.text == "Think, then answer."
    assert child.parent_ids == (parent_acc.id, parent_rate.id)
    assert child.mutation_kind == "merge"
    assert degraded is False
    assert len(lm.calls) == 1


# --- Prompt content ----------------------------------------------------------


def test_template_includes_both_parents():
    """Both parent texts and their formatted accuracy values must appear in the prompt."""
    parent_acc = _mk_candidate(
        "ACC_PARENT_TEXT_MARKER: think step by step before answering.", accuracy=0.823
    )
    parent_rate = _mk_candidate("RATE_PARENT_TEXT_MARKER: answer.", accuracy=0.401)
    lm = _RecordingLM()
    reflector = Reflector(reflector_lm=lm)

    reflector.mutate_merge(parent_acc, parent_rate, _mk_rd_asi(), generation=0)

    assert len(lm.calls) == 1
    prompt = lm.calls[0]

    # Both parent texts present.
    assert "ACC_PARENT_TEXT_MARKER" in prompt
    assert "RATE_PARENT_TEXT_MARKER" in prompt

    # Accuracy values formatted to 3dp.
    assert "0.823" in prompt
    assert "0.401" in prompt

    # Both gradient blocks present.
    assert "failure mode: model skipped multi-hop chaining." in prompt
    assert "parent_rate's leading politeness span is filler." in prompt


# --- Two-failure fallback returns ACC parent --------------------------------


def test_two_failures_returns_acc_parent():
    parent_acc = _mk_candidate("acc parent body", accuracy=0.9)
    parent_rate = _mk_candidate("rate parent body", accuracy=0.3)
    lm = _ScriptedLM(["garbage one", "still garbage two"])
    reflector = Reflector(reflector_lm=lm)

    child, degraded = reflector.mutate_merge(
        parent_acc, parent_rate, _mk_rd_asi(), generation=4
    )

    # Critically: fallback uses the ACCURACY-strong parent, not the rate-strong one.
    assert child.text == parent_acc.text
    assert child.text != parent_rate.text
    assert child.parent_ids == (parent_acc.id, parent_rate.id)
    assert child.mutation_kind == "merge"
    assert degraded is True
    assert len(lm.calls) == 2


# --- Metadata propagation ----------------------------------------------------


def test_generation_propagates():
    parent_acc = _mk_candidate("acc body", accuracy=0.8)
    parent_rate = _mk_candidate("rate body", accuracy=0.2)
    lm = _ScriptedLM(["<<<NEW_PROMPT>>>x<<<END>>>"])
    reflector = Reflector(reflector_lm=lm)

    child, _ = reflector.mutate_merge(parent_acc, parent_rate, _mk_rd_asi(), generation=11)

    assert child.generation == 11
