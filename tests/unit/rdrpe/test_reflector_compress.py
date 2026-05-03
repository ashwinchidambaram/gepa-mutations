"""Tests for Reflector COMPRESS mutation.

Covers fenced-output extraction (clean and prose-wrapped), the one-retry
recovery path, the two-failure degraded fallback, and child metadata
propagation (parent_ids, mutation_kind, generation, token_count).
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


def _mk_parent(
    text: str = "You are a verbose helpful assistant. Please be polite.",
) -> PromptCandidate:
    return PromptCandidate.from_text(
        text=text,
        parent_ids=(),
        mutation_kind="seed",
        accuracy=0.5,
        token_count=count_tokens(text),
        consistency=1.0,
        generation=0,
        scores_per_example={},
        strata_per_example={},
    )


def _mk_rd_asi() -> RDASI:
    return RDASI(
        utility_gradient="The worst trace failed because it ignored multi-hop bridge questions.",
        rate_gradient='Spans like "please be polite" are filler and contribute nothing.',
        degraded=False,
        raw_text=None,
    )


# --- Clean extraction --------------------------------------------------------


def test_clean_extraction_returns_new_text():
    lm = _ScriptedLM(["<<<NEW_PROMPT>>>You are concise.<<<END>>>"])
    reflector = Reflector(reflector_lm=lm)
    parent = _mk_parent()

    child, degraded = reflector.mutate_compress(parent, _mk_rd_asi(), generation=1)

    assert child.text == "You are concise."
    assert child.parent_ids == (parent.id,)
    assert child.mutation_kind == "compress"
    assert degraded is False
    assert len(lm.calls) == 1


def test_extra_prose_around_markers_still_extracts():
    raw = (
        "Sure, here is the compressed prompt you requested.\n\n"
        "<<<NEW_PROMPT>>>\nAnswer the question.\n<<<END>>>\n\n"
        "Hope that helps!"
    )
    lm = _ScriptedLM([raw])
    reflector = Reflector(reflector_lm=lm)
    parent = _mk_parent()

    child, degraded = reflector.mutate_compress(parent, _mk_rd_asi(), generation=1)

    assert child.text == "Answer the question."
    assert degraded is False
    assert child.parent_ids == (parent.id,)
    assert child.mutation_kind == "compress"


# --- Retry path --------------------------------------------------------------


def test_first_attempt_fails_retry_succeeds_marks_degraded():
    """Garbage on call 1, valid markers on call 2 → child has new text AND degraded=True."""
    lm = _ScriptedLM(
        [
            "no markers here, just chatter",
            "<<<NEW_PROMPT>>>Recovered prompt.<<<END>>>",
        ]
    )
    reflector = Reflector(reflector_lm=lm)
    parent = _mk_parent()

    child, degraded = reflector.mutate_compress(parent, _mk_rd_asi(), generation=2)

    assert child.text == "Recovered prompt."
    assert degraded is True  # recovered, but the model had to be coerced
    assert child.parent_ids == (parent.id,)
    assert child.mutation_kind == "compress"
    assert len(lm.calls) == 2
    # Retry prompt must include the strict-prefix sentinel.
    assert lm.calls[1].startswith(
        "Your previous response did not contain the required "
        "<<<NEW_PROMPT>>>...<<<END>>> markers."
    )


# --- Two-failure degraded fallback ------------------------------------------


def test_two_failures_returns_parent_with_degraded_true():
    lm = _ScriptedLM(["garbage one", "still garbage two"])
    reflector = Reflector(reflector_lm=lm)
    parent = _mk_parent()

    child, degraded = reflector.mutate_compress(parent, _mk_rd_asi(), generation=3)

    assert child.text == parent.text
    assert child.parent_ids == (parent.id,)
    assert child.mutation_kind == "compress"
    assert degraded is True
    assert len(lm.calls) == 2


# --- Metadata propagation ----------------------------------------------------


def test_child_token_count_is_correct():
    """Mock returns a 5-word prompt → count_tokens should give 5."""
    new_text = "one two three four five"
    lm = _ScriptedLM([f"<<<NEW_PROMPT>>>{new_text}<<<END>>>"])
    reflector = Reflector(reflector_lm=lm)

    child, _ = reflector.mutate_compress(_mk_parent(), _mk_rd_asi(), generation=0)

    assert child.text == new_text
    assert child.token_count == 5
    assert child.token_count == count_tokens(new_text)


def test_generation_propagates():
    lm = _ScriptedLM(["<<<NEW_PROMPT>>>x<<<END>>>"])
    reflector = Reflector(reflector_lm=lm)

    child, _ = reflector.mutate_compress(_mk_parent(), _mk_rd_asi(), generation=7)

    assert child.generation == 7
