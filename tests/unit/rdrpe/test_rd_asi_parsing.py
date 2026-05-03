"""Tests for RD-ASI JSON robustness, retry, degraded fallback, and persistence."""

from __future__ import annotations

import json
from pathlib import Path

from rdrpe.optimization.candidate import PromptCandidate
from rdrpe.optimization.rd_asi import RDASI, RDASISynthesizer
from rdrpe.optimization.trace import ExecutionTrace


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


def _mk_trace(example_id: str, score: float) -> ExecutionTrace:
    return ExecutionTrace(
        example_id=example_id,
        prompt_id="cand1",
        input=f"input-{example_id}",
        raw_output=f"output-{example_id}",
        parsed_answer=f"output-{example_id}",
        score=score,
        input_tokens=10,
        output_tokens=20,
        stratum="bridge",
    )


def _mk_candidate() -> PromptCandidate:
    return PromptCandidate.from_text(
        text="You are a helpful assistant.",
        parent_ids=(),
        mutation_kind="seed",
        accuracy=0.5,
        token_count=5,
        consistency=1.0,
        generation=0,
        scores_per_example={},
        strata_per_example={},
    )


def _two_traces() -> list[ExecutionTrace]:
    return [_mk_trace("low", 0.1), _mk_trace("high", 0.9)]


# --- Parsing happy paths ----------------------------------------------------


def test_clean_json_parses():
    lm = _ScriptedLM(['{"utility_gradient": "u text", "rate_gradient": "r text"}'])
    synth = RDASISynthesizer(reflector_lm=lm, run_dir=None)

    rdasi = synth.synthesize(_mk_candidate(), _two_traces(), generation=0)

    assert rdasi.utility_gradient == "u text"
    assert rdasi.rate_gradient == "r text"
    assert rdasi.degraded is False
    assert rdasi.raw_text is None
    assert len(lm.calls) == 1


def test_fenced_json_parses():
    """Reflector wraps JSON in ```json ... ``` fence — extractor strips it."""
    payload = '{"utility_gradient": "uu", "rate_gradient": "rr"}'
    lm = _ScriptedLM([f"```json\n{payload}\n```"])
    synth = RDASISynthesizer(reflector_lm=lm, run_dir=None)

    rdasi = synth.synthesize(_mk_candidate(), _two_traces(), generation=0)

    assert rdasi.utility_gradient == "uu"
    assert rdasi.rate_gradient == "rr"
    assert rdasi.degraded is False
    assert len(lm.calls) == 1


def test_extra_prose_then_json_parses():
    """Reflector emits chatter then JSON — fallback finds the {...} substring."""
    raw = (
        "Sure, here is the analysis you asked for.\n\n"
        '{"utility_gradient": "the worst trace failed because X",'
        ' "rate_gradient": "paragraph 2 is filler"}\n'
        "Hope this helps!"
    )
    lm = _ScriptedLM([raw])
    synth = RDASISynthesizer(reflector_lm=lm, run_dir=None)

    rdasi = synth.synthesize(_mk_candidate(), _two_traces(), generation=0)

    assert rdasi.utility_gradient == "the worst trace failed because X"
    assert rdasi.rate_gradient == "paragraph 2 is filler"
    assert rdasi.degraded is False


# --- Retry path -------------------------------------------------------------


def test_malformed_then_retry_then_success():
    """Garbage on call 1, valid JSON on call 2 → final RDASI is valid (degraded=False)."""
    lm = _ScriptedLM(
        [
            "this is not JSON at all, just words",
            '{"utility_gradient": "after retry", "rate_gradient": "ok"}',
        ]
    )
    synth = RDASISynthesizer(reflector_lm=lm, run_dir=None)

    rdasi = synth.synthesize(_mk_candidate(), _two_traces(), generation=0)

    assert rdasi.degraded is False
    assert rdasi.utility_gradient == "after retry"
    assert rdasi.rate_gradient == "ok"
    assert len(lm.calls) == 2
    # Retry prompt must include the strict-prefix sentinel.
    assert lm.calls[1].startswith(RDASISynthesizer.STRICT_RETRY_PREFIX)


# --- Degraded fallback ------------------------------------------------------


def test_two_failures_returns_degraded():
    """Garbage on both calls → degraded=True, raw_text populated with the retry response."""
    lm = _ScriptedLM(
        [
            "garbage one",
            "still garbage two",
        ]
    )
    synth = RDASISynthesizer(reflector_lm=lm, run_dir=None)

    rdasi = synth.synthesize(_mk_candidate(), _two_traces(), generation=0)

    assert rdasi.degraded is True
    assert rdasi.raw_text == "still garbage two"
    assert rdasi.utility_gradient == ""
    assert rdasi.rate_gradient == ""
    assert len(lm.calls) == 2


# --- Persistence ------------------------------------------------------------


def test_persistence_writes_jsonfile(tmp_path: Path):
    """run_dir set → rd_asi_<candidate_id>.json under generations/<gen>/."""
    lm = _ScriptedLM(['{"utility_gradient": "u", "rate_gradient": "r"}'])
    synth = RDASISynthesizer(reflector_lm=lm, run_dir=tmp_path)

    candidate = _mk_candidate()
    synth.synthesize(candidate, _two_traces(), generation=0)

    expected_path = tmp_path / "generations" / "0000" / f"rd_asi_{candidate.id}.json"
    assert expected_path.exists(), f"expected RD-ASI artifact at {expected_path}"

    # Round-trip through pydantic to confirm the file is valid RDASI JSON.
    loaded = RDASI(**json.loads(expected_path.read_text(encoding="utf-8")))
    assert loaded.utility_gradient == "u"
    assert loaded.rate_gradient == "r"
    assert loaded.degraded is False


def test_persistence_writes_for_higher_generation(tmp_path: Path):
    """generation=7 → directory named 0007."""
    lm = _ScriptedLM(['{"utility_gradient": "u", "rate_gradient": "r"}'])
    synth = RDASISynthesizer(reflector_lm=lm, run_dir=tmp_path)

    candidate = _mk_candidate()
    synth.synthesize(candidate, _two_traces(), generation=7)

    expected_path = tmp_path / "generations" / "0007" / f"rd_asi_{candidate.id}.json"
    assert expected_path.exists()


# --- Empty traces edge case -------------------------------------------------


class _CountingLM:
    def __init__(self):
        self.call_count = 0

    def __call__(self, prompt: str) -> str:  # pragma: no cover - must not be reached
        self.call_count += 1
        return '{"utility_gradient": "", "rate_gradient": ""}'


def test_no_traces_returns_degraded_without_lm_call():
    """Empty traces → degraded RDASI returned immediately, LM is never called."""
    lm = _CountingLM()
    synth = RDASISynthesizer(reflector_lm=lm, run_dir=None)

    rdasi = synth.synthesize(_mk_candidate(), traces=[], generation=0)

    assert rdasi.degraded is True
    assert lm.call_count == 0
    # Sentinel content makes it obvious the synthesis was skipped.
    assert "no traces" in rdasi.utility_gradient.lower()
    assert "no traces" in rdasi.rate_gradient.lower()
