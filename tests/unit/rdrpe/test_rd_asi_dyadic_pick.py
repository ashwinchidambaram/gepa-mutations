"""Verify the RD-ASI synthesizer picks best/worst traces correctly (D11).

D11 says: for a given candidate prompt, RD-ASI compares the worst-scoring and
best-scoring inputs from a single rollout. These tests confirm the synthesizer
extracts the correct extremes by inspecting what gets sent to the reflector.
"""

from __future__ import annotations

from rdrpe.optimization.candidate import PromptCandidate
from rdrpe.optimization.rd_asi import RDASISynthesizer
from rdrpe.optimization.trace import ExecutionTrace


class _RecordingLM:
    """Test double that records every prompt it is called with."""

    def __init__(self, response: str = '{"utility_gradient": "u", "rate_gradient": "r"}'):
        self.calls: list[str] = []
        self.response = response

    def __call__(self, prompt: str) -> str:
        self.calls.append(prompt)
        return self.response


def _mk_trace(example_id: str, score: float, input_text: str, raw_output: str) -> ExecutionTrace:
    return ExecutionTrace(
        example_id=example_id,
        prompt_id="cand1",
        input=input_text,
        raw_output=raw_output,
        parsed_answer=raw_output,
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


def test_synthesizer_picks_max_score_as_best_and_min_as_worst():
    """3 traces with scores [0.1, 0.5, 0.9] → 0.9 is best, 0.1 is worst."""
    candidate = _mk_candidate()
    traces = [
        _mk_trace("ex_low", 0.1, "INPUT_LOW_MARKER", "OUTPUT_LOW_MARKER"),
        _mk_trace("ex_mid", 0.5, "INPUT_MID_MARKER", "OUTPUT_MID_MARKER"),
        _mk_trace("ex_high", 0.9, "INPUT_HIGH_MARKER", "OUTPUT_HIGH_MARKER"),
    ]
    lm = _RecordingLM()
    synth = RDASISynthesizer(reflector_lm=lm, run_dir=None)

    synth.synthesize(candidate, traces, generation=0)

    assert len(lm.calls) == 1, "expected exactly one LM call when JSON parses on first try"
    prompt = lm.calls[0]

    # The prompt template renders BEST_TRACE before WORST_TRACE — verify
    # ordering by index of marker substrings.
    high_input_idx = prompt.index("INPUT_HIGH_MARKER")
    high_output_idx = prompt.index("OUTPUT_HIGH_MARKER")
    low_input_idx = prompt.index("INPUT_LOW_MARKER")
    low_output_idx = prompt.index("OUTPUT_LOW_MARKER")

    # Best block (0.9) appears before worst block (0.1).
    assert high_input_idx < low_input_idx
    assert high_output_idx < low_output_idx

    # Mid trace (0.5) must NOT appear at all — only extremes are sent.
    assert "INPUT_MID_MARKER" not in prompt
    assert "OUTPUT_MID_MARKER" not in prompt

    # Sanity: best score and worst score should be reflected in the rendered blocks.
    assert "score: 0.900" in prompt
    assert "score: 0.100" in prompt


def test_synthesizer_handles_two_trace_input():
    """2 traces — best+worst still well-defined."""
    candidate = _mk_candidate()
    traces = [
        _mk_trace("a", 0.2, "INPUT_A", "OUTPUT_A"),
        _mk_trace("b", 0.8, "INPUT_B", "OUTPUT_B"),
    ]
    lm = _RecordingLM()
    synth = RDASISynthesizer(reflector_lm=lm, run_dir=None)

    synth.synthesize(candidate, traces, generation=0)

    prompt = lm.calls[0]
    # Best (0.8 → INPUT_B) should appear before worst (0.2 → INPUT_A).
    assert prompt.index("INPUT_B") < prompt.index("INPUT_A")


def test_synthesizer_handles_tie_scores_without_crash():
    """Two traces with identical scores — max/min still return SOMETHING."""
    candidate = _mk_candidate()
    traces = [
        _mk_trace("a", 0.5, "INPUT_A", "OUTPUT_A"),
        _mk_trace("b", 0.5, "INPUT_B", "OUTPUT_B"),
    ]
    lm = _RecordingLM()
    synth = RDASISynthesizer(reflector_lm=lm, run_dir=None)

    rdasi = synth.synthesize(candidate, traces, generation=0)
    # No exception, parses fine.
    assert rdasi.degraded is False
