"""Unit tests for EvaluatorRunner with mocked adapter + LM."""

from __future__ import annotations

from collections import namedtuple
from typing import Any

import pytest

from rdrpe.evaluators import runner as runner_mod
from rdrpe.evaluators.runner import EvaluatorRunner, _content_hash
from rdrpe.optimization.trace import ExecutionTrace

# Mimic the shape of gepa.core.adapter.EvaluationBatch enough for our consumer.
_EvalBatch = namedtuple("_EvalBatch", ["outputs", "scores", "trajectories"])
_TrajRec = namedtuple("_TrajRec", ["example", "prompt", "output", "score", "feedback"])


class _FakeUsage:
    def __init__(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class _FakeExample:
    def __init__(self, ex_id: str, input_text: str, type_: str | None = None) -> None:
        self.id = ex_id
        self.input = input_text
        if type_ is not None:
            self.type = type_


class _FakeLM:
    """Captures messages, returns scripted responses, sets _last_usage per call."""

    def __init__(self, responses: list[str], usages: list[_FakeUsage]) -> None:
        self._responses = list(responses)
        self._usages = list(usages)
        self.calls: list[Any] = []
        self._last_usage: _FakeUsage | None = None

    def __call__(self, prompt: Any) -> str:
        idx = len(self.calls)
        self.calls.append(prompt)
        self._last_usage = self._usages[idx]
        return self._responses[idx]


class _FakeAdapter:
    """Calls task_lm once per example and returns a synthetic EvaluationBatch."""

    def __init__(self, task_lm: Any) -> None:
        self._lm = task_lm

    def evaluate(
        self,
        batch: list[Any],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> _EvalBatch:
        prompt = candidate["system_prompt"]
        outputs: list[dict[str, str]] = []
        scores: list[float] = []
        trajectories: list[_TrajRec] = []
        for i, example in enumerate(batch):
            messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": example.input},
            ]
            response = self._lm(messages)
            # Trivial scorer: 1.0 if the example index is even, 0.0 otherwise.
            score = 1.0 if i % 2 == 0 else 0.0
            outputs.append({"response": response})
            scores.append(score)
            trajectories.append(
                _TrajRec(
                    example=example,
                    prompt=prompt,
                    output=response,
                    score=score,
                    feedback="",
                )
            )
        return _EvalBatch(
            outputs=outputs,
            scores=scores,
            trajectories=trajectories if capture_traces else None,
        )


@pytest.fixture
def patched_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch get_adapter inside the runner module to return our fake adapter."""

    def _factory(benchmark: str, task_lm: Any = None) -> _FakeAdapter:
        return _FakeAdapter(task_lm)

    monkeypatch.setattr(runner_mod, "get_adapter", _factory)


def test_evaluate_candidate_returns_one_trace_per_example(patched_adapter: None) -> None:
    examples = [
        _FakeExample("ex-0", "Q0", type_="bridge"),
        _FakeExample("ex-1", "Q1", type_="comparison"),
        _FakeExample("ex-2", "Q2", type_="bridge"),
    ]
    lm = _FakeLM(
        responses=["A0", "A1", "A2"],
        usages=[_FakeUsage(10, 1), _FakeUsage(11, 2), _FakeUsage(12, 3)],
    )
    runner = EvaluatorRunner("hotpotqa", lm)
    traces = runner.evaluate_candidate("You are a helpful assistant.", examples)

    assert len(traces) == len(examples)
    assert all(isinstance(t, ExecutionTrace) for t in traces)


def test_evaluate_candidate_scores_are_floats_in_unit_interval(
    patched_adapter: None,
) -> None:
    examples = [_FakeExample(f"ex-{i}", f"Q{i}") for i in range(4)]
    lm = _FakeLM(
        responses=[f"A{i}" for i in range(4)],
        usages=[_FakeUsage(5 + i, i + 1) for i in range(4)],
    )
    runner = EvaluatorRunner("hotpotqa", lm)
    traces = runner.evaluate_candidate("seed prompt", examples)

    for t in traces:
        assert isinstance(t.score, float)
        assert 0.0 <= t.score <= 1.0


def test_prompt_id_matches_content_hash(patched_adapter: None) -> None:
    examples = [_FakeExample("ex-0", "Q0")]
    lm = _FakeLM(responses=["A0"], usages=[_FakeUsage(7, 2)])
    runner = EvaluatorRunner("hotpotqa", lm)
    prompt = "Be concise. Answer in one word."
    traces = runner.evaluate_candidate(prompt, examples)

    assert traces[0].prompt_id == _content_hash(prompt)


def test_traces_have_nonempty_raw_output(patched_adapter: None) -> None:
    examples = [_FakeExample(f"ex-{i}", f"Q{i}") for i in range(3)]
    lm = _FakeLM(
        responses=["alpha", "beta", "gamma"],
        usages=[_FakeUsage(3, 1) for _ in range(3)],
    )
    runner = EvaluatorRunner("hotpotqa", lm)
    traces = runner.evaluate_candidate("p", examples)

    for t in traces:
        assert t.raw_output != ""


def test_per_call_token_attribution_is_per_example(patched_adapter: None) -> None:
    """Each trace should pick up the usage from ITS own LM call, not the last one."""
    examples = [_FakeExample(f"ex-{i}", f"Q{i}") for i in range(3)]
    lm = _FakeLM(
        responses=["a", "b", "c"],
        usages=[
            _FakeUsage(prompt_tokens=10, completion_tokens=1),
            _FakeUsage(prompt_tokens=20, completion_tokens=2),
            _FakeUsage(prompt_tokens=30, completion_tokens=3),
        ],
    )
    runner = EvaluatorRunner("hotpotqa", lm)
    traces = runner.evaluate_candidate("p", examples)

    assert [t.input_tokens for t in traces] == [10, 20, 30]
    assert [t.output_tokens for t in traces] == [1, 2, 3]


def test_same_example_yields_stable_ids(patched_adapter: None) -> None:
    """Re-running the same prompt on the same example yields identical IDs."""
    examples = [_FakeExample("ex-stable", "What is 2+2?")]
    lm = _FakeLM(responses=["4"], usages=[_FakeUsage(4, 1)])
    runner = EvaluatorRunner("hotpotqa", lm)
    prompt = "Answer the question."

    traces_a = runner.evaluate_candidate(prompt, examples)
    # Reuse the same examples list — second pass must produce the same IDs.
    lm2 = _FakeLM(responses=["4"], usages=[_FakeUsage(4, 1)])
    runner2 = EvaluatorRunner("hotpotqa", lm2)
    traces_b = runner2.evaluate_candidate(prompt, examples)

    assert traces_a[0].example_id == traces_b[0].example_id
    assert traces_a[0].prompt_id == traces_b[0].prompt_id


def test_hotpotqa_stratum_uses_type_field_when_present(patched_adapter: None) -> None:
    examples = [
        _FakeExample("ex-0", "Q0", type_="bridge"),
        _FakeExample("ex-1", "Q1", type_="comparison"),
    ]
    lm = _FakeLM(
        responses=["a", "b"],
        usages=[_FakeUsage(1, 1), _FakeUsage(1, 1)],
    )
    runner = EvaluatorRunner("hotpotqa", lm)
    traces = runner.evaluate_candidate("p", examples)

    assert [t.stratum for t in traces] == ["bridge", "comparison"]


def test_hotpotqa_stratum_falls_back_to_unknown(patched_adapter: None) -> None:
    examples = [_FakeExample("ex-0", "Q0")]  # no .type attribute
    lm = _FakeLM(responses=["a"], usages=[_FakeUsage(1, 1)])
    runner = EvaluatorRunner("hotpotqa", lm)
    traces = runner.evaluate_candidate("p", examples)

    assert traces[0].stratum == "unknown"


def test_example_id_falls_back_to_input_hash_when_id_missing(
    patched_adapter: None,
) -> None:
    class _NoIdExample:
        def __init__(self, input_text: str) -> None:
            self.input = input_text

    ex = _NoIdExample("a unique question 12345")
    lm = _FakeLM(responses=["x"], usages=[_FakeUsage(1, 1)])
    runner = EvaluatorRunner("hotpotqa", lm)
    traces = runner.evaluate_candidate("p", [ex])

    assert traces[0].example_id == _content_hash("a unique question 12345")
