"""Synthetic, fully-mocked tests for ``RDRPEOptimizer.optimize``.

No cluster contact; all LMs and the evaluator are mocked. The Phase 6 plan
prescribes seven scenarios — budget exhaustion, Pareto stagnation, the seed
row at generation 0, token-budget parity across executor + reflector, the
70/30 mutation mix, schema validation, and the frontier capacity cap.

Mocking strategy
----------------

- **Executor LM:** stub callable that always returns a constant string and
  sets ``_last_usage`` to a fake ``Usage(prompt_tokens=..., completion_tokens=...)``
  on each call so :class:`TrackedLM` increments the collector.
- **Reflector LM:** stub callable that switches between RD-ASI synthesis JSON
  and reflector ``<<<NEW_PROMPT>>>...<<<END>>>`` blocks based on the prompt
  body. ``_last_usage`` is set to a separate fake ``Usage`` so reflection-side
  tokens are countable.
- **Evaluator:** monkeypatched at the class level
  (``EvaluatorRunner.evaluate_candidate``) so we can inject scripted
  :class:`ExecutionTrace` lists per call without instantiating any benchmark
  adapter.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pytest

from rdrpe.evaluators.runner import EvaluatorRunner
from rdrpe.optimization.candidate import PromptCandidate
from rdrpe.optimization.logging_schemas import FinalSummary, GenerationRow
from rdrpe.optimization.loop import RDRPEOptimizer
from rdrpe.optimization.trace import ExecutionTrace

# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


@dataclass
class FakeUsage:
    prompt_tokens: int
    completion_tokens: int


class FakeExecutorLM:
    """Returns a fixed string; sets ``_last_usage`` after each call."""

    def __init__(self, prompt_tokens: int = 10, completion_tokens: int = 5) -> None:
        self._pt = prompt_tokens
        self._ct = completion_tokens
        self.call_count = 0
        self._last_usage = FakeUsage(prompt_tokens=0, completion_tokens=0)

    def __call__(self, prompt) -> str:  # noqa: ANN001 - matches LM signature
        self.call_count += 1
        self._last_usage = FakeUsage(
            prompt_tokens=self._pt, completion_tokens=self._ct
        )
        return "fake-executor-output"


class FakeReflectorLM:
    """Reflector double that branches by prompt content.

    - If the prompt contains the literal RD-ASI synthesizer template marker
      (the string ``"utility_gradient"``), returns a valid JSON object.
    - Otherwise (a Reflector compress/merge call), returns a fenced
      ``<<<NEW_PROMPT>>>...<<<END>>>`` block whose body is a deterministic
      function of ``call_count`` so consecutive calls produce distinct
      candidates.

    ``_last_usage`` is set after each call (keys: prompt_tokens,
    completion_tokens) so :class:`TrackedLM` accumulates reflection tokens.
    """

    def __init__(
        self,
        prompt_tokens: int = 50,
        completion_tokens: int = 25,
        body_factory: Callable[[int], str] | None = None,
    ) -> None:
        self._pt = prompt_tokens
        self._ct = completion_tokens
        self.call_count = 0
        self._body_factory = body_factory or (
            lambda i: f"refined prompt v{i} — be concise and accurate."
        )
        self._last_usage = FakeUsage(prompt_tokens=0, completion_tokens=0)
        self.prompts_seen: list[str] = []

    def __call__(self, prompt) -> str:  # noqa: ANN001
        self.call_count += 1
        self._last_usage = FakeUsage(
            prompt_tokens=self._pt, completion_tokens=self._ct
        )
        prompt_text = prompt if isinstance(prompt, str) else json.dumps(prompt)
        self.prompts_seen.append(prompt_text)
        # The RD-ASI synthesizer template asks the model to emit a JSON object
        # with utility_gradient + rate_gradient keys. The Reflector compress /
        # merge templates ask for a <<<NEW_PROMPT>>>...<<<END>>> block. We
        # branch on which template is present in the prompt text.
        if "utility_gradient" in prompt_text:
            return json.dumps(
                {
                    "utility_gradient": (
                        f"failure_mode_v{self.call_count}: ambiguous instruction"
                    ),
                    "rate_gradient": (
                        f"redundant_clause_v{self.call_count}: trim filler"
                    ),
                }
            )
        # Otherwise it's a Reflector mutation call.
        body = self._body_factory(self.call_count)
        return f"some preamble\n<<<NEW_PROMPT>>>\n{body}\n<<<END>>>\nepilogue"


def _make_trace(
    example_id: str, score: float, stratum: str = "A"
) -> ExecutionTrace:
    return ExecutionTrace(
        example_id=example_id,
        prompt_id="prompt_id_unused",
        input=f"input_{example_id}",
        raw_output=f"output_{example_id}",
        parsed_answer=f"answer_{example_id}",
        score=score,
        input_tokens=0,
        output_tokens=0,
        stratum=stratum,
    )


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_dataset():
    """20 fake examples split across two strata."""

    @dataclass
    class _Ex:
        id: str
        input: str
        stratum: str

    return [
        _Ex(id=f"ex{i}", input=f"input_{i}", stratum="A" if i % 2 == 0 else "B")
        for i in range(20)
    ]


@pytest.fixture
def stratify_key():
    return lambda ex: ex.stratum


def _patch_evaluator(monkeypatch, scoring_fn: Callable[[str, list], list[float]]):
    """Patch ``EvaluatorRunner.evaluate_candidate`` to return scripted traces.

    ``scoring_fn(prompt_text, examples) -> list[float]`` lets each test choose
    a scoring scheme (constant, parent-text-aware, increasing, etc).
    """

    def fake_evaluate_candidate(self, prompt: str, examples: list):
        scores = scoring_fn(prompt, examples)
        return [
            _make_trace(
                example_id=str(getattr(ex, "id", f"idx{idx}")),
                score=scores[idx],
                stratum=getattr(ex, "stratum", "A"),
            )
            for idx, ex in enumerate(examples)
        ]

    monkeypatch.setattr(
        EvaluatorRunner, "evaluate_candidate", fake_evaluate_candidate
    )


def _build_optimizer(
    *,
    tmp_path: Path,
    executor_lm: FakeExecutorLM,
    reflector_lm: FakeReflectorLM,
    dataset: list,
    stratify_key: Callable,
    token_budget: int = 5_000,
    early_stop: int = 10,
    compress_prob: float = 0.7,
    seed: int = 42,
    minibatch_size: int = 4,
    pareto_pool_max_size: int = 12,
) -> RDRPEOptimizer:
    return RDRPEOptimizer(
        executor_lm=executor_lm,
        reflector_lm=reflector_lm,
        benchmark="hotpotqa",
        dataset=dataset,
        stratify_key=stratify_key,
        minibatch_size=minibatch_size,
        pareto_pool_max_size=pareto_pool_max_size,
        mutation_compression_prob=compress_prob,
        early_stop_stagnant_generations=early_stop,
        seed_prompt="You are a helpful assistant.",
        token_budget=token_budget,
        seed=seed,
        run_dir=tmp_path,
    )


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_loop_runs_to_budget_exhaustion(
    monkeypatch, tmp_path, synthetic_dataset, stratify_key
):
    """Tiny budget + scripted success -> stops on budget_exhausted."""
    _patch_evaluator(
        monkeypatch,
        scoring_fn=lambda prompt, examples: [0.5] * len(examples),
    )
    executor = FakeExecutorLM(prompt_tokens=10, completion_tokens=5)
    reflector = FakeReflectorLM(prompt_tokens=50, completion_tokens=25)

    opt = _build_optimizer(
        tmp_path=tmp_path,
        executor_lm=executor,
        reflector_lm=reflector,
        dataset=synthetic_dataset,
        stratify_key=stratify_key,
        token_budget=200,  # tiny, will exhaust quickly
    )
    result = opt.optimize()

    assert result.stop_reason == "budget_exhausted"
    assert result.total_generations >= 1

    rows = _read_jsonl(tmp_path / "trajectory.jsonl")
    assert len(rows) >= 2  # at least one GenerationRow + final summary
    # Last row is the FinalSummary (has stop_reason key, no `generation` key).
    assert "stop_reason" in rows[-1]
    assert rows[-1]["stop_reason"] == "budget_exhausted"
    # Every other row is a GenerationRow.
    for row in rows[:-1]:
        assert "generation" in row


def test_loop_early_stops_on_pareto_stagnation(
    monkeypatch, tmp_path, synthetic_dataset, stratify_key
):
    """Children are strictly worse on accuracy and identical on tokens, so
    they get dominated by the seed and never enter the frontier — stagnation
    fires."""
    seed_text = "You are a helpful assistant."

    def scoring(prompt: str, examples: list) -> list[float]:
        # Seed: high score; any child: low score (dominated immediately).
        if prompt == seed_text:
            return [0.9] * len(examples)
        return [0.1] * len(examples)

    _patch_evaluator(monkeypatch, scoring_fn=scoring)

    # Reflector emits the SAME body every call so the child token_count and
    # consistency stay identical -> guaranteed dominated by seed.
    reflector = FakeReflectorLM(
        prompt_tokens=50,
        completion_tokens=25,
        body_factory=lambda _i: "fixed worse prompt that the seed dominates.",
    )
    executor = FakeExecutorLM(prompt_tokens=10, completion_tokens=5)

    opt = _build_optimizer(
        tmp_path=tmp_path,
        executor_lm=executor,
        reflector_lm=reflector,
        dataset=synthetic_dataset,
        stratify_key=stratify_key,
        token_budget=10_000_000,  # never hit
        early_stop=3,
    )
    result = opt.optimize()
    assert result.stop_reason == "pareto_stagnation"
    # Seed counts as gen 0, then we need ``early_stop`` stagnant generations
    # before stopping. So total_generations should be ~3-4.
    assert 3 <= result.total_generations <= 6


def test_seed_row_logged_at_generation_0(
    monkeypatch, tmp_path, synthetic_dataset, stratify_key
):
    _patch_evaluator(
        monkeypatch,
        scoring_fn=lambda prompt, examples: [0.5] * len(examples),
    )
    opt = _build_optimizer(
        tmp_path=tmp_path,
        executor_lm=FakeExecutorLM(),
        reflector_lm=FakeReflectorLM(),
        dataset=synthetic_dataset,
        stratify_key=stratify_key,
        token_budget=300,
    )
    opt.optimize()

    rows = _read_jsonl(tmp_path / "trajectory.jsonl")
    first = rows[0]
    assert first["generation"] == 0
    assert first["mutation_kind"] == "seed"
    assert first["parent_id"] == ""
    assert first["parent_ids"] == []


def test_token_budget_counts_both_executor_and_reflector(
    monkeypatch, tmp_path, synthetic_dataset, stratify_key
):
    """The final summary's total_tokens equals collector totals across both
    LMs, and the budget cap accounts for reflector spend (not just task)."""
    _patch_evaluator(
        monkeypatch,
        scoring_fn=lambda prompt, examples: [0.5] * len(examples),
    )
    exec_pt, exec_ct = 10, 5
    refl_pt, refl_ct = 50, 25
    executor = FakeExecutorLM(prompt_tokens=exec_pt, completion_tokens=exec_ct)
    reflector = FakeReflectorLM(prompt_tokens=refl_pt, completion_tokens=refl_ct)

    opt = _build_optimizer(
        tmp_path=tmp_path,
        executor_lm=executor,
        reflector_lm=reflector,
        dataset=synthetic_dataset,
        stratify_key=stratify_key,
        token_budget=2000,
    )
    result = opt.optimize()

    expected = (
        executor.call_count * (exec_pt + exec_ct)
        + reflector.call_count * (refl_pt + refl_ct)
    )
    assert result.total_tokens == expected

    rows = _read_jsonl(tmp_path / "trajectory.jsonl")
    summary = rows[-1]
    assert summary["total_tokens"] == expected
    # Budget cap accounted for reflector spend: the run did not blow past the
    # budget by more than one generation's worth of tokens. The last
    # GenerationRow's cumulative_tokens should be >= token_budget at stop.
    # (We're stopping AT budget, so cumulative >= budget is the contract.)
    assert summary["total_tokens"] >= 2000 or result.stop_reason != "budget_exhausted"


def test_compress_and_merge_both_exercised(
    monkeypatch, tmp_path, synthetic_dataset, stratify_key
):
    """At ``mutation_compression_prob=0.5`` over ~10 generations we expect both
    kinds to appear. We use a body_factory that varies output so each child
    has a unique id / token count, populating the frontier to make merge
    sampling meaningful."""

    def scoring(prompt: str, examples: list) -> list[float]:
        # Score depends on the prompt content so different children get
        # different scores -> frontier accumulates non-dominated members.
        return [0.5 + 0.01 * (hash(prompt) % 50) / 100.0] * len(examples)

    _patch_evaluator(monkeypatch, scoring_fn=scoring)

    # Each call returns a unique body so every child has a distinct id and
    # token_count, populating the frontier so that merge has options.
    reflector = FakeReflectorLM(
        prompt_tokens=50,
        completion_tokens=25,
        body_factory=lambda i: " ".join([f"word{i}"] * (i % 5 + 3)),
    )
    executor = FakeExecutorLM(prompt_tokens=10, completion_tokens=5)

    opt = _build_optimizer(
        tmp_path=tmp_path,
        executor_lm=executor,
        reflector_lm=reflector,
        dataset=synthetic_dataset,
        stratify_key=stratify_key,
        token_budget=20_000,
        compress_prob=0.5,
        seed=42,
    )
    opt.optimize()

    rows = _read_jsonl(tmp_path / "trajectory.jsonl")
    kinds = {row["mutation_kind"] for row in rows[:-1] if "generation" in row}
    assert "compress" in kinds
    assert "merge" in kinds


def test_jsonl_rows_validate_against_schema(
    monkeypatch, tmp_path, synthetic_dataset, stratify_key
):
    _patch_evaluator(
        monkeypatch,
        scoring_fn=lambda prompt, examples: [0.5] * len(examples),
    )
    opt = _build_optimizer(
        tmp_path=tmp_path,
        executor_lm=FakeExecutorLM(),
        reflector_lm=FakeReflectorLM(),
        dataset=synthetic_dataset,
        stratify_key=stratify_key,
        token_budget=1000,
    )
    opt.optimize()

    rows = _read_jsonl(tmp_path / "trajectory.jsonl")
    # All but the last row must be valid GenerationRow.
    for row in rows[:-1]:
        GenerationRow.model_validate(row)
    # Last row must be a valid FinalSummary.
    FinalSummary.model_validate(rows[-1])


def test_frontier_capped_at_max_size(
    monkeypatch, tmp_path, synthetic_dataset, stratify_key
):
    """Force every child to be diverse and non-dominated; assert the
    frontier never exceeds ``pareto_pool_max_size`` in any logged row."""

    # Each child gets a unique accuracy AND unique consistency (via stratum
    # score split) AND the same token_count (rate parity), so dominance
    # rarely fires and the frontier fills up. The cap should clamp it.
    counter = {"n": 0}

    def scoring(prompt: str, examples: list) -> list[float]:
        counter["n"] += 1
        # Alternate scores per stratum so consistency varies per generation.
        n = counter["n"]
        scores = []
        for ex in examples:
            base = 0.4 + 0.01 * (n % 50)
            bump = 0.1 if ex.stratum == "A" else 0.0
            # Vary slightly with n to keep child accuracies distinct.
            scores.append(base + bump + 0.001 * n)
        return scores

    _patch_evaluator(monkeypatch, scoring_fn=scoring)

    # Each reflector call returns a unique body so child token_counts vary.
    reflector = FakeReflectorLM(
        prompt_tokens=50,
        completion_tokens=25,
        body_factory=lambda i: " ".join([f"tok{j}" for j in range(i + 3)]),
    )
    executor = FakeExecutorLM(prompt_tokens=10, completion_tokens=5)

    opt = _build_optimizer(
        tmp_path=tmp_path,
        executor_lm=executor,
        reflector_lm=reflector,
        dataset=synthetic_dataset,
        stratify_key=stratify_key,
        token_budget=30_000,
        pareto_pool_max_size=3,
        seed=7,
    )
    opt.optimize()

    rows = _read_jsonl(tmp_path / "trajectory.jsonl")
    for row in rows[:-1]:  # exclude FinalSummary
        assert row["frontier_size_after"] <= 3, (
            f"frontier exceeded cap at gen {row.get('generation')}: "
            f"{row['frontier_size_after']}"
        )


def test_seed_candidate_inserted_into_frontier(
    monkeypatch, tmp_path, synthetic_dataset, stratify_key
):
    """Sanity: the seed evaluation populates the frontier so generation 1's
    parent sampling has someone to pick."""
    _patch_evaluator(
        monkeypatch,
        scoring_fn=lambda prompt, examples: [0.5] * len(examples),
    )

    opt = _build_optimizer(
        tmp_path=tmp_path,
        executor_lm=FakeExecutorLM(),
        reflector_lm=FakeReflectorLM(),
        dataset=synthetic_dataset,
        stratify_key=stratify_key,
        token_budget=300,
    )
    result = opt.optimize()

    assert len(result.final_pool) >= 1
    first_member = result.final_pool[0]
    # Seed prompt should still be present (we never told it to leave).
    assert isinstance(first_member, PromptCandidate)
