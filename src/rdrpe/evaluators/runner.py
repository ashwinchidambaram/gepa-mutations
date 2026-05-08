"""Wrap a benchmark adapter to emit one :class:`ExecutionTrace` per example.

``EvaluatorRunner`` is the bridge between RDRPE's optimization loop and the
existing ``gepa_mutations.benchmarks.evaluators`` adapter contract:

- ``get_adapter(benchmark, task_lm)`` returns an adapter whose
  ``evaluate(batch, candidate, capture_traces=True)`` yields an
  ``EvaluationBatch`` carrying ``scores`` and one ``TrajectoryRecord`` per
  example (fields: ``example``, ``prompt``, ``output``, ``score``,
  ``feedback``).
- For each example we emit one :class:`ExecutionTrace` row with the score,
  the raw output, an approximate per-call ``input_tokens``/``output_tokens``
  pair (captured by a transparent recording shim around the executor LM),
  and the example's stratum for D10 task-subset variance.

Per-example token attribution is best-effort in Phase 1 — Phase 8 owns
honest cumulative budget accounting via ``TrackedLM`` + ``MetricsCollector``.
"""

from __future__ import annotations

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from gepa_mutations.benchmarks.evaluators import get_adapter
from rdrpe.optimization.trace import ExecutionTrace


def _content_hash(text: str) -> str:
    """16-hex-char content hash; stable across processes and Python versions."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _stratum_for(example: Any, benchmark: str) -> str:
    """Return the D10 stratum key for an example.

    HotpotQA exposes ``type`` (``bridge``/``comparison``) once Phase 2 lands the
    loader extension; until then we fall through to ``"unknown"``.

    IFBench's loader stores ``constraints`` (a list); the stratum-by-instruction-id
    plumbing arrives in Phase 2 as a thin wrapper that attaches ``instruction_ids``.
    Until then we honor either field name and fall back to ``"misc"``.
    """
    if benchmark == "hotpotqa":
        return getattr(example, "type", None) or "unknown"
    if benchmark == "ifbench":
        ids = getattr(example, "instruction_ids", None) or []
        if ids:
            return ids[0]
        return "misc"
    return "unknown"


class _UsageRecordingLM:
    """Transparent shim that records per-call token usage on every invocation.

    Wraps the executor LM so each adapter ``self._lm(messages)`` call appends
    a ``(prompt_tokens, completion_tokens)`` pair to ``self.calls``. The
    underlying LM's ``_last_usage`` semantics are preserved.

    When ``thread_safe=True``, appends are guarded by a lock and ordering is
    preserved via an explicit index passed through thread-local storage.
    """

    def __init__(self, inner: Any, thread_safe: bool = False) -> None:
        self._inner = inner
        self.calls: list[tuple[int, int]] = []
        self._thread_safe = thread_safe
        self._lock = threading.Lock() if thread_safe else None
        # Thread-local storage for per-call index attribution in parallel mode.
        self._local = threading.local() if thread_safe else None

    def __call__(self, prompt: Any) -> str:
        out = self._inner(prompt)
        usage = getattr(self._inner, "_last_usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        if self._thread_safe:
            # In parallel mode, store usage in thread-local so the caller
            # (_evaluate_single) can retrieve it without index scrambling.
            assert self._local is not None
            self._local.last_usage = (in_tok, out_tok)
        else:
            self.calls.append((in_tok, out_tok))
        # Mirror _last_usage so callers that introspect the inner attribute
        # continue to work.
        self._last_usage = usage
        return out

    def get_thread_local_usage(self) -> tuple[int, int]:
        """Retrieve the last usage recorded by the calling thread (parallel mode)."""
        assert self._local is not None
        return getattr(self._local, "last_usage", (0, 0))

    def __getattr__(self, name: str) -> Any:
        # Delegate any attribute we didn't override to the wrapped LM
        # (e.g. ``model``, ``num_retries``, ``completion_kwargs``).
        return getattr(self._inner, name)


class EvaluatorRunner:
    """Run a candidate prompt against a minibatch and emit ExecutionTraces.

    When ``parallel_workers > 1``, per-example LM calls are dispatched via a
    :class:`ThreadPoolExecutor`. The underlying LM (litellm) is thread-safe;
    token attribution is handled via thread-local storage in the recording shim.
    """

    def __init__(
        self,
        benchmark: str,
        executor_lm: Any,
        parallel_workers: int = 1,
    ) -> None:
        self.benchmark = benchmark
        self._executor_lm = executor_lm
        self._parallel_workers = parallel_workers
        self._recording_lm = _UsageRecordingLM(
            executor_lm, thread_safe=(parallel_workers > 1)
        )
        self._adapter = get_adapter(benchmark, task_lm=self._recording_lm)

    def evaluate_candidate(
        self, prompt: str, examples: list
    ) -> list[ExecutionTrace]:
        """Score ``prompt`` against ``examples``; return one trace per example."""
        if self._parallel_workers > 1:
            return self._evaluate_parallel(prompt, examples)
        return self._evaluate_sequential(prompt, examples)

    def _evaluate_sequential(
        self, prompt: str, examples: list
    ) -> list[ExecutionTrace]:
        """Original sequential evaluation path (parallel_workers=1)."""
        prompt_id = _content_hash(prompt)
        candidate = {"system_prompt": prompt}

        # Reset per-call usage log so we can attribute tokens to each example.
        self._recording_lm.calls = []

        batch = self._adapter.evaluate(
            examples, candidate, capture_traces=True
        )

        scores = batch.scores
        trajectories = batch.trajectories or [None] * len(examples)
        usage_calls = list(self._recording_lm.calls)

        traces: list[ExecutionTrace] = []
        for idx, (example, score, traj) in enumerate(
            zip(examples, scores, trajectories)
        ):
            in_tok, out_tok = (
                usage_calls[idx] if idx < len(usage_calls) else (0, 0)
            )
            raw_input = str(getattr(example, "input", str(example)))
            raw_id = str(getattr(example, "id", "")) or _content_hash(raw_input)
            raw_output = str(getattr(traj, "output", "") or "")
            feedback = str(getattr(traj, "feedback", "") or "")
            traces.append(
                ExecutionTrace(
                    example_id=raw_id,
                    prompt_id=prompt_id,
                    input=raw_input,
                    raw_output=raw_output,
                    parsed_answer=raw_output,
                    score=float(score),
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    stratum=_stratum_for(example, self.benchmark),
                    feedback=feedback,
                )
            )
        return traces

    def _evaluate_single(
        self, prompt: str, prompt_id: str, example: Any
    ) -> ExecutionTrace:
        """Evaluate a single example — designed for ThreadPoolExecutor dispatch."""
        candidate = {"system_prompt": prompt}

        # Each thread gets its own adapter evaluate call with a single-element
        # batch. This is slightly less efficient than batch mode but enables
        # true parallelism without shared mutable state in the adapter.
        batch = self._adapter.evaluate(
            [example], candidate, capture_traces=True
        )

        score = batch.scores[0]
        traj = (batch.trajectories or [None])[0]

        # Retrieve usage from thread-local storage (set by _UsageRecordingLM).
        in_tok, out_tok = self._recording_lm.get_thread_local_usage()

        raw_input = str(getattr(example, "input", str(example)))
        raw_id = str(getattr(example, "id", "")) or _content_hash(raw_input)
        raw_output = str(getattr(traj, "output", "") or "")
        feedback = str(getattr(traj, "feedback", "") or "")

        return ExecutionTrace(
            example_id=raw_id,
            prompt_id=prompt_id,
            input=raw_input,
            raw_output=raw_output,
            parsed_answer=raw_output,
            score=float(score),
            input_tokens=in_tok,
            output_tokens=out_tok,
            stratum=_stratum_for(example, self.benchmark),
            feedback=feedback,
        )

    def _evaluate_parallel(
        self, prompt: str, examples: list
    ) -> list[ExecutionTrace]:
        """Parallel evaluation via ThreadPoolExecutor."""
        prompt_id = _content_hash(prompt)
        results: list[ExecutionTrace | None] = [None] * len(examples)

        with ThreadPoolExecutor(max_workers=self._parallel_workers) as pool:
            futures = {
                pool.submit(self._evaluate_single, prompt, prompt_id, ex): i
                for i, ex in enumerate(examples)
            }
            for future in as_completed(futures):
                idx = futures[future]
                results[idx] = future.result()

        # All slots must be filled (futures raise on exception, not return None).
        return results  # type: ignore[return-value]
