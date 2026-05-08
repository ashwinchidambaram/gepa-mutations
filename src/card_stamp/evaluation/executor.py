"""Batch evaluation with ThreadPoolExecutor."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, TYPE_CHECKING

from card_stamp.routing.clusterer import ExecutionResult

if TYPE_CHECKING:
    from card_stamp.config import CardStampConfig
    from card_stamp.models.base import BaseModelClient
    from card_stamp.optimization.candidate import PromptCandidate

logger = logging.getLogger(__name__)


class BatchExecutor:
    """Evaluates a prompt candidate against a batch of examples using ThreadPoolExecutor.

    Parallelism at the evaluator level (not per-call).
    """

    def __init__(
        self,
        task_model: BaseModelClient,
        scorer: Callable[[str, str, str], tuple[float, str]],
        config: CardStampConfig,
    ):
        """
        Args:
            task_model: Model client for generating responses
            scorer: Function(input_text, prediction, gold) -> (score, feedback)
            config: CardStampConfig for parallelism settings
        """
        self.task_model = task_model
        self.scorer = scorer
        self.config = config
        self._pool = ThreadPoolExecutor(max_workers=config.parallel_workers)

    def evaluate(
        self,
        candidate: PromptCandidate,
        examples: list[dict[str, Any]],
    ) -> list[ExecutionResult]:
        """Evaluate candidate on a batch of examples in parallel.

        Each example should have: id, input_text, expected_output (gold).
        """
        futures = []
        for ex in examples:
            future = self._pool.submit(
                self._evaluate_single, candidate, ex
            )
            futures.append((ex, future))

        results = []
        for ex, future in futures:
            try:
                result = future.result(timeout=120.0)
                results.append(result)
            except Exception as e:
                logger.warning("Evaluation error for %s: %s", ex.get("id", "?"), e)
                results.append(
                    ExecutionResult(
                        candidate_id=candidate.candidate_id,
                        example_id=ex.get("id", "unknown"),
                        prediction="",
                        gold=ex.get("expected_output"),
                        score=0.0,
                        loss=1.0,
                        valid_format=False,
                        error_type="timeout_or_error",
                        feedback=str(e),
                    )
                )

        return results

    def _evaluate_single(
        self, candidate: PromptCandidate, example: dict[str, Any]
    ) -> ExecutionResult:
        """Evaluate one example."""
        input_text = example.get("input_text", "")
        gold = example.get("expected_output", "")
        example_id = example.get("id", "unknown")

        t0 = time.time()

        messages = [
            {"role": "system", "content": candidate.prompt},
            {"role": "user", "content": input_text},
        ]

        response = self.task_model.complete(messages)
        prediction = response.text
        latency_ms = (time.time() - t0) * 1000

        # Score the prediction
        try:
            score, feedback = self.scorer(input_text, prediction, gold)
        except Exception as e:
            score = 0.0
            feedback = f"Scorer error: {e}"

        return ExecutionResult(
            candidate_id=candidate.candidate_id,
            example_id=example_id,
            prediction=prediction,
            gold=gold,
            score=score,
            loss=1.0 - score,
            valid_format=True,
            prompt_tokens=response.prompt_tokens,
            output_tokens=response.completion_tokens,
            latency_ms=latency_ms,
            feedback=feedback,
        )

    def shutdown(self) -> None:
        """Shutdown the thread pool."""
        self._pool.shutdown(wait=False)
