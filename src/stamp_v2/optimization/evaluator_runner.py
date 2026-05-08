"""Evaluator runner with budget tracking for STAMP-V2."""

from __future__ import annotations

import logging
import random
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed

from stamp_v2.config import StampConfig
from stamp_v2.data.schemas import BatchEvalResult, EvalResult, TaskExample
from stamp_v2.evaluators.constraint_eval import ConstraintEvaluator
from stamp_v2.models.base import ModelClient
from stamp_v2.optimization.prompt_candidate import PromptCandidate

logger = logging.getLogger(__name__)


class EvaluatorRunner:
    """Manages budget-aware evaluation of prompt candidates.

    Tracks both candidate-level evaluations (one prompt over one batch)
    and example-level evaluations (individual LLM calls).
    """

    def __init__(
        self,
        task_model: ModelClient,
        evaluator: ConstraintEvaluator,
        diagnostic_examples: list[TaskExample],
        validation_examples: list[TaskExample],
        config: StampConfig,
    ):
        self._task_model = task_model
        self._evaluator = evaluator
        self._diagnostic_examples = diagnostic_examples
        self._validation_examples = validation_examples
        self._config = config

        self.candidate_evals_used = 0
        self.example_evals_used = 0

    @property
    def budget_remaining(self) -> int:
        """Remaining candidate-level evaluation budget."""
        return self._config.rollout_budget_candidate_evals - self.candidate_evals_used

    def evaluate_on_diagnostic(
        self, candidate: PromptCandidate
    ) -> BatchEvalResult:
        """Evaluate candidate on diagnostic batch.

        Costs 1 candidate-eval. Uses diagnostic_batch_size examples.
        """
        return self._evaluate_batch(candidate, self._diagnostic_examples)

    def evaluate_on_validation(
        self, candidate: PromptCandidate
    ) -> BatchEvalResult:
        """Evaluate candidate on validation batch.

        Costs 1 candidate-eval. Uses validation_batch_size examples.
        """
        return self._evaluate_batch(candidate, self._validation_examples)

    def _evaluate_batch(
        self,
        candidate: PromptCandidate,
        examples: list[TaskExample],
    ) -> BatchEvalResult:
        """Run task model on examples and evaluate outputs.

        Uses parallel workers if config.parallel_workers > 1.
        """
        prompt_text = candidate.render()
        workers = self._config.parallel_workers

        if workers > 1:
            results = self._evaluate_batch_parallel(prompt_text, examples, workers)
        else:
            results = self._evaluate_batch_sequential(prompt_text, examples)

        # Aggregate
        scores = [r.score for r in results]
        score_mean = statistics.mean(scores) if scores else 0.0
        score_std = statistics.stdev(scores) if len(scores) > 1 else 0.0

        self.candidate_evals_used += 1
        self.example_evals_used += len(results)

        return BatchEvalResult(
            score_mean=score_mean,
            score_std=score_std,
            per_example=results,
            num_examples=len(results),
        )

    def _evaluate_batch_sequential(
        self, prompt_text: str, examples: list[TaskExample]
    ) -> list[EvalResult]:
        """Evaluate examples one at a time."""
        results: list[EvalResult] = []
        for example in examples:
            messages = [
                {"role": "system", "content": prompt_text},
                {"role": "user", "content": example.input_text},
            ]
            try:
                output = self._task_model.generate_chat(messages)
            except Exception as e:
                logger.warning(f"Task model error on {example.id}: {e}")
                output = ""
            results.append(self._evaluator.evaluate(example, output))
        return results

    def _evaluate_batch_parallel(
        self, prompt_text: str, examples: list[TaskExample], workers: int
    ) -> list[EvalResult]:
        """Evaluate examples in parallel using thread pool."""
        results: list[EvalResult | None] = [None] * len(examples)

        def _eval_one(idx: int, example: TaskExample) -> tuple[int, EvalResult]:
            messages = [
                {"role": "system", "content": prompt_text},
                {"role": "user", "content": example.input_text},
            ]
            try:
                output = self._task_model.generate_chat(messages)
            except Exception as e:
                logger.warning(f"Task model error on {example.id}: {e}")
                output = ""
            return idx, self._evaluator.evaluate(example, output)

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(_eval_one, i, ex)
                for i, ex in enumerate(examples)
            ]
            for future in as_completed(futures):
                idx, result = future.result()
                results[idx] = result

        return [r for r in results if r is not None]

    def compare_diagnostic(
        self,
        base_result: BatchEvalResult,
        candidate_result: BatchEvalResult,
    ) -> tuple[float, int, int]:
        """Compare two diagnostic results to get delta, improved, regressed counts.

        Returns:
            (delta_score, examples_improved, examples_regressed)
        """
        delta = candidate_result.score_mean - base_result.score_mean
        improved = 0
        regressed = 0

        for base_r, cand_r in zip(base_result.per_example, candidate_result.per_example):
            if cand_r.score > base_r.score:
                improved += 1
            elif cand_r.score < base_r.score:
                regressed += 1

        return delta, improved, regressed

    def should_promote_bundle(
        self,
        delta_score: float,
        bundle_utility: float,
        examples_improved: int,
        examples_regressed: int,
    ) -> bool:
        """Determine if a bundle should be promoted to validation.

        Uses point-estimate screening with configurable thresholds.
        """
        if delta_score < self._config.min_delta_score:
            return False
        if bundle_utility < self._config.bundle_utility_threshold:
            return False
        if examples_improved < self._config.diagnostic_min_examples_improved:
            return False
        if examples_regressed > self._config.diagnostic_max_examples_regressed:
            return False
        return True

    @staticmethod
    def bootstrap_ci(
        scores: list[float],
        n_samples: int = 500,
        alpha: float = 0.10,
        seed: int = 42,
    ) -> tuple[float, float]:
        """Compute bootstrap confidence interval for mean score.

        Args:
            scores: Per-example scores.
            n_samples: Number of bootstrap samples.
            alpha: Significance level (0.10 = 90% CI).
            seed: Random seed for reproducibility.

        Returns:
            (lower_bound, upper_bound) of the confidence interval.
        """
        if not scores:
            return 0.0, 0.0

        rng = random.Random(seed)
        n = len(scores)
        means = []

        for _ in range(n_samples):
            sample = [scores[rng.randrange(n)] for _ in range(n)]
            means.append(statistics.mean(sample))

        means.sort()
        lower_idx = int((alpha / 2) * n_samples)
        upper_idx = int((1 - alpha / 2) * n_samples) - 1

        return means[lower_idx], means[upper_idx]
