"""Two-tier evaluation: diagnostic screening + validation promotion."""

from __future__ import annotations

import logging
import random
from typing import Any, TYPE_CHECKING

from card_stamp.optimization.candidate import PromptCandidate
from card_stamp.routing.clusterer import ExecutionResult

if TYPE_CHECKING:
    from card_stamp.config import CardStampConfig
    from card_stamp.evaluation.executor import BatchExecutor

logger = logging.getLogger(__name__)


class TwoTierEvaluator:
    """Implements diagnostic screening (cheap rejection) + validation promotion.

    Diagnostic screening (32 examples): cheap rejection of bad candidates.
    Validation (64 examples): reliable frontier update for promoted candidates.
    """

    def __init__(self, executor: BatchExecutor, config: CardStampConfig):
        self.executor = executor
        self.config = config

    def screen(
        self,
        candidates: list[PromptCandidate],
        diagnostic_examples: list[dict[str, Any]],
        base_candidate: PromptCandidate,
        base_results: list[ExecutionResult] | None = None,
    ) -> list[PromptCandidate]:
        """Diagnostic screening: evaluate on small batch, reject clearly bad candidates.

        Acceptance criteria:
        - score >= base_score - min_delta_score  (not much worse)
        - examples_improved >= min_examples_improved
        - examples_regressed <= max_examples_regressed
        """
        if not candidates:
            return []

        # Get base score from results or evaluate
        if base_results:
            base_score = sum(r.score for r in base_results) / max(len(base_results), 1)
            base_scores_map = {r.example_id: r.score for r in base_results}
        else:
            base_eval = self.executor.evaluate(base_candidate, diagnostic_examples)
            base_score = sum(r.score for r in base_eval) / max(len(base_eval), 1)
            base_scores_map = {r.example_id: r.score for r in base_eval}

        promoted = []
        for candidate in candidates:
            results = self.executor.evaluate(candidate, diagnostic_examples)
            child_score = sum(r.score for r in results) / max(len(results), 1)

            # Check acceptance criteria
            delta_score = child_score - base_score

            # Count improved/regressed examples
            improved = 0
            regressed = 0
            for r in results:
                base_ex_score = base_scores_map.get(r.example_id, 0.0)
                if r.score > base_ex_score:
                    improved += 1
                elif r.score < base_ex_score:
                    regressed += 1

            passes = (
                delta_score >= -self.config.min_delta_score
                and improved >= self.config.min_examples_improved
                and regressed <= self.config.max_examples_regressed
            )

            if passes:
                # Store screening results on candidate
                candidate.score_mean = child_score
                candidate.metadata["screening_delta"] = delta_score
                candidate.metadata["screening_improved"] = improved
                candidate.metadata["screening_regressed"] = regressed
                promoted.append(candidate)
                logger.debug(
                    "Promoted %s: delta=%.4f, improved=%d, regressed=%d",
                    candidate.candidate_id, delta_score, improved, regressed,
                )
            else:
                logger.debug(
                    "Rejected %s: delta=%.4f, improved=%d, regressed=%d",
                    candidate.candidate_id, delta_score, improved, regressed,
                )

        return promoted

    def validate(
        self,
        candidates: list[PromptCandidate],
        validation_examples: list[dict[str, Any]],
    ) -> list[PromptCandidate]:
        """Validation: evaluate promoted candidates on larger set for reliable frontier update."""
        if not candidates:
            return []

        validated = []
        for candidate in candidates:
            results = self.executor.evaluate(candidate, validation_examples)
            scores = [r.score for r in results]

            if not scores:
                continue

            candidate.score_mean = sum(scores) / len(scores)
            if len(scores) > 1:
                mean = candidate.score_mean
                candidate.score_variance = sum(
                    (s - mean) ** 2 for s in scores
                ) / (len(scores) - 1)
                candidate.score_std = candidate.score_variance ** 0.5

            # Compute cluster coverage (fraction of examples scored > 0)
            candidate.cluster_coverage = sum(1 for s in scores if s > 0) / len(scores)

            validated.append(candidate)

        return validated
