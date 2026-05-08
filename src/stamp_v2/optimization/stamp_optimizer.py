"""STAMP-V2 main optimization loop."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from iso_harness.experiment.jsonl_writer import JSONLWriter

from stamp_v2.config import StampConfig
from stamp_v2.data.schemas import BenchmarkSplit, TaskExample
from stamp_v2.evaluators.constraint_eval import ConstraintEvaluator
from stamp_v2.models.base import ModelClient
from stamp_v2.models.tokenizer import approximate_token_count
from stamp_v2.optimization.budget_selection import select_candidate
from stamp_v2.optimization.evaluator_runner import EvaluatorRunner
from stamp_v2.optimization.failure_clustering import cluster_failures
from stamp_v2.optimization.logging_schemas import (
    BundleRecord,
    CandidateRecord,
    RoundRecord,
)
from stamp_v2.optimization.pareto import (
    select_best_by_budget,
    select_shortest_near_best,
    update_pareto_frontier,
)
from stamp_v2.optimization.patch_bundle import PatchBundle
from stamp_v2.optimization.prompt_candidate import PromptCandidate
from stamp_v2.optimization.reflector import Reflector

logger = logging.getLogger(__name__)


@dataclass
class OptimizationResult:
    """Result of STAMP-V2 optimization."""

    best_per_budget: dict[int, PromptCandidate | None]
    shortest_near_best: PromptCandidate | None
    best_raw: PromptCandidate | None
    frontier: list[PromptCandidate]
    all_candidates: list[PromptCandidate]
    rounds_completed: int
    total_candidate_evals: int
    total_example_evals: int
    termination_reason: str = "budget_exhausted"


class STAMPV2Optimizer:
    """STAMP-V2 main optimization loop.

    Algorithm:
    1. Create seed candidate, evaluate on validation
    2. Loop while budget remains:
       a. Select base candidate from frontier (budget-aware UCB)
       b. Evaluate base on diagnostic → get failure clusters
       c. Reflect: propose 2-3 bundles
       d. Screen bundles on diagnostic (up to max_candidate_evals_per_round)
       e. Promote best bundle to validation (if passes screening gate)
       f. Update Pareto frontier
       g. Log round to JSONL
    3. Return OptimizationResult
    """

    def __init__(
        self,
        task_model: ModelClient,
        reflector_model: ModelClient,
        evaluator: ConstraintEvaluator,
        config: StampConfig,
        output_dir: Path | None = None,
    ):
        self._task_model = task_model
        self._reflector_model = reflector_model
        self._evaluator = evaluator
        self._config = config
        self._output_dir = output_dir

        self._reflector = Reflector(reflector_model)
        self._all_bundles: list[PatchBundle] = []
        self._all_candidates: list[PromptCandidate] = []
        self._frontier: list[PromptCandidate] = []
        self._step = 0

        # JSONL loggers
        self._round_log: JSONLWriter | None = None
        self._candidate_log: JSONLWriter | None = None
        self._bundle_log: JSONLWriter | None = None

        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            self._round_log = JSONLWriter(output_dir / "rounds.jsonl", schema=RoundRecord)
            self._candidate_log = JSONLWriter(
                output_dir / "candidates.jsonl", schema=CandidateRecord
            )
            self._bundle_log = JSONLWriter(
                output_dir / "bundles.jsonl", schema=BundleRecord
            )

    def optimize(self, split: BenchmarkSplit) -> OptimizationResult:
        """Run STAMP-V2 optimization.

        Args:
            split: Benchmark split with diagnostic/validation/holdout.

        Returns:
            OptimizationResult with frontier and best candidates.
        """
        # Initialize evaluator runner
        runner = EvaluatorRunner(
            task_model=self._task_model,
            evaluator=self._evaluator,
            diagnostic_examples=split.diagnostic,
            validation_examples=split.validation,
            config=self._config,
        )

        # Step 1: Create and evaluate seed candidate
        seed = PromptCandidate(
            id="seed",
            base_rules=list(self._config.seed_prompt),
        )
        seed.compute_token_count()

        logger.info(f"Evaluating seed prompt ({seed.token_count} tokens)...")
        seed_val = runner.evaluate_on_validation(seed)
        seed.score_mean = seed_val.score_mean
        seed.score_std = seed_val.score_std
        seed.eval_count = 1

        self._frontier = [seed]
        self._all_candidates.append(seed)
        self._log_candidate(seed, 0)

        logger.info(f"Seed score: {seed.score_mean:.4f} (±{seed.score_std:.4f})")

        # Step 2: Main optimization loop
        # Convergence detection: track frontier stagnation
        last_frontier_ids: frozenset[str] = frozenset(c.id for c in self._frontier)
        stagnant_rounds: int = 0
        termination_reason: str = "budget_exhausted"

        while runner.budget_remaining > 0:
            self._step += 1

            # Check if we have enough budget for at least a diagnostic eval
            if runner.budget_remaining < 2:
                break

            # a. Select base candidate from frontier
            base = select_candidate(
                self._frontier,
                self._config.token_budget_targets,
                self._step,
                runner.candidate_evals_used,
                self._config.ucb_alpha,
                self._config.budget_penalty,
            )

            # b. Evaluate base on diagnostic
            base_diag = runner.evaluate_on_diagnostic(base)
            failure_clusters = cluster_failures(base_diag.per_example)

            if not failure_clusters:
                logger.info(f"Round {self._step}: No failures to address. Skipping.")
                self._log_round(
                    base, 0, 0, None, False, None, runner
                )
                continue

            # c. Reflect: propose bundles
            bundles = self._reflector.propose_bundles(
                current_prompt=base.render(),
                failure_clusters=failure_clusters,
                examples=split.diagnostic,
                eval_results=base_diag.per_example,
                existing_bundles=self._all_bundles,
                max_bundles=self._config.num_bundles_per_reflection,
            )

            if not bundles:
                logger.info(f"Round {self._step}: Reflector produced no valid bundles.")
                self._log_round(base, 0, 0, None, False, None, runner)
                continue

            # d. Screen bundles on diagnostic
            best_bundle: PatchBundle | None = None
            best_candidate: PromptCandidate | None = None
            best_delta = -float("inf")
            screened_count = 0

            for bundle in bundles:
                if runner.budget_remaining <= 0:
                    break
                if screened_count >= self._config.max_candidate_evals_per_round - 1:
                    break  # -1 because we already used 1 for base diagnostic

                candidate = base.with_added_bundle(bundle)
                cand_diag = runner.evaluate_on_diagnostic(candidate)
                screened_count += 1

                # Compute screening metrics
                delta, improved, regressed = runner.compare_diagnostic(
                    base_diag, cand_diag
                )
                token_cost = bundle.observed_token_cost or approximate_token_count(
                    bundle.render()
                )
                utility = delta / max(token_cost, 1)

                bundle.observed_delta_score = delta
                bundle.bundle_utility = utility
                bundle.examples_improved = improved
                bundle.examples_regressed = regressed

                self._all_bundles.append(bundle)
                self._log_bundle(bundle, base_diag.score_mean, cand_diag.score_mean, runner)

                logger.info(
                    f"  Bundle '{bundle.name}': delta={delta:+.4f}, "
                    f"improved={improved}, regressed={regressed}, "
                    f"utility={utility:.5f}, tokens={token_cost}"
                )

                # Track best
                if delta > best_delta and runner.should_promote_bundle(
                    delta, utility, improved, regressed
                ):
                    best_delta = delta
                    best_bundle = bundle
                    best_candidate = candidate

            # e. Promote best to validation
            promoted = False
            validation_score = None

            if best_candidate and best_bundle and runner.budget_remaining > 0:
                val_result = runner.evaluate_on_validation(best_candidate)
                best_candidate.score_mean = val_result.score_mean
                best_candidate.score_std = val_result.score_std
                best_candidate.eval_count = 1
                best_bundle.accepted = True
                promoted = True
                validation_score = val_result.score_mean

                self._all_candidates.append(best_candidate)
                self._log_candidate(best_candidate, self._step)

                # f. Update Pareto frontier
                self._frontier = update_pareto_frontier(
                    self._frontier, [best_candidate]
                )

                logger.info(
                    f"Round {self._step}: Bundle '{best_bundle.name}' accepted. "
                    f"Validation score: {validation_score:.4f} "
                    f"(delta: {best_delta:+.4f}, tokens: {best_candidate.token_count})"
                )
            else:
                logger.info(
                    f"Round {self._step}: No bundle passed screening "
                    f"(best delta: {best_delta:.4f})"
                )

            # g. Log round
            self._log_round(
                base, len(bundles), screened_count,
                best_delta if best_delta > -float("inf") else None,
                promoted, validation_score, runner,
            )

            # h. Convergence detection: check if frontier changed
            current_frontier_ids = frozenset(c.id for c in self._frontier)
            if current_frontier_ids == last_frontier_ids:
                stagnant_rounds += 1
            else:
                stagnant_rounds = 0
                last_frontier_ids = current_frontier_ids

            if (
                self._config.stagnation_patience > 0
                and stagnant_rounds >= self._config.stagnation_patience
            ):
                termination_reason = "frontier_stagnation"
                logger.info(
                    f"Stopping: frontier unchanged for {stagnant_rounds} consecutive rounds "
                    f"(patience={self._config.stagnation_patience})"
                )
                break

        # Step 3: Build final result
        return OptimizationResult(
            best_per_budget=select_best_by_budget(
                self._frontier, self._config.token_budget_targets
            ),
            shortest_near_best=select_shortest_near_best(
                self._frontier, self._config.final_delta
            ),
            best_raw=(
                max(self._frontier, key=lambda c: c.score_mean or 0.0)
                if self._frontier
                else None
            ),
            frontier=self._frontier,
            all_candidates=self._all_candidates,
            rounds_completed=self._step,
            total_candidate_evals=runner.candidate_evals_used,
            total_example_evals=runner.example_evals_used,
            termination_reason=termination_reason,
        )

    def _log_round(
        self,
        base: PromptCandidate,
        bundles_proposed: int,
        bundles_screened: int,
        best_delta: float | None,
        promoted: bool,
        validation_score: float | None,
        runner: EvaluatorRunner,
    ) -> None:
        if self._round_log is None:
            return
        budget = self._config.token_budget_targets[
            self._step % len(self._config.token_budget_targets)
        ]
        self._round_log.append(RoundRecord(
            round_num=self._step,
            budget_targeted=budget,
            base_candidate_id=base.id,
            base_diagnostic_score=base.score_mean or 0.0,
            bundles_proposed=bundles_proposed,
            bundles_screened=bundles_screened,
            best_bundle_delta=best_delta,
            promoted_to_validation=promoted,
            validation_score=validation_score,
            frontier_size=len(self._frontier),
            candidate_evals_used_total=runner.candidate_evals_used,
            example_evals_used_total=runner.example_evals_used,
            timestamp=datetime.now(timezone.utc),
        ))

    def _log_candidate(self, candidate: PromptCandidate, round_num: int) -> None:
        if self._candidate_log is None:
            return
        on_frontier = any(c.id == candidate.id for c in self._frontier)
        self._candidate_log.append(CandidateRecord(
            candidate_id=candidate.id,
            round_num=round_num,
            prompt_text=candidate.render(),
            token_count=candidate.token_count or 0,
            parent_id=candidate.parent_id,
            added_bundle_id=candidate.added_bundle_id,
            validation_score=candidate.score_mean,
            on_pareto_frontier=on_frontier,
            timestamp=datetime.now(timezone.utc),
        ))

    def _log_bundle(
        self,
        bundle: PatchBundle,
        base_score: float,
        candidate_score: float,
        runner: EvaluatorRunner,
    ) -> None:
        if self._bundle_log is None:
            return
        promoted = runner.should_promote_bundle(
            bundle.observed_delta_score or 0.0,
            bundle.bundle_utility or 0.0,
            bundle.examples_improved,
            bundle.examples_regressed,
        )
        self._bundle_log.append(BundleRecord(
            bundle_id=bundle.id,
            round_num=self._step,
            bundle_name=bundle.name,
            failure_cluster=bundle.failure_cluster,
            style=bundle.style,
            text=bundle.render(),
            base_score=base_score,
            candidate_score=candidate_score,
            delta_score=bundle.observed_delta_score or 0.0,
            token_cost=bundle.observed_token_cost or 0,
            bundle_utility=bundle.bundle_utility or 0.0,
            examples_improved=bundle.examples_improved,
            examples_regressed=bundle.examples_regressed,
            promoted_to_validation=promoted,
            timestamp=datetime.now(timezone.utc),
        ))
