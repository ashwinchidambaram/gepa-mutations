"""CardStampOptimizer — main optimization loop."""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, TYPE_CHECKING

from card_stamp.config import CardStampConfig
from card_stamp.evaluation.executor import BatchExecutor
from card_stamp.evaluation.two_tier import TwoTierEvaluator
from card_stamp.mutations.compress import compress_mutation
from card_stamp.mutations.expand import expand_mutation
from card_stamp.mutations.merge import merge_mutation
from card_stamp.mutations.reallocate import reallocate_mutation
from card_stamp.optimization.beta import BetaState, update_beta_state
from card_stamp.optimization.candidate import PromptCandidate
from card_stamp.optimization.convergence import check_convergence
from card_stamp.optimization.pareto import ParetoFrontier
from card_stamp.optimization.selection import select_candidate_budget_aware_ucb
from card_stamp.reflection.reflector import Reflector
from card_stamp.routing.clusterer import FailureClusterer
from card_stamp.routing.router import MutationRouter
from card_stamp.routing.signal_estimator import ComplexitySignalEstimator

if TYPE_CHECKING:
    from card_stamp.models.base import BaseModelClient

logger = logging.getLogger(__name__)


@dataclass
class OptimizationResult:
    """Result of CARD-STAMP optimization."""

    best_prompt: str
    best_score: float
    best_tokens: int
    frontier: list[PromptCandidate]
    rounds_completed: int
    termination_reason: str
    wall_clock_seconds: float
    beta_state: BetaState
    round_logs: list[dict] = field(default_factory=list)


class CardStampOptimizer:
    """CARD-STAMP optimizer: main loop from spec section 8.

    Loop: select base -> diagnostic eval -> cluster failures -> compute signals
    -> route mutations -> reflect -> screen -> validate -> update frontier
    -> update beta -> check convergence
    """

    def __init__(
        self,
        task_model: "BaseModelClient",
        reflector_model: "BaseModelClient",
        scorer: Callable[[str, str, str], tuple[float, str]],
        config: CardStampConfig | None = None,
    ):
        self.config = config or CardStampConfig()
        self.task_model = task_model
        self.reflector_model = reflector_model
        self.scorer = scorer

        # Build components
        self.executor = BatchExecutor(task_model, scorer, self.config)
        self.two_tier = TwoTierEvaluator(self.executor, self.config)
        self.reflector = Reflector(reflector_model)
        self.clusterer = FailureClusterer()
        self.signal_estimator = ComplexitySignalEstimator()
        self.router = MutationRouter(self.config)
        self.frontier = ParetoFrontier(self.config)
        self.beta_state = BetaState(global_beta=self.config.initial_beta)

    def optimize(
        self,
        train_examples: list[dict[str, Any]],
        validation_examples: list[dict[str, Any]],
        seed_prompts: list[str] | None = None,
    ) -> OptimizationResult:
        """Run the CARD-STAMP optimization loop.

        Args:
            train_examples: Pool of examples for diagnostic batches
            validation_examples: Pool for validation promotion
            seed_prompts: Initial prompts (defaults to config.seed_prompt)
        """
        t0 = time.time()

        if seed_prompts is None:
            seed_prompts = [self.config.seed_prompt]

        # Initialize frontier with seed candidates
        for seed in seed_prompts:
            candidate = PromptCandidate.from_seed(seed, round_idx=0)
            # Validate seed on validation set
            validated = self.two_tier.validate([candidate], validation_examples)
            if validated:
                self.frontier.add(validated[0])
            else:
                self.frontier.add(candidate)

        stagnation_count = 0
        total_evals = len(seed_prompts)
        round_logs: list[dict] = []
        termination_reason = "max_rounds"

        for round_idx in range(self.config.max_rounds):
            logger.info("Round %d/%d (frontier=%d, stagnation=%d)",
                       round_idx + 1, self.config.max_rounds,
                       len(self.frontier), stagnation_count)

            # 1. Select base candidate (budget-aware UCB)
            base = select_candidate_budget_aware_ucb(
                self.frontier, self.config, round_idx, total_evals
            )

            # 2. Diagnostic evaluation
            diag_batch = self._sample_diagnostic(train_examples)
            diag_results = self.executor.evaluate(base, diag_batch)
            total_evals += 1

            # 3. Cluster failures
            clusters = self.clusterer.cluster(diag_results)

            # 4. Compute complexity signals
            signals = self.signal_estimator.estimate(
                base_candidate=base,
                diagnostic_results=diag_results,
                clusters=clusters,
                frontier=self.frontier,
                beta_state=self.beta_state,
            )

            # 5. Route mutations per cluster
            child_candidates: list[PromptCandidate] = []
            decisions = []

            for cluster in clusters:
                decision = self.router.decide(
                    base_candidate=base,
                    cluster=cluster,
                    signals=signals,
                    beta_state=self.beta_state,
                    frontier=self.frontier,
                )
                decisions.append(decision)

                if decision.mode == "preserve":
                    continue

                # 6. Generate mutations via reflector
                children = self._generate_mutations(
                    decision.mode, base, cluster, round_idx
                )
                child_candidates.extend(children)

            # 7. Screen candidates (diagnostic)
            screened = self.two_tier.screen(
                candidates=child_candidates,
                diagnostic_examples=diag_batch,
                base_candidate=base,
                base_results=diag_results,
            )
            total_evals += len(child_candidates)

            # 8. Validate promoted candidates
            validated = self.two_tier.validate(screened, validation_examples)
            total_evals += len(screened)

            # 9. Update frontier
            frontier_changed = self.frontier.update(validated)

            # 10. Update beta state
            self.beta_state = update_beta_state(
                self.beta_state, validated, clusters, self.config
            )

            # 11. Stagnation tracking
            if frontier_changed:
                stagnation_count = 0
            else:
                stagnation_count += 1

            # Log round
            best = self.frontier.get_best()
            round_log = {
                "round": round_idx,
                "base_candidate_id": base.candidate_id,
                "base_score": base.score_mean,
                "base_tokens": base.token_count,
                "clusters_found": len(clusters),
                "mutations_generated": len(child_candidates),
                "screened_count": len(screened),
                "validated_count": len(validated),
                "frontier_size": len(self.frontier),
                "frontier_changed": frontier_changed,
                "best_score": best.score_mean if best else 0.0,
                "best_tokens": best.token_count if best else 0,
                "stagnation_count": stagnation_count,
                "global_beta": self.beta_state.global_beta,
            }
            round_logs.append(round_log)

            # 12. Check convergence
            if check_convergence(stagnation_count, self.config, round_idx):
                if stagnation_count >= self.config.stagnation_patience:
                    termination_reason = "stagnation"
                else:
                    termination_reason = "max_rounds"
                break

        # Final selection
        final = self._select_final()
        wall_clock = time.time() - t0

        return OptimizationResult(
            best_prompt=final.prompt if final else self.config.seed_prompt,
            best_score=final.score_mean if final else 0.0,
            best_tokens=final.token_count if final else 0,
            frontier=list(self.frontier.candidates),
            rounds_completed=round_idx + 1 if 'round_idx' in dir() else 0,
            termination_reason=termination_reason,
            wall_clock_seconds=wall_clock,
            beta_state=self.beta_state,
            round_logs=round_logs,
        )

    def _sample_diagnostic(self, train_examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Sample a diagnostic batch from training pool."""
        size = min(self.config.diagnostic_batch_size, len(train_examples))
        return random.sample(train_examples, size)

    def _generate_mutations(
        self,
        mode: str,
        base: PromptCandidate,
        cluster: Any,
        round_idx: int,
    ) -> list[PromptCandidate]:
        """Generate mutations based on the routed mode."""
        try:
            if mode == "compress":
                return compress_mutation(
                    self.reflector, base, cluster, round_idx=round_idx
                )
            elif mode == "expand":
                return expand_mutation(
                    self.reflector, base, cluster, round_idx=round_idx
                )
            elif mode == "merge":
                return merge_mutation(
                    self.reflector, base, self.frontier, cluster, round_idx=round_idx
                )
            elif mode == "reallocate":
                return reallocate_mutation(
                    self.reflector, base, cluster, round_idx=round_idx
                )
        except Exception as e:
            logger.warning("Mutation generation failed (mode=%s): %s", mode, e)

        return []

    def _select_final(self) -> PromptCandidate | None:
        """Select final candidate based on config.final_selection."""
        if not self.frontier.candidates:
            return None

        if self.config.final_selection == "best_raw":
            return self.frontier.get_best()
        elif self.config.final_selection == "shortest_near_best":
            return self.frontier.get_shortest_near_best() or self.frontier.get_best()
        elif self.config.final_selection == "best_under_budget":
            # Best score under max budget tier
            max_budget = self.config.budget_targets[-1]
            under_budget = [
                c for c in self.frontier.candidates if c.token_count <= max_budget
            ]
            if under_budget:
                return max(under_budget, key=lambda c: c.score_mean)
            return self.frontier.get_best()
        else:  # pareto_all
            return self.frontier.get_best()
