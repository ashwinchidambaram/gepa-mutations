"""RDRPE optimization loop — the algorithmic heart of v0.

Per-generation:

1. Sample a stratified minibatch (D15: size 8).
2. Pick a parent via ``frontier.sample_parent`` (or seed at generation 0).
3. Per D13: 70% Bernoulli compress vs. 30% merge.
4. Synthesize RD-ASI from the parent's MOST RECENT traces (D11 — same
   prompt, different inputs).
5. Mutate -> child candidate.
6. Evaluate child on the same fresh minibatch -> fill accuracy / consistency.
7. Update frontier.
8. Append a :class:`GenerationRow` to ``trajectory.jsonl``.

Stops on whichever fires first:

- **Budget exhausted (D5):** total executor + reflector tokens >= ``token_budget``.
- **Pareto stagnation (D21):** frontier ID-set unchanged for
  ``early_stop_stagnant_generations`` consecutive generations.

Token accounting goes through :class:`TrackedLM` wrapping BOTH executor and
reflector so RD-ASI synthesis + reflector mutations both count against the
budget (D5).
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from gepa_mutations.metrics.collector import MetricsCollector
from gepa_mutations.metrics.tracked_lm import TrackedLM
from rdrpe.data.sampler import StratifiedMinibatchSampler
from rdrpe.evaluators.runner import EvaluatorRunner
from rdrpe.optimization.candidate import PromptCandidate, count_tokens
from rdrpe.optimization.jsonl_writer import JSONLWriter
from rdrpe.optimization.logging_schemas import (
    DegradedKindLog,
    FinalSummary,
    GenerationRow,
    StopReasonLog,
)
from rdrpe.optimization.metrics import task_subset_consistency
from rdrpe.optimization.pareto import MultiObjectiveParetoFrontier
from rdrpe.optimization.rd_asi import RDASISynthesizer
from rdrpe.optimization.reflector import Reflector
from rdrpe.optimization.trace import ExecutionTrace

logger = logging.getLogger(__name__)


@dataclass
class OptimizationResult:
    """Summary of a completed RDRPE optimization run."""

    final_pool: list[PromptCandidate]
    stop_reason: StopReasonLog
    total_generations: int
    total_tokens: int


def _degraded_kind(failed_first: bool, fell_back: bool) -> DegradedKindLog:
    """Map the Reflector's two-bit degraded signal onto a tri-state log enum."""
    if not failed_first:
        return "clean"
    return "fallback" if fell_back else "recovered"


class RDRPEOptimizer:
    """RDRPE evolutionary loop with token-budget + Pareto-stagnation stops."""

    def __init__(
        self,
        executor_lm: Any,
        reflector_lm: Any,
        benchmark: str,
        dataset: list,
        stratify_key: Callable,
        minibatch_size: int,
        pareto_pool_max_size: int,
        mutation_compression_prob: float,
        early_stop_stagnant_generations: int,
        seed_prompt: str,
        token_budget: int,
        seed: int,
        run_dir: Path | str,
        collector: MetricsCollector | None = None,
        parallel_workers: int = 1,
    ) -> None:
        # Phase 8: optional shared collector so the runner can charge
        # post-loop test-set evaluation tokens against the same counter
        # the optimizer used (D5 budget parity with the GEPA baseline).
        self._collector = collector if collector is not None else MetricsCollector()
        # Wrap both LMs so we can charge their tokens against the budget (D5).
        self._tracked_executor = TrackedLM(
            executor_lm, self._collector, role="task"
        )
        self._tracked_reflector = TrackedLM(
            reflector_lm, self._collector, role="reflection"
        )

        self._evaluator = EvaluatorRunner(
            benchmark, self._tracked_executor, parallel_workers=parallel_workers
        )
        self._sampler = StratifiedMinibatchSampler(
            dataset, stratify_key, minibatch_size, seed
        )
        self._frontier = MultiObjectiveParetoFrontier(
            max_size=pareto_pool_max_size
        )
        self._reflector = Reflector(self._tracked_reflector)
        self._rd_asi_synth = RDASISynthesizer(
            self._tracked_reflector, run_dir=Path(run_dir)
        )

        self.mutation_compression_prob = mutation_compression_prob
        self.early_stop_patience = early_stop_stagnant_generations
        self.seed_prompt = seed_prompt
        self.token_budget = token_budget
        self.run_dir = Path(run_dir)
        self._rng = random.Random(seed)

        self._traces_by_candidate: dict[str, list[ExecutionTrace]] = {}

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._traj_writer = JSONLWriter(self.run_dir / "trajectory.jsonl")

    # ------------------------------------------------------------------
    # Public entry point.
    # ------------------------------------------------------------------

    @property
    def collector(self) -> MetricsCollector:
        """Read-only access to the shared :class:`MetricsCollector`.

        Phase 8 uses this to charge post-loop test-set evaluation tokens
        against the same counter the optimization loop used, matching the
        GEPA baseline's D5 budget accounting.
        """
        return self._collector

    def optimize(self) -> OptimizationResult:
        """Run the loop until budget or stagnation fires."""
        # Generation 0: seed.
        seed_candidate = self._evaluate_and_insert_seed()
        cumulative_tokens = self._total_tokens()
        stagnant = 0
        last_frontier_ids = frozenset(c.id for c in self._frontier.members)
        gen = 0

        # Append the seed row.
        self._write_row(
            generation=0,
            parent_candidate=None,
            child=seed_candidate,
            mutation_kind="seed",
            rd_asi_degraded=False,
            mutation_degraded="clean",
            frontier_changed=True,
            cumulative_tokens=cumulative_tokens,
            minibatch_ids=list(seed_candidate.scores_per_example.keys()),
        )

        stop: StopReasonLog
        while True:
            cumulative_tokens = self._total_tokens()
            if cumulative_tokens >= self.token_budget:
                stop = "budget_exhausted"
                break
            if stagnant >= self.early_stop_patience:
                stop = "pareto_stagnation"
                break

            gen += 1
            mutation = (
                "compress"
                if self._rng.random() < self.mutation_compression_prob
                else "merge"
            )

            # Parent selection.
            if mutation == "compress":
                parent = self._frontier.sample_parent(self._rng)
                parent_for_rdasi = parent
                parent_acc = parent
                parent_rate = parent
            else:
                parent_acc, parent_rate = self._frontier.sample_two_for_merge(
                    self._rng
                )
                parent_for_rdasi = parent_acc

            # RD-ASI from the chosen parent's most recent traces (D11).
            parent_traces = self._traces_by_candidate.get(
                parent_for_rdasi.id, []
            )
            rd_asi = self._rd_asi_synth.synthesize(
                parent_for_rdasi, parent_traces, generation=gen
            )

            # Mutation.
            if mutation == "compress":
                child, mutation_failed_first = self._reflector.mutate_compress(
                    parent, rd_asi, generation=gen
                )
                fell_back = child.text == parent.text
            else:
                child, mutation_failed_first = self._reflector.mutate_merge(
                    parent_acc, parent_rate, rd_asi, generation=gen
                )
                fell_back = child.text == parent_acc.text

            # Evaluate child on a fresh minibatch.
            minibatch = self._sampler.sample()
            traces = self._evaluator.evaluate_candidate(child.text, minibatch)
            scored_child = self._fill_metrics(child, traces)
            self._traces_by_candidate[scored_child.id] = traces

            # Frontier update.
            self._frontier.update([scored_child])
            current_ids = frozenset(c.id for c in self._frontier.members)
            frontier_changed = current_ids != last_frontier_ids
            last_frontier_ids = current_ids
            stagnant = 0 if frontier_changed else stagnant + 1

            # Log.
            cumulative_tokens = self._total_tokens()
            self._write_row(
                generation=gen,
                parent_candidate=parent_for_rdasi,
                child=scored_child,
                mutation_kind=mutation,
                rd_asi_degraded=rd_asi.degraded,
                mutation_degraded=_degraded_kind(
                    mutation_failed_first, fell_back
                ),
                frontier_changed=frontier_changed,
                cumulative_tokens=cumulative_tokens,
                minibatch_ids=[t.example_id for t in traces],
            )

        self._write_summary(
            stop_reason=stop,
            total_generations=gen,
            total_tokens=cumulative_tokens,
        )
        return OptimizationResult(
            final_pool=self._frontier.members,
            stop_reason=stop,
            total_generations=gen,
            total_tokens=cumulative_tokens,
        )

    # ------------------------------------------------------------------
    # Helpers.
    # ------------------------------------------------------------------

    def _evaluate_and_insert_seed(self) -> PromptCandidate:
        """Evaluate the canonical seed prompt and insert it into the frontier."""
        seed_text = self.seed_prompt
        minibatch = self._sampler.sample()
        traces = self._evaluator.evaluate_candidate(seed_text, minibatch)
        bare = PromptCandidate.from_text(
            text=seed_text,
            parent_ids=(),
            mutation_kind="seed",
            accuracy=0.0,
            token_count=count_tokens(seed_text),
            consistency=0.0,
            generation=0,
            scores_per_example={},
            strata_per_example={},
        )
        scored = self._fill_metrics(bare, traces)
        self._traces_by_candidate[scored.id] = traces
        self._frontier.update([scored])
        return scored

    def _fill_metrics(
        self,
        candidate: PromptCandidate,
        traces: list[ExecutionTrace],
    ) -> PromptCandidate:
        """Fill accuracy / consistency / per-example dicts from traces."""
        if not traces:
            return candidate
        scores = {t.example_id: t.score for t in traces}
        strata = {t.example_id: t.stratum for t in traces}
        accuracy = sum(scores.values()) / len(scores)
        consistency = task_subset_consistency(scores, strata)
        return PromptCandidate.from_text(
            text=candidate.text,
            parent_ids=candidate.parent_ids,
            mutation_kind=candidate.mutation_kind,
            accuracy=accuracy,
            token_count=candidate.token_count,
            consistency=consistency,
            generation=candidate.generation,
            scores_per_example=scores,
            strata_per_example=strata,
        )

    def _total_tokens(self) -> int:
        """Cumulative executor + reflector tokens (D5 budget currency)."""
        c = self._collector
        return (
            c.task_input_tokens
            + c.task_output_tokens
            + c.reflection_input_tokens
            + c.reflection_output_tokens
        )

    def _write_row(
        self,
        generation: int,
        parent_candidate: PromptCandidate | None,
        child: PromptCandidate,
        mutation_kind: str,
        rd_asi_degraded: bool,
        mutation_degraded: DegradedKindLog,
        frontier_changed: bool,
        cumulative_tokens: int,
        minibatch_ids: list[str],
    ) -> None:
        row = GenerationRow(
            generation=generation,
            parent_id=parent_candidate.id if parent_candidate else "",
            parent_ids=list(child.parent_ids),
            child_id=child.id,
            mutation_kind=mutation_kind,  # type: ignore[arg-type]
            rd_asi_degraded=rd_asi_degraded,
            mutation_degraded=mutation_degraded,
            child_accuracy=child.accuracy,
            child_token_count=child.token_count,
            child_consistency=child.consistency,
            frontier_size_after=len(self._frontier.members),
            frontier_changed=frontier_changed,
            cumulative_tokens=cumulative_tokens,
            minibatch_example_ids=minibatch_ids,
        )
        self._traj_writer.append(row)

    def _write_summary(
        self,
        stop_reason: StopReasonLog,
        total_generations: int,
        total_tokens: int,
    ) -> None:
        members = self._frontier.members
        if not members:
            return
        summary = FinalSummary(
            stop_reason=stop_reason,
            total_generations=total_generations,
            total_tokens=total_tokens,
            final_pool_size=len(members),
            final_pool_ids=[c.id for c in members],
            best_by_accuracy_id=max(members, key=lambda c: c.accuracy).id,
            best_by_token_count_id=min(members, key=lambda c: c.token_count).id,
            best_by_consistency_id=max(members, key=lambda c: c.consistency).id,
        )
        self._traj_writer.append(summary)
