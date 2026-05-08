"""RDRPE v0 runner — Phase 8.

Wires Phases 1-6 together into a single CLI-invocable entry point that:

1. Builds the executor + reflector LMs via :mod:`rdrpe.models.factory`.
2. Loads the benchmark dataset (D7 parity with the GEPA baseline:
   ``seed=0`` for the data-loader, run ``seed`` only for sampling /
   reflector RNG).
3. Resolves the token budget either from an explicit integer (CLI's
   ``--token-budget``) or from a previously-emitted GEPA baseline
   ``result.json`` (CLI's ``--budget-from``). Mutually exclusive.
4. Runs :class:`rdrpe.optimization.loop.RDRPEOptimizer.optimize`.
5. Picks the BEST candidate from the final Pareto pool with the v0
   tiebreaker: highest accuracy, ties broken by lower ``token_count``,
   then by higher ``consistency``.
6. Evaluates that candidate on the **TEST SET** with a fresh
   :class:`TrackedLM` that SHARES the optimizer's
   :class:`MetricsCollector`. This means test-eval tokens are charged
   into ``total_tokens_used`` exactly as the GEPA baseline does
   (D5 parity — see Phase 7's note in
   ``run_gepa_baseline.run_gepa_baseline``).
7. Emits ``<run_dir>/result.json`` in the canonical schema, plus the
   three RDRPE-specific metadata keys (``token_budget``, ``stop_reason``,
   ``total_generations``).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from gepa_mutations.benchmarks.evaluators import get_adapter
from gepa_mutations.benchmarks.loader import load_benchmark
from gepa_mutations.config import Settings, api_base_kwargs, model_id, model_tag as get_model_tag
from gepa_mutations.metrics.collector import MetricsCollector
from gepa_mutations.metrics.tracked_lm import TrackedLM
from rdrpe.config import RDRPEConfig
from rdrpe.models.factory import make_executor, make_reflector
from rdrpe.optimization.candidate import PromptCandidate, count_tokens
from rdrpe.optimization.loop import RDRPEOptimizer

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
)


# ---------------------------------------------------------------------------
# Run-dir + budget helpers
# ---------------------------------------------------------------------------


def _make_run_dir(benchmark: str, seed: int) -> Path:
    """Default RDRPE run-dir layout (mirrors Phase 7's GEPA layout, D19)."""
    return Path(
        f"experiments/04-rdrpe-v0-2026-05/runs/rdrpe/{benchmark}/seed-{seed}"
    )


def _resolve_token_budget(
    token_budget: int | None,
    budget_from: Path | str | None,
) -> int:
    """Return the resolved token-budget cap.

    Exactly one of ``token_budget`` or ``budget_from`` must be provided —
    otherwise the function raises ``SystemExit`` (so argparse-driven calls
    fail loudly instead of silently picking a default).
    """
    has_int = token_budget is not None
    has_path = budget_from is not None
    if has_int == has_path:
        raise SystemExit(
            "Exactly one of --token-budget or --budget-from must be provided."
        )
    if has_int:
        if token_budget <= 0:  # type: ignore[operator]
            raise SystemExit(
                f"--token-budget must be a positive integer (got {token_budget})."
            )
        return int(token_budget)  # type: ignore[arg-type]
    # has_path: read GEPA baseline result.json -> total_tokens_used
    path = Path(budget_from)  # type: ignore[arg-type]
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if "total_tokens_used" not in data:
        raise SystemExit(
            f"--budget-from file {path} has no 'total_tokens_used' key."
        )
    return int(data["total_tokens_used"])


# ---------------------------------------------------------------------------
# Best-candidate selection
# ---------------------------------------------------------------------------


def _pick_best_candidate(pool: list[PromptCandidate]) -> PromptCandidate:
    """Pick the v0 "best" candidate from a non-empty Pareto pool.

    Ranking key: highest ``accuracy``; ties broken by lower
    ``token_count``; further ties broken by higher ``consistency``.
    """
    if not pool:
        raise ValueError("Cannot pick best from an empty candidate pool.")
    # Sort key: (-accuracy, +token_count, -consistency); min wins.
    return min(
        pool,
        key=lambda c: (-c.accuracy, c.token_count, -c.consistency),
    )


# ---------------------------------------------------------------------------
# Stratify-key dispatch
# ---------------------------------------------------------------------------


def _stratify_key_for(benchmark: str):
    """Return the per-benchmark stratify-key callable."""
    if benchmark == "hotpotqa":
        from rdrpe.data.hotpotqa import stratify_key
        return stratify_key
    if benchmark == "ifbench":
        from rdrpe.data.ifbench import stratify_key
        return stratify_key
    if benchmark == "hover":
        from rdrpe.data.hover import stratify_key
        return stratify_key
    if benchmark == "pupa":
        from rdrpe.data.pupa import stratify_key
        return stratify_key
    if benchmark == "livebench":
        from rdrpe.data.livebench import stratify_key
        return stratify_key
    raise ValueError(f"Unknown benchmark for stratify_key: {benchmark}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_rdrpe(
    benchmark: str,
    seed: int,
    token_budget: int | None = None,
    budget_from: Path | str | None = None,
    run_dir: Path | str | None = None,
    config_yaml: Path | str | None = None,
    parallel_workers: int = 1,
) -> dict[str, Any]:
    """Run RDRPE end-to-end and emit a canonical ``result.json``.

    Args:
        parallel_workers: Number of threads for per-example evaluation.
            Default 1 preserves sequential behavior. Values > 1 dispatch
            evaluation via ThreadPoolExecutor for wall-clock speedup.

    Returns the canonical result dict (also written to disk).
    """
    # Resolve budget first so we fail fast if neither/both source given.
    resolved_budget = _resolve_token_budget(token_budget, budget_from)

    # Resolve run dir.
    run_dir_path = (
        Path(run_dir) if run_dir is not None
        else _make_run_dir(benchmark, seed)
    )
    run_dir_path.mkdir(parents=True, exist_ok=True)

    # Load config (defaults to packaged YAML).
    cfg_path = (
        Path(config_yaml) if config_yaml is not None else _DEFAULT_CONFIG_PATH
    )
    config = RDRPEConfig.load_from_yaml(cfg_path)

    settings = Settings()
    logger.info(
        "Starting RDRPE: benchmark=%s seed=%d token_budget=%d run_dir=%s",
        benchmark, seed, resolved_budget, run_dir_path,
    )

    # Build LMs — factories return raw LM instances; the optimizer wraps
    # them in TrackedLM internally using the shared collector below.
    executor_lm = make_executor(settings)
    reflector_lm = make_reflector(
        settings, max_tokens=config.reflector_max_tokens
    )

    # Build dataset + stratify key + collector.
    data = load_benchmark(benchmark, seed=0)  # data-loading is seed-stable
    stratify_key = _stratify_key_for(benchmark)
    collector = MetricsCollector()  # shared between optimizer + test-eval

    # Construct optimizer with shared collector (Phase 8 loop.py change).
    optimizer = RDRPEOptimizer(
        executor_lm=executor_lm,
        reflector_lm=reflector_lm,
        benchmark=benchmark,
        dataset=data.train,
        stratify_key=stratify_key,
        minibatch_size=config.minibatch_size,
        pareto_pool_max_size=config.pareto_pool_max_size,
        mutation_compression_prob=config.mutation_compression_prob,
        early_stop_stagnant_generations=config.early_stop_stagnant_generations,
        seed_prompt=config.seed_prompt,
        token_budget=resolved_budget,
        seed=seed,
        run_dir=run_dir_path,
        collector=collector,
        parallel_workers=parallel_workers,
    )

    t0 = time.time()
    opt_result = optimizer.optimize()
    wall_clock_seconds = time.time() - t0

    # Pick the best candidate. The frontier should be non-empty (the seed
    # is always inserted at gen 0); but we guard defensively just in case.
    if not opt_result.final_pool:
        raise RuntimeError(
            "RDRPE finished with an empty Pareto pool — cannot pick best."
        )
    best = _pick_best_candidate(opt_result.final_pool)
    val_score = float(best.accuracy)
    final_prompt_text = best.text

    # Test-set evaluation. Fresh executor LM, but SAME collector so that
    # test-eval tokens accrue into total_tokens_used (D5 parity with the
    # GEPA baseline — Phase 7 reuses its single collector for test-eval).
    test_executor = make_executor(settings)
    test_lm = TrackedLM(test_executor, collector, role="task")
    test_adapter = get_adapter(benchmark, task_lm=test_lm)
    test_batch = test_adapter.evaluate(
        data.test,
        {"system_prompt": final_prompt_text},
        capture_traces=False,
    )
    final_test_accuracy = float(
        sum(test_batch.scores) / max(len(test_batch.scores), 1)
    )

    total_tokens = (
        collector.task_input_tokens
        + collector.task_output_tokens
        + collector.reflection_input_tokens
        + collector.reflection_output_tokens
    )

    canonical = {
        "metadata": {
            "method": "rdrpe",
            "benchmark": benchmark,
            "seed": seed,
            "infra": "raycluster",
            "inference_endpoint": api_base_kwargs(settings).get(
                "api_base", "unknown"
            ),
            "model": model_id(settings),
            "model_tag": get_model_tag(settings),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "seed_prompt": config.seed_prompt,
            "seed_prompt_token_count": count_tokens(config.seed_prompt),
            # RDRPE-specific metadata (Phase 9 reporter must tolerate
            # absence of these on the GEPA side):
            "token_budget": resolved_budget,
            "stop_reason": opt_result.stop_reason,
            "total_generations": opt_result.total_generations,
        },
        "test_score": final_test_accuracy,
        "final_test_accuracy": final_test_accuracy,
        "best_prompt": final_prompt_text,
        "final_prompt": final_prompt_text,
        "final_prompt_token_count": count_tokens(final_prompt_text),
        "total_tokens_used": total_tokens,
        "token_breakdown": {
            "task_input": collector.task_input_tokens,
            "task_output": collector.task_output_tokens,
            "reflection_input": collector.reflection_input_tokens,
            "reflection_output": collector.reflection_output_tokens,
        },
        "val_score": val_score,
        "test_example_scores": [float(s) for s in test_batch.scores],
        "wall_clock_seconds": wall_clock_seconds,
    }

    out_path = run_dir_path / "result.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(canonical, f, indent=2)
    logger.info(
        "RDRPE done: test_acc=%.4f total_tokens=%d stop=%s -> %s",
        final_test_accuracy,
        total_tokens,
        opt_result.stop_reason,
        out_path,
    )
    return canonical


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_rdrpe",
        description=(
            "RDRPE v0 runner. Token budget either explicit "
            "(--token-budget) or calibrated from a GEPA baseline result.json "
            "(--budget-from). Mutually exclusive."
        ),
    )
    parser.add_argument(
        "--benchmark",
        required=True,
        choices=["hotpotqa", "ifbench", "hover", "pupa", "livebench"],
        help="Benchmark to run RDRPE on.",
    )
    parser.add_argument(
        "--seed",
        required=True,
        type=int,
        help="Random seed for sampling and reflector RNG.",
    )
    budget_group = parser.add_mutually_exclusive_group(required=True)
    budget_group.add_argument(
        "--token-budget",
        type=int,
        default=None,
        help="Total LM-token budget cap for the optimization loop (D5).",
    )
    budget_group.add_argument(
        "--budget-from",
        default=None,
        help=(
            "Path to a GEPA baseline result.json — RDRPE will use its "
            "'total_tokens_used' value as the cap (D5 parity)."
        ),
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help=(
            "Override default run dir "
            "(experiments/04-rdrpe-v0-2026-05/runs/rdrpe/<benchmark>/seed-<n>)."
        ),
    )
    parser.add_argument(
        "--config-yaml",
        default=None,
        help=(
            "Override path to the RDRPE config YAML "
            "(default: src/rdrpe/configs/default.yaml)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    )
    run_rdrpe(
        benchmark=args.benchmark,
        seed=args.seed,
        token_budget=args.token_budget,
        budget_from=args.budget_from,
        run_dir=args.run_dir,
        config_yaml=args.config_yaml,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
