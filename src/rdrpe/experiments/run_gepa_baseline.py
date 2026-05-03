"""RDRPE v0 — GEPA baseline runner.

Per D7: runs ``gepa.api.optimize`` with the SAME ``LM`` class RDRPE uses,
wrapped in :class:`TrackedLM` so we can measure total LM token spend (D5).
Emits a canonical ``result.json`` that Phase 8's RDRPE runner will consume
to derive its token-budget cap.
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

# Ensure dspy is importable (required by gepa.api adapter machinery).
import dspy  # noqa: F401  -- side-effect import
from gepa.api import optimize as gepa_optimize

from gepa_mutations.benchmarks.evaluators import get_adapter
from gepa_mutations.benchmarks.loader import load_benchmark
from gepa_mutations.config import Settings, api_base_kwargs, model_id
from gepa_mutations.metrics.collector import MetricsCollector
from gepa_mutations.metrics.tracked_lm import TrackedLM
from gepa_mutations.runner.experiment import BENCHMARK_SEED_PROMPTS, LM, SEED_PROMPT

logger = logging.getLogger(__name__)


def _make_run_dir(benchmark: str, seed: int) -> Path:
    """Default run-dir layout for the GEPA baseline (mirrors RDRPE D19)."""
    return Path(
        f"experiments/04-rdrpe-v0-2026-05/runs/gepa/{benchmark}/seed-{seed}"
    )


def _make_task_lm(settings: Settings, max_tokens: int) -> LM:
    """Build the task-execution LM. Greedy-ish (temp=0.0) for stable evaluation."""
    return LM(
        model=model_id(settings),
        temperature=0.0,
        max_tokens=max_tokens,
        **api_base_kwargs(settings),
    )


def _make_reflection_lm(settings: Settings, max_tokens: int) -> LM:
    """Build the reflection LM. Matches RDRPE's :func:`make_reflector` defaults
    (temperature=0.6, top_p=0.95) so GEPA's reflection stage explores at the
    same rate as RDRPE's — required for fair head-to-head comparison.
    """
    return LM(
        model=model_id(settings),
        temperature=0.6,
        max_tokens=max_tokens,
        top_p=0.95,
        **api_base_kwargs(settings),
    )


def _seed_prompt_for(benchmark: str) -> str:
    """Resolve the seed prompt for a benchmark, falling back to SEED_PROMPT."""
    return BENCHMARK_SEED_PROMPTS.get(benchmark, SEED_PROMPT)


def _count_tokens(text: str) -> int:
    """Whitespace-based token count.

    Mirrors :func:`rdrpe.optimization.candidate.count_tokens` so the
    ``final_prompt_token_count`` field matches what RDRPE uses internally
    when accounting against the same budget cap (D5).
    """
    return len(text.split())


def run_gepa_baseline(
    benchmark: str,
    seed: int,
    max_metric_calls: int,
    run_dir: Path,
    task_max_tokens: int = 512,
    reflection_max_tokens: int = 1024,
) -> dict[str, Any]:
    """Run GEPA on ``benchmark`` and emit the canonical baseline ``result.json``.

    Token usage is measured via :class:`TrackedLM` — both the task LM and the
    reflection LM accrue against the same :class:`MetricsCollector`, so
    ``total_tokens_used`` reflects the FULL LM spend (D5).
    """
    run_dir = Path(run_dir)
    # Defensive mkdir (the gepa state.py upstream-makedirs patch is not
    # applied to Path objects we hand in; cf. CLAUDE.md submodule notes).
    run_dir.mkdir(parents=True, exist_ok=True)
    gepa_state_dir = run_dir / "gepa_state"
    gepa_state_dir.mkdir(parents=True, exist_ok=True)

    settings = Settings()  # picks up env vars / .env defaults

    # Build LMs and wrap in TrackedLM for token accounting (D5).
    # Task LM: greedy. Reflection LM: paper-canonical sampling (matches
    # rdrpe.models.factory.make_reflector for fair head-to-head).
    collector = MetricsCollector()
    raw_task_lm = _make_task_lm(settings, task_max_tokens)
    raw_reflection_lm = _make_reflection_lm(settings, reflection_max_tokens)
    task_lm = TrackedLM(raw_task_lm, collector, role="task")
    reflection_lm = TrackedLM(raw_reflection_lm, collector, role="reflection")

    # Load benchmark + adapter.
    data = load_benchmark(benchmark, seed=0)  # data loading is seed-stable at 0
    adapter = get_adapter(benchmark, task_lm=task_lm)
    seed_candidate = {"system_prompt": _seed_prompt_for(benchmark)}

    t0 = time.time()
    logger.info(
        "Starting GEPA: benchmark=%s seed=%d max_metric_calls=%d",
        benchmark, seed, max_metric_calls,
    )
    result = gepa_optimize(
        seed_candidate=seed_candidate,
        trainset=data.train,
        valset=data.val,
        adapter=adapter,
        reflection_lm=reflection_lm,
        candidate_selection_strategy="pareto",
        frontier_type="instance",
        skip_perfect_score=True,
        perfect_score=1.0,
        module_selector="round_robin",
        use_merge=True,
        max_merge_invocations=5,
        merge_val_overlap_floor=5,
        reflection_minibatch_size=3,
        max_metric_calls=max_metric_calls,
        cache_evaluation=True,
        seed=seed,
        run_dir=str(gepa_state_dir),
        display_progress_bar=False,
        raise_on_exception=False,
    )
    wall_clock_seconds = time.time() - t0

    # Extract best candidate text.
    best_candidate = result.best_candidate
    if isinstance(best_candidate, str):
        final_prompt_text = best_candidate
    elif isinstance(best_candidate, dict):
        final_prompt_text = (
            best_candidate.get("system_prompt", "")
            or next(iter(best_candidate.values()), "")
        )
    else:
        final_prompt_text = ""

    # Extract val score (best candidate's aggregate score).
    try:
        val_score = float(result.val_aggregate_scores[result.best_idx])
    except Exception:  # noqa: BLE001 -- defensive: any indexing issue → 0
        val_score = 0.0

    # Evaluate best candidate on the test set for the canonical
    # ``final_test_accuracy`` field. We reuse the SAME collector so test-set
    # tokens count against ``total_tokens_used`` too — this matches D5's
    # "all LM tokens spent during the run" definition.
    test_lm = TrackedLM(_make_task_lm(settings, task_max_tokens), collector, role="task")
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
            "method": "gepa",
            "benchmark": benchmark,
            "seed": seed,
            "infra": "raycluster",
            "inference_endpoint": api_base_kwargs(settings).get("api_base", "unknown"),
            "model": model_id(settings),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "wall_clock_seconds": wall_clock_seconds,
            "max_metric_calls": max_metric_calls,
            "seed_prompt_token_count": _count_tokens(seed_candidate["system_prompt"]),
        },
        "final_test_accuracy": final_test_accuracy,
        "final_prompt": final_prompt_text,
        "final_prompt_token_count": _count_tokens(final_prompt_text),
        "total_tokens_used": total_tokens,
        "token_breakdown": {
            "task_input": collector.task_input_tokens,
            "task_output": collector.task_output_tokens,
            "reflection_input": collector.reflection_input_tokens,
            "reflection_output": collector.reflection_output_tokens,
        },
        "val_score": val_score,
    }

    out_path = run_dir / "result.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(canonical, f, indent=2)
    logger.info(
        "GEPA done: test_acc=%.4f total_tokens=%d -> %s",
        final_test_accuracy, total_tokens, out_path,
    )
    return canonical


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_gepa_baseline",
        description="RDRPE v0 — GEPA baseline runner with token-currency accounting (D5/D7).",
    )
    parser.add_argument(
        "--benchmark",
        required=True,
        choices=["hotpotqa", "ifbench"],
        help="Benchmark to run GEPA on.",
    )
    parser.add_argument(
        "--seed",
        required=True,
        type=int,
        help="Random seed for GEPA candidate selection / reflection.",
    )
    parser.add_argument(
        "--max-metric-calls",
        type=int,
        default=150,
        help="GEPA rollout budget (default: 150).",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help=(
            "Override default run dir "
            "(experiments/04-rdrpe-v0-2026-05/runs/gepa/<benchmark>/seed-<n>)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    )
    run_dir = (
        Path(args.run_dir) if args.run_dir
        else _make_run_dir(args.benchmark, args.seed)
    )
    run_gepa_baseline(
        benchmark=args.benchmark,
        seed=args.seed,
        max_metric_calls=args.max_metric_calls,
        run_dir=run_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
