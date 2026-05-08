"""Run RDRPE optimization on the raycluster.

Uses Qwen3.5-27B (alias openai/gpt-oss-120b) via direct HTTP (ClusterLM).
Token budget matched to GEPA's per-benchmark spend.

Usage (on gho-vm-2):
    python scripts/raycluster/run_rdrpe_benchmark.py --benchmark hover --seeds 42
    python scripts/raycluster/run_rdrpe_benchmark.py --benchmark hover --seeds 42 123 456 789 1024 --parallel 16
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

# Setup paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from config import (  # noqa: E402
    BENCHMARKS,
    INFERENCE_BASE_URL,
    INFRA_TAG,
    MODEL_NAME,
    MODEL_TAG,
    SEEDS,
    TEMPERATURE,
    TOP_P,
    MAX_TOKENS_QA,
    MAX_TOKENS_REFLECT,
    BENCHMARK_MAX_TOKENS,
    served_model_metadata,
    verify_served_model,
)

from gepa_mutations.models.cluster_lm import ClusterLM  # noqa: E402
from gepa_mutations.benchmarks.loader import load_benchmark  # noqa: E402
from gepa_mutations.benchmarks.evaluators import get_adapter  # noqa: E402
from gepa_mutations.metrics.collector import MetricsCollector  # noqa: E402
from gepa_mutations.metrics.tracked_lm import TrackedLM  # noqa: E402

from rdrpe.config import RDRPEConfig  # noqa: E402
from rdrpe.optimization.loop import RDRPEOptimizer  # noqa: E402
from rdrpe.optimization.candidate import count_tokens  # noqa: E402

logger = logging.getLogger(__name__)

FALLBACK_TOKEN_BUDGET = 5_000_000


def _resolve_gepa_budget(benchmark: str, seed: int, runs_dir: Path) -> int | None:
    """Read total_tokens_used from GEPA result.json for matched budget."""
    gepa_result = runs_dir / benchmark / "gepa" / str(seed) / "result.json"
    if not gepa_result.exists():
        return None
    try:
        with open(gepa_result) as f:
            data = json.load(f)
        tokens = data.get("total_tokens_used")
        if tokens and int(tokens) > 0:
            return int(tokens)
    except (json.JSONDecodeError, KeyError, ValueError):
        pass
    return None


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
    raise ValueError(f"Unknown benchmark: {benchmark}")


def run_single(
    benchmark: str,
    seed: int,
    runs_dir: Path,
    token_budget: int | None = None,
    parallel: int = 1,
):
    """Run RDRPE for a single (benchmark, seed) pair."""
    method_dir = "rdrpe_par" if parallel > 1 else "rdrpe"
    result_dir = runs_dir / benchmark / method_dir / str(seed)
    result_path = result_dir / "result.json"

    if result_path.exists():
        logger.info("Skipping %s seed=%d — result.json exists", benchmark, seed)
        return

    # Resolve token budget
    if token_budget is None:
        gepa_budget = _resolve_gepa_budget(benchmark, seed, runs_dir)
        if gepa_budget:
            resolved_budget = gepa_budget
            logger.info("Using GEPA-matched budget: %d tokens", resolved_budget)
        else:
            resolved_budget = FALLBACK_TOKEN_BUDGET
            logger.info("No GEPA result — using fallback budget %d", resolved_budget)
    else:
        resolved_budget = token_budget

    result_dir.mkdir(parents=True, exist_ok=True)

    # Build LMs using shared ClusterLM (direct HTTP, no LiteLLM)
    max_tokens = BENCHMARK_MAX_TOKENS.get(benchmark, MAX_TOKENS_QA)
    executor_lm = ClusterLM(
        base_url=INFERENCE_BASE_URL,
        model=MODEL_NAME,
        temperature=TEMPERATURE,
        max_tokens=max_tokens,
    )
    reflector_lm = ClusterLM(
        base_url=INFERENCE_BASE_URL,
        model=MODEL_NAME,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS_REFLECT,
        top_p=TOP_P,
    )

    # Load config + data
    config = RDRPEConfig()
    data = load_benchmark(benchmark, seed=0)
    stratify_key = _stratify_key_for(benchmark)
    collector = MetricsCollector()

    # Wrap in TrackedLM for token accounting
    tracked_executor = TrackedLM(executor_lm, collector, role="task")
    tracked_reflector = TrackedLM(reflector_lm, collector, role="reflection")

    method_name = "rdrpe_par" if parallel > 1 else "rdrpe"
    logger.info(
        "Starting %s: benchmark=%s seed=%d budget=%d parallel=%d",
        method_name, benchmark, seed, resolved_budget, parallel,
    )

    t0 = time.time()
    try:
        optimizer = RDRPEOptimizer(
            executor_lm=tracked_executor,
            reflector_lm=tracked_reflector,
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
            run_dir=result_dir,
            collector=collector,
            parallel_workers=parallel,
        )

        opt_result = optimizer.optimize()
        wall_clock = time.time() - t0

        # Pick best candidate
        if not opt_result.final_pool:
            raise RuntimeError("Empty Pareto pool")
        best = min(opt_result.final_pool, key=lambda c: (-c.accuracy, c.token_count, -c.consistency))
        final_prompt = best.text
        val_score = float(best.accuracy)

        # Test-set evaluation using ClusterLM
        test_lm = ClusterLM(
            base_url=INFERENCE_BASE_URL,
            model=MODEL_NAME,
            temperature=TEMPERATURE,
            max_tokens=max_tokens,
        )
        test_tracked = TrackedLM(test_lm, collector, role="task")
        test_adapter = get_adapter(benchmark, task_lm=test_tracked)
        test_batch = test_adapter.evaluate(
            data.test, {"system_prompt": final_prompt}, capture_traces=False
        )
        test_score = float(sum(test_batch.scores) / max(len(test_batch.scores), 1))

        total_tokens = (
            collector.task_input_tokens + collector.task_output_tokens
            + collector.reflection_input_tokens + collector.reflection_output_tokens
        )

        result = {
            "metadata": {
                "method": method_name,
                "benchmark": benchmark,
                "seed": seed,
                "infra": INFRA_TAG,
                "inference_endpoint": INFERENCE_BASE_URL,
                "model_tag": MODEL_TAG,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
                "seed_prompt": config.seed_prompt,
                "token_budget": resolved_budget,
                "stop_reason": opt_result.stop_reason,
                "total_generations": opt_result.total_generations,
                "parallel_workers": parallel,
            },
            "test_score": test_score,
            "val_score": val_score,
            "best_prompt": final_prompt,
            "final_prompt_token_count": count_tokens(final_prompt),
            "total_tokens_used": total_tokens,
            "token_breakdown": {
                "task_input": collector.task_input_tokens,
                "task_output": collector.task_output_tokens,
                "reflection_input": collector.reflection_input_tokens,
                "reflection_output": collector.reflection_output_tokens,
            },
            "test_example_scores": [float(s) for s in test_batch.scores],
            "wall_clock_seconds": wall_clock,
        }
        result.update(served_model_metadata())

        with open(result_path, "w") as f:
            json.dump(result, f, indent=2)

        logger.info(
            "  Done: test_score=%.4f tokens=%d wall=%.0fs -> %s",
            test_score, total_tokens, wall_clock, result_path,
        )

    except Exception as e:
        wall_clock = time.time() - t0
        logger.error("%s failed for %s seed=%d: %s", method_name, benchmark, seed, e)
        import traceback
        traceback.print_exc()
        error_result = {
            "metadata": {"method": method_name, "benchmark": benchmark, "seed": seed,
                         "infra": INFRA_TAG, "model_tag": MODEL_TAG, "error": str(e),
                         "wall_clock_seconds": wall_clock, "parallel_workers": parallel},
            "test_score": 0.0, "error": str(e),
        }
        error_result.update(served_model_metadata())
        with open(result_path, "w") as f:
            json.dump(error_result, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Run RDRPE on raycluster")
    parser.add_argument("--benchmark", nargs="+", default=list(BENCHMARKS))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--token-budget", type=int, default=None)
    parser.add_argument("--parallel", type=int, default=1)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    info = verify_served_model(strict=False)
    logger.info(f"Served model: {info.get('id')} (max_len={info.get('max_model_len')})")

    runs_dir = Path("runs") / MODEL_TAG
    runs_dir.mkdir(parents=True, exist_ok=True)

    for benchmark in args.benchmark:
        for seed in args.seeds:
            run_single(benchmark, seed, runs_dir, token_budget=args.token_budget, parallel=args.parallel)

    logger.info("\nAll RDRPE runs complete.")


if __name__ == "__main__":
    main()
