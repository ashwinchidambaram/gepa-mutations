"""Run CARD-STAMP on real benchmarks on the raycluster.

Usage:
    uv run python scripts/raycluster/run_card_stamp.py --benchmark hover --seeds 42 123 456 789 1024
    uv run python scripts/raycluster/run_card_stamp.py --benchmark hover --seeds 42 --parallel 16

Results saved to: runs/qwen3.5-27b/{benchmark}/card_stamp/{seed}/result.json
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from config import (  # noqa: E402
    BENCHMARKS,
    BENCHMARK_MAX_TOKENS,
    INFERENCE_BASE_URL,
    INFRA_TAG,
    MAX_TOKENS_QA,
    MAX_TOKENS_REFLECT,
    MODEL_FULL_NAME,
    MODEL_NAME,
    MODEL_TAG,
    SEEDS,
    TEMPERATURE,
    served_model_metadata,
    verify_served_model,
)

from gepa_mutations.benchmarks.loader import load_benchmark  # noqa: E402
from gepa_mutations.benchmarks.evaluators import get_adapter  # noqa: E402
from gepa_mutations.models.cluster_lm import ClusterLM  # noqa: E402

from card_stamp.config import CardStampConfig  # noqa: E402
from card_stamp.models.base import ModelResponse  # noqa: E402
from card_stamp.optimizer import CardStampOptimizer  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Seed prompts (same as ISO/GEPA/STAMP)
SEED_PROMPT = "You are a helpful assistant."
BENCHMARK_SEED_PROMPTS = {
    "aime": (
        "You are a helpful assistant. You are given a question and you need to answer "
        "it. The answer should be given at the end of your response in exactly the "
        "format '### <final answer>'"
    ),
}


def get_seed_prompt(benchmark: str) -> str:
    return BENCHMARK_SEED_PROMPTS.get(benchmark, SEED_PROMPT)


class ClusterLMAdapter:
    """Adapts ClusterLM to BaseModelClient protocol (sync complete() interface)."""

    def __init__(self, cluster_lm: ClusterLM):
        self.lm = cluster_lm

    def complete(self, messages: list[dict[str, str]]) -> ModelResponse:
        """Send messages and return ModelResponse."""
        text = self.lm(messages)
        usage = self.lm._last_usage
        return ModelResponse(
            text=text,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
        )


def make_adapter_scorer(benchmark_name: str, task_lm, dspy_examples: list):
    """Build a scorer function using the canonical adapter from evaluators.py.

    This ensures scoring consistency with GEPA, baseline, and RDRPE runners.
    The scorer wraps adapter._score() to match CARD-STAMP's expected signature:
        scorer(input_text, prediction, gold) -> (score, feedback)

    For benchmarks that need rich example attributes (IFBench: constraints,
    PUPA: pii_units), we maintain a lookup table from input_text to the
    original dspy.Example objects.
    """
    adapter = get_adapter(benchmark_name, task_lm=task_lm)

    # Build lookup from input_text -> dspy.Example for rich attributes
    # (IFBench needs .constraints, PUPA needs .pii_units)
    example_lookup: dict[str, object] = {}
    for ex in dspy_examples:
        example_lookup[str(ex.input)] = ex

    def scorer(input_text: str, prediction: str, gold: str) -> tuple[float, str]:
        # Look up the original dspy.Example for rich attributes
        original_example = example_lookup.get(input_text)
        if original_example is not None:
            score, feedback = adapter._score(original_example, prediction)
        else:
            # Fallback: construct a minimal example with just the answer
            import dspy
            minimal = dspy.Example(input=input_text, answer=gold).with_inputs("input")
            score, feedback = adapter._score(minimal, prediction)
        return score, feedback

    return scorer


def convert_examples(dspy_examples, benchmark_name: str) -> list[dict]:
    """Convert dspy.Example objects to dict format for CARD-STAMP."""
    examples = []
    for i, ex in enumerate(dspy_examples):
        examples.append({
            "id": f"{benchmark_name}_{i:04d}",
            "input_text": str(ex.input),
            "expected_output": str(getattr(ex, "answer", "")),
        })
    return examples


def run_single(
    benchmark_name: str,
    seed: int,
    runs_dir: Path,
    parallel_workers: int = 16,
) -> None:
    """Run CARD-STAMP optimization for one benchmark/seed."""
    method_name = "card_stamp"
    result_path = runs_dir / benchmark_name / method_name / str(seed) / "result.json"

    if result_path.exists():
        logger.info(f"Skipping {benchmark_name}/{method_name}/seed={seed} (already exists)")
        return

    logger.info(f"\n{'='*60}")
    logger.info(f"CARD-STAMP: {benchmark_name} / seed={seed}")
    logger.info(f"{'='*60}")

    t0 = time.time()

    # Load benchmark data
    data = load_benchmark(benchmark_name, seed=0)
    trainset = convert_examples(data.train, benchmark_name)
    valset = convert_examples(data.val, benchmark_name)
    testset = convert_examples(data.test, benchmark_name)
    logger.info(f"  Data: {len(trainset)} train, {len(valset)} val, {len(testset)} test")

    # Build model clients
    max_tokens = BENCHMARK_MAX_TOKENS.get(benchmark_name, MAX_TOKENS_QA)

    task_lm = ClusterLM(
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
    )

    # Adapt to BaseModelClient protocol
    task_client = ClusterLMAdapter(task_lm)
    reflector_client = ClusterLMAdapter(reflector_lm)

    # Build scorer using canonical adapter (same as GEPA/baseline/RDRPE)
    all_dspy_examples = data.train + data.val + data.test
    scorer = make_adapter_scorer(benchmark_name, task_lm, all_dspy_examples)

    # Build config
    seed_prompt = get_seed_prompt(benchmark_name)
    config = CardStampConfig(
        max_rounds=120,
        stagnation_patience=10,
        diagnostic_batch_size=min(32, len(trainset)),
        validation_batch_size=min(64, len(valset)),
        parallel_workers=parallel_workers,
        seed_prompt=seed_prompt,
    )

    # Run optimization
    run_dir = result_path.parent
    run_dir.mkdir(parents=True, exist_ok=True)

    import random
    random.seed(seed)

    optimizer = CardStampOptimizer(
        task_model=task_client,
        reflector_model=reflector_client,
        scorer=scorer,
        config=config,
    )

    try:
        result = optimizer.optimize(
            train_examples=trainset,
            validation_examples=valset,
            seed_prompts=[seed_prompt],
        )
        best_prompt = result.best_prompt
        wall_clock = result.wall_clock_seconds
        termination = result.termination_reason
    except Exception as e:
        logger.error(f"  Optimization failed: {e}")
        import traceback
        traceback.print_exc()
        best_prompt = seed_prompt
        wall_clock = time.time() - t0
        termination = f"error: {str(e)[:200]}"
        result = None

    # Evaluate best prompt on test set using canonical adapter (same as GEPA/RDRPE)
    logger.info(f"  Evaluating best prompt on test set ({len(data.test)} examples)...")
    test_eval_lm = ClusterLM(
        base_url=INFERENCE_BASE_URL,
        model=MODEL_NAME,
        temperature=TEMPERATURE,
        max_tokens=max_tokens,
    )
    test_adapter = get_adapter(benchmark_name, task_lm=test_eval_lm)
    test_batch = test_adapter.evaluate(
        data.test, {"system_prompt": best_prompt}, capture_traces=False
    )
    test_scores = [float(s) for s in test_batch.scores]
    test_score = sum(test_scores) / max(len(test_scores), 1)
    logger.info(f"  Test score: {test_score:.4f}")
    logger.info(f"  Wall clock: {wall_clock:.1f}s ({wall_clock/60:.1f}m)")

    # Build result dict
    git_sha = ""
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        pass

    result_dict = {
        "metadata": {
            "model_tag": MODEL_TAG,
            "model_name": MODEL_FULL_NAME,
            "infra": INFRA_TAG,
            "inference_endpoint": INFERENCE_BASE_URL,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "git_sha": git_sha,
            "seed": seed,
            "benchmark": benchmark_name,
            "method": method_name,
            "seed_prompt": seed_prompt,
        },
        "test_score": test_score,
        "val_score": result.best_score if result else None,
        "best_prompt": best_prompt,
        "best_prompt_tokens": result.best_tokens if result else 0,
        "test_example_scores": test_scores,
        "frontier_size": len(result.frontier) if result else 0,
        "rounds_completed": result.rounds_completed if result else 0,
        "termination": termination,
        "wall_clock_seconds": wall_clock,
        "beta_final": result.beta_state.global_beta if result else None,
    }
    result_dict.update(served_model_metadata())

    # Save result
    with open(result_path, "w") as f:
        json.dump(result_dict, f, indent=2)

    # Save round logs
    if result and result.round_logs:
        logs_path = run_dir / "round_logs.jsonl"
        with open(logs_path, "w") as f:
            for log in result.round_logs:
                f.write(json.dumps(log) + "\n")

    logger.info(f"  Saved: {result_path}")


def main():
    parser = argparse.ArgumentParser(description="Run CARD-STAMP on benchmarks")
    parser.add_argument(
        "--benchmark", nargs="+", default=list(BENCHMARKS),
        help="Benchmarks to run",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=SEEDS,
        help="Random seeds",
    )
    parser.add_argument(
        "--parallel", type=int, default=16,
        help="Parallel workers for batch evaluation",
    )
    args = parser.parse_args()

    info = verify_served_model(strict=False)
    logger.info(f"Served model: {info.get('id')} (max_len={info.get('max_model_len')})")

    runs_dir = Path("runs") / MODEL_TAG
    logger.info(f"Method: card_stamp (workers={args.parallel})")

    for benchmark in args.benchmark:
        for seed in args.seeds:
            run_single(benchmark, seed, runs_dir, parallel_workers=args.parallel)

    logger.info("\nAll runs complete.")


if __name__ == "__main__":
    main()
