"""STAMP-V2 experiment runner."""

from __future__ import annotations

import json
import logging
import sys
import uuid
from datetime import datetime
from pathlib import Path

from stamp_v2.config import StampConfig
from stamp_v2.data.splits import split_benchmark
from stamp_v2.data.synthetic_constraints import generate_synthetic_benchmark
from stamp_v2.evaluators.constraint_eval import ConstraintEvaluator
from stamp_v2.models.ollama_client import OllamaClient
from stamp_v2.optimization.stamp_optimizer import STAMPV2Optimizer
from stamp_v2.reports.export_markdown import export_report

logger = logging.getLogger(__name__)


def run_experiment(
    config_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> None:
    """Run a full STAMP-V2 optimization experiment.

    Args:
        config_path: Path to YAML config file (uses defaults if None).
        output_dir: Output directory (auto-generated if None).
    """
    # Load config
    if config_path:
        config = StampConfig.load_from_yaml(config_path)
    else:
        config = StampConfig()

    # Set up output directory
    if output_dir is None:
        run_id = f"stamp_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        out_path = Path("outputs") / run_id
    else:
        out_path = Path(output_dir)

    out_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {out_path}")

    # Save config
    config.to_yaml(out_path / "config.yaml")

    # Generate synthetic benchmark
    logger.info(f"Generating synthetic benchmark (seed={config.random_seed})...")
    examples = generate_synthetic_benchmark(n=200, seed=config.random_seed)
    split = split_benchmark(
        examples,
        diagnostic_size=config.diagnostic_batch_size,
        validation_size=config.validation_batch_size,
        seed=config.random_seed,
    )
    logger.info(
        f"Split: {len(split.diagnostic)} diagnostic, "
        f"{len(split.validation)} validation, "
        f"{len(split.holdout)} holdout"
    )

    # Build model clients
    task_model = OllamaClient(
        model_name=config.task_model.model_name,
        base_url=config.task_model.base_url,
        temperature=config.task_model.temperature,
        top_p=config.task_model.top_p,
        max_tokens=config.task_model.max_tokens,
        timeout=config.task_model.timeout,
    )
    reflector_model = OllamaClient(
        model_name=config.reflector_model.model_name,
        base_url=config.reflector_model.base_url,
        temperature=config.reflector_model.temperature,
        top_p=config.reflector_model.top_p,
        max_tokens=config.reflector_model.max_tokens,
        timeout=config.reflector_model.timeout,
    )

    # Build evaluator
    evaluator = ConstraintEvaluator()

    # Run optimizer
    optimizer = STAMPV2Optimizer(
        task_model=task_model,
        reflector_model=reflector_model,
        evaluator=evaluator,
        config=config,
        output_dir=out_path,
    )

    logger.info("Starting STAMP-V2 optimization...")
    result = optimizer.optimize(split)

    # Save frontier
    frontier_data = []
    for c in result.frontier:
        frontier_data.append({
            "id": c.id,
            "prompt": c.render(),
            "token_count": c.token_count,
            "score_mean": c.score_mean,
            "score_std": c.score_std,
        })
    with open(out_path / "frontier.json", "w") as f:
        json.dump(frontier_data, f, indent=2)

    # Save best-by-budget
    best_by_budget = {}
    for budget, candidate in result.best_per_budget.items():
        if candidate:
            best_by_budget[str(budget)] = {
                "id": candidate.id,
                "prompt": candidate.render(),
                "token_count": candidate.token_count,
                "score_mean": candidate.score_mean,
            }
    with open(out_path / "best_by_budget.json", "w") as f:
        json.dump(best_by_budget, f, indent=2)

    # Save final prompts
    prompts_dir = out_path / "final_prompts"
    prompts_dir.mkdir(exist_ok=True)

    for budget, candidate in result.best_per_budget.items():
        if candidate:
            (prompts_dir / f"best_{budget}.txt").write_text(candidate.render())

    if result.shortest_near_best:
        (prompts_dir / "shortest_near_best.txt").write_text(
            result.shortest_near_best.render()
        )

    if result.best_raw:
        (prompts_dir / "best_raw.txt").write_text(result.best_raw.render())

    # Generate report
    export_report(result, config, out_path / "report.md")

    # Summary
    logger.info(f"\n{'='*60}")
    logger.info(f"STAMP-V2 Optimization Complete")
    logger.info(f"{'='*60}")
    logger.info(f"Rounds completed: {result.rounds_completed}")
    logger.info(f"Candidate evals: {result.total_candidate_evals}")
    logger.info(f"Example evals: {result.total_example_evals}")
    logger.info(f"Frontier size: {len(result.frontier)}")
    if result.best_raw:
        logger.info(
            f"Best raw score: {result.best_raw.score_mean:.4f} "
            f"({result.best_raw.token_count} tokens)"
        )
    if result.shortest_near_best:
        logger.info(
            f"Shortest near-best: {result.shortest_near_best.score_mean:.4f} "
            f"({result.shortest_near_best.token_count} tokens)"
        )
    logger.info(f"Output: {out_path}")


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config_path = sys.argv[1] if len(sys.argv) > 1 else None
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None

    run_experiment(config_path=config_path, output_dir=output_dir)


if __name__ == "__main__":
    main()
