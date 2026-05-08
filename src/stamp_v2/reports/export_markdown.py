"""Markdown report generation for STAMP-V2."""

from __future__ import annotations

from pathlib import Path

from stamp_v2.config import StampConfig
from stamp_v2.optimization.stamp_optimizer import OptimizationResult


def export_report(
    result: OptimizationResult,
    config: StampConfig,
    output_path: Path,
) -> None:
    """Generate a markdown report summarizing the optimization run.

    Args:
        result: Optimization result.
        config: Configuration used.
        output_path: Path to write report.md.
    """
    lines = []
    lines.append(f"# STAMP-V2 Report: {config.experiment_name}")
    lines.append("")
    lines.append(f"**Seed:** {config.random_seed}")
    lines.append(f"**Model:** {config.task_model.model_name}")
    lines.append(f"**Budget:** {config.rollout_budget_candidate_evals} candidate evals")
    lines.append("")

    # Summary stats
    lines.append("## Summary")
    lines.append("")
    lines.append(f"| Metric | Value |")
    lines.append(f"|--------|-------|")
    lines.append(f"| Rounds completed | {result.rounds_completed} |")
    lines.append(f"| Candidate evals used | {result.total_candidate_evals} |")
    lines.append(f"| Example evals used | {result.total_example_evals} |")
    lines.append(f"| Frontier size | {len(result.frontier)} |")
    lines.append(f"| Total candidates evaluated | {len(result.all_candidates)} |")
    lines.append("")

    # Seed vs best
    seed_score = result.all_candidates[0].score_mean if result.all_candidates else None
    best_score = result.best_raw.score_mean if result.best_raw else None

    if seed_score is not None and best_score is not None:
        gain = best_score - seed_score
        lines.append("## Performance Gain")
        lines.append("")
        lines.append(f"| | Score | Tokens |")
        lines.append(f"|---|---:|---:|")
        lines.append(
            f"| Seed | {seed_score:.4f} | "
            f"{result.all_candidates[0].token_count} |"
        )
        if result.best_raw:
            lines.append(
                f"| Best raw | {best_score:.4f} | "
                f"{result.best_raw.token_count} |"
            )
        if result.shortest_near_best:
            lines.append(
                f"| Shortest near-best | {result.shortest_near_best.score_mean:.4f} | "
                f"{result.shortest_near_best.token_count} |"
            )
        lines.append(f"| **Absolute gain** | **{gain:+.4f}** | |")
        lines.append("")

    # Token budget sweep
    lines.append("## Token Budget Sweep")
    lines.append("")
    lines.append("| Budget | Best Score | Tokens | Candidate ID |")
    lines.append("|---:|---:|---:|---|")

    for budget in config.token_budget_targets:
        candidate = result.best_per_budget.get(budget)
        if candidate:
            lines.append(
                f"| {budget} | {candidate.score_mean:.4f} | "
                f"{candidate.token_count} | {candidate.id} |"
            )
        else:
            lines.append(f"| {budget} | — | — | — |")
    lines.append("")

    # Pareto frontier
    lines.append("## Pareto Frontier")
    lines.append("")
    lines.append("| ID | Score | Tokens | Gain/100tok |")
    lines.append("|---|---:|---:|---:|")

    for c in sorted(result.frontier, key=lambda x: x.token_count or 0):
        gain_per_100 = 0.0
        if seed_score and c.score_mean and c.token_count:
            gain_per_100 = (c.score_mean - seed_score) / c.token_count * 100
        lines.append(
            f"| {c.id} | {c.score_mean:.4f} | {c.token_count} | {gain_per_100:.2f} |"
        )
    lines.append("")

    # Best raw prompt
    if result.best_raw:
        lines.append("## Best Raw Prompt")
        lines.append("")
        lines.append("```")
        lines.append(result.best_raw.render())
        lines.append("```")
        lines.append("")

    # Shortest near-best prompt
    if result.shortest_near_best and result.shortest_near_best.id != (
        result.best_raw.id if result.best_raw else None
    ):
        lines.append("## Shortest Near-Best Prompt")
        lines.append("")
        lines.append("```")
        lines.append(result.shortest_near_best.render())
        lines.append("```")
        lines.append("")

    output_path.write_text("\n".join(lines))
