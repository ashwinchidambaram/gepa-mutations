"""Failure clustering for STAMP-V2 reflection."""

from __future__ import annotations

from collections import Counter

from stamp_v2.data.schemas import EvalResult


def map_failure_mode_to_cluster(mode: str) -> str:
    """Map a specific failure mode to a broader failure cluster.

    Clusters group related failures so the reflection model can
    propose targeted bundles.
    """
    mode_lower = mode.lower()

    if "json" in mode_lower:
        return "formatting"
    if "missing_required_word" in mode_lower:
        return "constraint_following"
    if "forbidden_word" in mode_lower:
        return "constraint_following"
    if "wrong_sentence_count" in mode_lower:
        return "constraint_following"
    if "too_verbose" in mode_lower:
        return "verbosity_control"
    if "wrong_start" in mode_lower:
        return "formatting"
    if "wrong_end" in mode_lower:
        return "formatting"
    if "wrong_answer" in mode_lower:
        return "accuracy"
    if "single_fact" in mode_lower:
        return "multi_hop_reasoning"

    return "other"


def cluster_failures(eval_results: list[EvalResult]) -> dict[str, int]:
    """Cluster failures from evaluation results.

    Groups individual failure modes into broader clusters and returns
    counts for each cluster.

    Args:
        eval_results: List of per-example evaluation results.

    Returns:
        Dict mapping cluster name to count of failures in that cluster.
    """
    counter: Counter[str] = Counter()

    for result in eval_results:
        for mode in result.failure_modes:
            cluster = map_failure_mode_to_cluster(mode)
            counter[cluster] += 1

    return dict(counter.most_common())
