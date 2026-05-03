"""Per-D9/D10 consistency metric for ``PromptCandidate``.

Consistency is encoded so that **higher = better** (D9). For a candidate
evaluated on a stratified minibatch, we compute the variance of the
per-stratum mean scores and return ``1 - variance``. When any stratum has
fewer than 3 examples, we fall back to global per-example variance and
log a warning (per D10).
"""

from __future__ import annotations

import logging
import statistics
from collections import defaultdict

logger = logging.getLogger(__name__)

_MIN_PER_STRATUM = 3


def task_subset_consistency(
    scores_per_example: dict[str, float],
    strata_per_example: dict[str, str],
) -> float:
    """Compute D9/D10 consistency for one candidate's minibatch evaluation.

    Returns ``1 - variance(per_stratum_means)`` where the variance is
    population variance over per-stratum mean scores. Higher = more
    consistent across task subsets.

    Edge cases (return ``1.0``, the maximum):

    - Empty input — variance is undefined.
    - Only one stratum represented — fewer than two means, variance is
      undefined.
    - Single example total — global-variance fallback also has < 2
      points.

    Fallback (per D10): if any stratum has fewer than 3 examples, the
    per-stratum mean is unreliable. We fall back to ``1 - pvariance`` of
    the per-example scores and emit a warning with the stratum sizes.
    """
    if not scores_per_example:
        return 1.0

    by_stratum: dict[str, list[float]] = defaultdict(list)
    for ex_id, s in scores_per_example.items():
        by_stratum[strata_per_example.get(ex_id, "unknown")].append(s)

    if any(len(v) < _MIN_PER_STRATUM for v in by_stratum.values()):
        sizes = {k: len(v) for k, v in by_stratum.items()}
        logger.warning(
            "task_subset_consistency: some stratum has < %d examples (%s); "
            "falling back to global variance.",
            _MIN_PER_STRATUM,
            sizes,
        )
        scores = list(scores_per_example.values())
        if len(scores) < 2:
            return 1.0
        return 1.0 - statistics.pvariance(scores)

    means = [statistics.fmean(v) for v in by_stratum.values()]
    if len(means) < 2:
        return 1.0
    return 1.0 - statistics.pvariance(means)
