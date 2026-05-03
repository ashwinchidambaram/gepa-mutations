from __future__ import annotations

import logging
import random
from collections import defaultdict
from typing import Callable

logger = logging.getLogger(__name__)


class StratifiedMinibatchSampler:
    """Deterministic stratified minibatch sampler.

    Per D18: guarantees >= ``minibatch_size // n_strata`` examples per stratum
    when possible; falls back to uniform random sampling and logs a warning
    when any stratum is too small.

    Attributes:
        fallback_count: int -- number of times the random fallback was used.
    """

    def __init__(
        self,
        dataset: list,
        stratify_key: Callable,
        minibatch_size: int,
        seed: int,
    ):
        self.dataset = list(dataset)
        self.stratify_key = stratify_key
        self.minibatch_size = minibatch_size
        self._rng = random.Random(seed)
        self._strata: dict[str, list] = defaultdict(list)
        for ex in self.dataset:
            self._strata[stratify_key(ex)].append(ex)
        self.fallback_count = 0

    def sample(self) -> list:
        """Return one minibatch."""
        n_strata = len(self._strata)
        if n_strata == 0:
            return []
        per_stratum = self.minibatch_size // n_strata
        if any(len(items) < per_stratum for items in self._strata.values()):
            self.fallback_count += 1
            logger.warning(
                "Stratified sampling fallback: some stratum has < %d examples; "
                "using uniform random. fallback_count=%d",
                per_stratum, self.fallback_count,
            )
            return self._rng.sample(self.dataset, min(self.minibatch_size, len(self.dataset)))

        # Sample per_stratum from each, then top up randomly to minibatch_size.
        out = []
        for items in self._strata.values():
            out.extend(self._rng.sample(items, per_stratum))
        deficit = self.minibatch_size - len(out)
        if deficit > 0:
            remaining = [ex for ex in self.dataset if ex not in out]
            if remaining:
                out.extend(self._rng.sample(remaining, min(deficit, len(remaining))))
        return out
