"""3D Pareto frontier over (accuracy, -token_count, consistency) — D9 + D15.

This module is intentionally NOT importing from ``stamp_v2`` (per D1).
The 2D dominance helper in ``stamp_v2/optimization/pareto.py`` was the
inspiration for the *shape* of :func:`dominates`, but RDRPE specializes
to three axes and adds frontier-tenure tracking + merge-pair sampling
that STAMP_v2 doesn't need.

Axes per D9:

- ``accuracy``    — higher is better
- ``token_count`` — lower is better
- ``consistency`` — higher is better (``1 - var(per_stratum_means)``)

Capacity is capped at ``max_size=12`` (D15). When more than that survive
non-domination, the lowest-tenure candidates are evicted first; "tenure"
is the number of ``update()`` calls a candidate has survived as
non-dominated.
"""

from __future__ import annotations

import random
from collections import defaultdict

from rdrpe.optimization.candidate import PromptCandidate


def dominates(a: PromptCandidate, b: PromptCandidate) -> bool:
    """Return ``True`` iff ``a`` Pareto-dominates ``b`` on all 3 axes.

    Per D9: ``a`` dominates ``b`` iff ``a.accuracy >= b.accuracy`` AND
    ``a.token_count <= b.token_count`` AND
    ``a.consistency >= b.consistency``, with at least one of these
    strict.
    """
    acc_ok = a.accuracy >= b.accuracy
    tok_ok = a.token_count <= b.token_count
    con_ok = a.consistency >= b.consistency
    if not (acc_ok and tok_ok and con_ok):
        return False
    return (
        a.accuracy > b.accuracy
        or a.token_count < b.token_count
        or a.consistency > b.consistency
    )


class MultiObjectiveParetoFrontier:
    """3D Pareto frontier with capacity, tenure tracking, and samplers.

    Maintains a bounded set of non-dominated :class:`PromptCandidate`
    instances. ``update()`` is the only mutating entry point; samplers
    are read-only and accept an explicit ``rng`` for reproducibility.
    """

    def __init__(self, max_size: int = 12):
        self.max_size = max_size
        self._members: dict[str, PromptCandidate] = {}
        # Frontier-tenure count: how many ``update()`` calls a candidate
        # survived as non-dominated. Higher = more "central" candidate.
        self._tenure: dict[str, int] = defaultdict(int)

    @property
    def members(self) -> list[PromptCandidate]:
        """Snapshot of current frontier members (insertion order)."""
        return list(self._members.values())

    def update(self, new_candidates: list[PromptCandidate]) -> set[str]:
        """Insert candidates, strip dominated, cap by tenure.

        Process per call:

        1. Insert all ``new_candidates`` (deduped by ``id``).
        2. Strip any candidate that is dominated by another current
           member.
        3. Bump tenure for every survivor by 1.
        4. If still over capacity, evict lowest-tenure members until at
           ``max_size``.

        Returns the set of candidate IDs evicted in steps 2 and 4.
        """
        # Step 1: insert (dedupe by id).
        for c in new_candidates:
            self._members[c.id] = c

        # Step 2: strip dominated.
        ids = list(self._members.keys())
        evicted: set[str] = set()
        for i, ci in enumerate(ids):
            if ci in evicted:
                continue
            for j, cj in enumerate(ids):
                if i == j or cj in evicted:
                    continue
                if dominates(self._members[cj], self._members[ci]):
                    evicted.add(ci)
                    break

        for ev in evicted:
            del self._members[ev]
            self._tenure.pop(ev, None)

        # Step 3: bump tenure for all survivors.
        for sid in self._members:
            self._tenure[sid] += 1

        # Step 4: cap at max_size by lowest tenure (ties → arbitrary).
        if len(self._members) > self.max_size:
            sorted_by_tenure = sorted(
                self._members.keys(), key=lambda k: self._tenure[k]
            )
            to_drop = sorted_by_tenure[: len(self._members) - self.max_size]
            for d in to_drop:
                del self._members[d]
                self._tenure.pop(d, None)
                evicted.add(d)

        return evicted

    def sample_parent(self, rng: random.Random) -> PromptCandidate:
        """Sample one parent, weighted by frontier-tenure (+1 smoothing).

        Newer survivors (tenure 0) still have non-zero probability via
        the +1 smoothing; long-tenured "central" candidates are picked
        proportionally more often.
        """
        if not self._members:
            raise ValueError("Frontier is empty.")
        ids = list(self._members.keys())
        weights = [self._tenure[i] + 1 for i in ids]  # +1 to avoid zero weight
        chosen_id = rng.choices(ids, weights=weights, k=1)[0]
        return self._members[chosen_id]

    def sample_two_for_merge(
        self, rng: random.Random
    ) -> tuple[PromptCandidate, PromptCandidate]:
        """Pick (accuracy-strong, rate-strong) candidates for a merge.

        - With ≥2 members: returns ``(argmax accuracy, argmin token_count)``.
          If both extrema resolve to the same candidate, the second slot
          falls back to a random other member.
        - With 1 member: returns ``(only, only)`` — the caller decides
          whether to skip merging or self-merge.
        """
        members = self.members
        if len(members) < 2:
            only = members[0]
            return only, only
        acc_strong = max(members, key=lambda c: c.accuracy)
        rate_strong = min(members, key=lambda c: c.token_count)
        if acc_strong.id == rate_strong.id:
            others = [c for c in members if c.id != acc_strong.id]
            return acc_strong, rng.choice(others)
        return acc_strong, rate_strong
