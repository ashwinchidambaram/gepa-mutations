"""Tests for the 3D Pareto frontier (``rdrpe.optimization.pareto``)."""

from __future__ import annotations

import random

from rdrpe.optimization.candidate import PromptCandidate
from rdrpe.optimization.pareto import (
    MultiObjectiveParetoFrontier,
    dominates,
)


def _mk(id_: str, acc: float, tok: int, con: float) -> PromptCandidate:
    """Build a minimal candidate with a fixed ``id`` for tests.

    We bypass ``from_text`` because we want full control over ``id``
    (otherwise two test candidates with identical text + scores would
    collide in the frontier dict).
    """
    return PromptCandidate(
        id=id_,
        text=f"prompt-{id_}",
        parent_ids=(),
        mutation_kind="seed",
        accuracy=acc,
        token_count=tok,
        consistency=con,
        generation=0,
        scores_per_example={},
        strata_per_example={},
    )


def test_dominates_basic():
    """Strong candidate beats weak on all 3 axes."""
    strong = _mk("s", acc=0.9, tok=50, con=0.8)
    weak = _mk("w", acc=0.5, tok=200, con=0.2)
    assert dominates(strong, weak) is True
    assert dominates(weak, strong) is False


def test_dominates_strict_required():
    """Identical candidates → neither dominates (no strict inequality)."""
    a = _mk("a", acc=0.7, tok=100, con=0.5)
    b = _mk("b", acc=0.7, tok=100, con=0.5)
    assert dominates(a, b) is False
    assert dominates(b, a) is False


def test_three_corners_all_survive():
    """Three corner-strong candidates all stay on the frontier."""
    acc_corner = _mk("acc", acc=0.95, tok=300, con=0.30)
    tok_corner = _mk("tok", acc=0.50, tok=20, con=0.30)
    con_corner = _mk("con", acc=0.50, tok=300, con=0.95)

    frontier = MultiObjectiveParetoFrontier(max_size=12)
    evicted = frontier.update([acc_corner, tok_corner, con_corner])

    assert evicted == set()
    ids = {c.id for c in frontier.members}
    assert ids == {"acc", "tok", "con"}


def test_capacity_evicts_lowest_tenure():
    """When over capacity, the most recently arrived (lowest tenure) is dropped."""
    frontier = MultiObjectiveParetoFrontier(max_size=3)

    # Build 3 mutually non-dominated candidates (corners of a 3D simplex).
    c1 = _mk("c1", acc=0.9, tok=300, con=0.30)
    c2 = _mk("c2", acc=0.50, tok=20, con=0.30)
    c3 = _mk("c3", acc=0.50, tok=300, con=0.95)
    frontier.update([c1])  # c1 tenure → 1
    frontier.update([c2])  # c1 tenure → 2, c2 tenure → 1
    frontier.update([c3])  # c1 → 3, c2 → 2, c3 → 1

    # Add a 4th non-dominated candidate (intermediate on all axes — sits in a
    # corner the others don't): high consistency + low tokens but mid accuracy.
    c4 = _mk("c4", acc=0.60, tok=50, con=0.50)
    evicted = frontier.update([c4])

    # c4 is the youngest (tenure 1 after this update); the other three have
    # tenure 4, 3, 2. Lowest tenure wins eviction → c4 is evicted.
    assert "c4" in evicted
    assert {c.id for c in frontier.members} == {"c1", "c2", "c3"}


def test_sample_parent_deterministic_with_seed():
    """Same frontier + same seed → same sample."""
    frontier = MultiObjectiveParetoFrontier(max_size=12)
    frontier.update([
        _mk("a", acc=0.9, tok=300, con=0.30),
        _mk("b", acc=0.50, tok=20, con=0.30),
        _mk("c", acc=0.50, tok=300, con=0.95),
    ])

    rng1 = random.Random(42)
    rng2 = random.Random(42)
    picks_1 = [frontier.sample_parent(rng1).id for _ in range(20)]
    picks_2 = [frontier.sample_parent(rng2).id for _ in range(20)]
    assert picks_1 == picks_2


def test_sample_two_for_merge_picks_acc_and_rate_strong():
    """3-corner frontier → returns (max-accuracy, min-token_count)."""
    acc_corner = _mk("acc", acc=0.95, tok=300, con=0.30)
    tok_corner = _mk("tok", acc=0.50, tok=20, con=0.30)
    con_corner = _mk("con", acc=0.50, tok=300, con=0.95)

    frontier = MultiObjectiveParetoFrontier(max_size=12)
    frontier.update([acc_corner, tok_corner, con_corner])

    rng = random.Random(0)
    a, b = frontier.sample_two_for_merge(rng)
    assert a.id == "acc"
    assert b.id == "tok"


def test_sample_two_for_merge_fallback_when_lt2():
    """Single-member frontier → returns (only, only)."""
    frontier = MultiObjectiveParetoFrontier(max_size=12)
    only = _mk("only", acc=0.7, tok=100, con=0.5)
    frontier.update([only])

    rng = random.Random(0)
    a, b = frontier.sample_two_for_merge(rng)
    assert a.id == "only"
    assert b.id == "only"
