"""Tests for ``rdrpe.optimization.metrics.task_subset_consistency`` (D9 + D10)."""

from __future__ import annotations

import logging

import pytest

from rdrpe.optimization.metrics import task_subset_consistency


def test_perfect_consistency_when_all_same():
    """All scores identical → per-stratum means identical → variance 0."""
    scores = {f"ex{i}": 0.5 for i in range(6)}
    strata = {f"ex{i}": ("A" if i < 3 else "B") for i in range(6)}
    assert task_subset_consistency(scores, strata) == 1.0


def test_zero_consistency_when_strata_means_split():
    """Stratum A all 1.0, Stratum B all 0.0 → means [1.0, 0.0] →
    pvariance = 0.25 → consistency = 0.75 (hand-computed).
    """
    scores = {
        "a1": 1.0, "a2": 1.0, "a3": 1.0,
        "b1": 0.0, "b2": 0.0, "b3": 0.0,
    }
    strata = {
        "a1": "A", "a2": "A", "a3": "A",
        "b1": "B", "b2": "B", "b3": "B",
    }
    assert task_subset_consistency(scores, strata) == pytest.approx(0.75)


def test_fallback_logs_when_stratum_too_small(caplog):
    """A stratum with 1 example triggers the < 3 fallback path."""
    scores = {"a1": 1.0, "a2": 1.0, "a3": 1.0, "b1": 0.0}
    strata = {"a1": "A", "a2": "A", "a3": "A", "b1": "B"}

    with caplog.at_level(logging.WARNING, logger="rdrpe.optimization.metrics"):
        result = task_subset_consistency(scores, strata)

    # Fallback uses global pvariance over [1, 1, 1, 0] = 0.1875,
    # so consistency = 1 - 0.1875 = 0.8125.
    assert result == pytest.approx(0.8125)
    assert any("falling back to global variance" in rec.message for rec in caplog.records)


def test_empty_input_returns_one():
    """Empty inputs → undefined variance → return 1.0 by convention."""
    assert task_subset_consistency({}, {}) == 1.0


def test_single_stratum_returns_one():
    """All examples in one stratum → only one mean → return 1.0."""
    scores = {f"ex{i}": float(i) / 10.0 for i in range(5)}
    strata = {f"ex{i}": "only" for i in range(5)}
    assert task_subset_consistency(scores, strata) == 1.0
