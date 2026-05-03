"""Unit tests for StratifiedMinibatchSampler (Phase 2, D18)."""

from __future__ import annotations

from rdrpe.data.sampler import StratifiedMinibatchSampler


class _Item:
    """Tiny stand-in for dspy.Example so tests don't depend on dspy."""

    __slots__ = ("idx", "stratum")

    def __init__(self, idx: int, stratum: str) -> None:
        self.idx = idx
        self.stratum = stratum

    def __repr__(self) -> str:  # pragma: no cover -- debug aid only
        return f"_Item(idx={self.idx}, stratum={self.stratum!r})"


def _key(item: _Item) -> str:
    return item.stratum


def test_deterministic():
    """Same seed -> identical sequence of minibatches across instances."""
    data = [_Item(i, "A" if i % 2 == 0 else "B") for i in range(100)]

    s1 = StratifiedMinibatchSampler(data, _key, minibatch_size=8, seed=42)
    s2 = StratifiedMinibatchSampler(data, _key, minibatch_size=8, seed=42)

    seq1 = [s1.sample() for _ in range(5)]
    seq2 = [s2.sample() for _ in range(5)]

    assert [[id(x) for x in batch] for batch in seq1] == [
        [id(x) for x in batch] for batch in seq2
    ]


def test_stratified_when_balanced():
    """50/50 dataset, minibatch=8 -> exactly 4 As and 4 Bs per minibatch."""
    data = [_Item(i, "A") for i in range(50)] + [_Item(i, "B") for i in range(50, 100)]

    sampler = StratifiedMinibatchSampler(data, _key, minibatch_size=8, seed=7)

    for _ in range(20):
        batch = sampler.sample()
        assert len(batch) == 8
        a_count = sum(1 for x in batch if x.stratum == "A")
        b_count = sum(1 for x in batch if x.stratum == "B")
        assert a_count == 4 and b_count == 4, (a_count, b_count)

    # Balanced case must never trigger the random fallback.
    assert sampler.fallback_count == 0


def test_falls_back_when_stratum_too_small():
    """Stratum B has only 1 item; per_stratum=4 -> fallback path engages."""
    data = [_Item(i, "A") for i in range(99)] + [_Item(99, "B")]

    sampler = StratifiedMinibatchSampler(data, _key, minibatch_size=8, seed=11)

    batch = sampler.sample()
    assert len(batch) == 8
    assert sampler.fallback_count == 1

    # Still fires the fallback on subsequent calls (B is permanently too small).
    sampler.sample()
    assert sampler.fallback_count == 2


def test_empty_dataset_returns_empty():
    sampler = StratifiedMinibatchSampler([], _key, minibatch_size=8, seed=0)
    assert sampler.sample() == []
    assert sampler.fallback_count == 0
