"""Verify HotpotQA loader attaches the upstream `type` field (Phase 2, D10/D18).

This test exercises the real loader, which downloads from HuggingFace.  Skip
when the cache is cold and we have no network, or when SKIP_NETWORK_TESTS=1.
"""

from __future__ import annotations

import os

import pytest


def _load_or_skip():
    try:
        from rdrpe.data.hotpotqa import load
        return load(seed=0)
    except Exception as exc:  # network down, HF dataset cache missing, etc.
        pytest.skip(f"HotpotQA loader unavailable in this environment: {exc}")


@pytest.mark.skipif(
    os.environ.get("SKIP_NETWORK_TESTS") == "1",
    reason="SKIP_NETWORK_TESTS=1 set",
)
def test_hotpotqa_examples_carry_type_field():
    data = _load_or_skip()
    train = data.train

    assert len(train) > 0, "HotpotQA train split should be non-empty"

    types = {getattr(ex, "type", None) for ex in train}
    assert "bridge" in types, f"expected 'bridge' in types, got {types}"
    assert "comparison" in types, f"expected 'comparison' in types, got {types}"
