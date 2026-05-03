"""Cluster smoke for the GEPA baseline runner.

Gated on ``RDRPE_RUN_CLUSTER=1`` — needs a reachable inference endpoint.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("RDRPE_RUN_CLUSTER"),
    reason="cluster smoke (set RDRPE_RUN_CLUSTER=1 to enable)",
)


def test_gepa_baseline_smoke_hotpotqa(tmp_path):
    """Tiny GEPA run on the cluster → schema-valid result.json with measured tokens."""
    from rdrpe.experiments.run_gepa_baseline import run_gepa_baseline

    out = run_gepa_baseline(
        benchmark="hotpotqa",
        seed=42,
        max_metric_calls=20,  # cheap smoke
        run_dir=tmp_path,
    )

    # Schema check: every canonical key is present.
    for key in (
        "metadata",
        "final_test_accuracy",
        "final_prompt",
        "final_prompt_token_count",
        "total_tokens_used",
        "token_breakdown",
        "val_score",
    ):
        assert key in out, f"missing key {key}"

    assert out["final_prompt_token_count"] >= 1
    assert out["total_tokens_used"] > 0

    # File on disk matches in-memory dict.
    result_path = Path(tmp_path) / "result.json"
    assert result_path.exists()
    on_disk = json.loads(result_path.read_text())
    assert on_disk == out
