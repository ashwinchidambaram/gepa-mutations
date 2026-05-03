"""Cluster smoke for the RDRPE runner.

Gated on ``RDRPE_RUN_CLUSTER=1`` — needs a reachable inference endpoint.
The PM runs this; CI does not.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("RDRPE_RUN_CLUSTER"),
    reason="cluster smoke (set RDRPE_RUN_CLUSTER=1 to enable)",
)


def test_rdrpe_smoke_hotpotqa(tmp_path):
    from rdrpe.experiments.run_rdrpe import run_rdrpe

    out = run_rdrpe(
        benchmark="hotpotqa",
        seed=42,
        token_budget=30000,  # small synthetic budget
        run_dir=tmp_path,
    )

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

    # trajectory.jsonl exists with at least 1 line (the seed) + a final summary.
    traj = Path(tmp_path) / "trajectory.jsonl"
    assert traj.exists()
    lines = traj.read_text().strip().splitlines()
    assert len(lines) >= 2  # seed row + final summary
