"""Cluster smoke test for the Phase 1 EvaluatorRunner.

Hits the SupportVectors raycluster (D2: ``http://10.0.10.66:8123/v1``) end-to-end
with 4 HotpotQA examples and the canonical seed prompt. Verifies the LM
factory + adapter + runner stack actually produces traces with real outputs
and nonzero token counts.

Gated on ``RDRPE_RUN_CLUSTER=1`` because it requires (a) VPN to the cluster
and (b) ~30s of LM calls. Run with::

    RDRPE_RUN_CLUSTER=1 uv run pytest tests/validation/rdrpe/test_cluster_smoke.py -s
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("RDRPE_RUN_CLUSTER"),
    reason="cluster smoke — set RDRPE_RUN_CLUSTER=1 to run",
)


def test_hotpotqa_4example_smoke() -> None:
    from gepa_mutations.benchmarks.hotpotqa import load_hotpotqa
    from gepa_mutations.config import Settings
    from rdrpe.evaluators.runner import EvaluatorRunner
    from rdrpe.models.factory import make_executor

    settings = Settings()
    lm = make_executor(settings)
    data = load_hotpotqa(seed=0)
    examples = data.train[:4]
    assert len(examples) == 4, "HotpotQA train split is unexpectedly small"

    runner = EvaluatorRunner("hotpotqa", lm)
    traces = runner.evaluate_candidate(
        "You are a helpful assistant.", examples
    )

    assert len(traces) == 4
    for t in traces:
        assert t.raw_output, f"empty raw_output for trace {t.example_id}"
        assert t.input_tokens > 0, (
            f"input_tokens=0 for trace {t.example_id} — _last_usage missing?"
        )
