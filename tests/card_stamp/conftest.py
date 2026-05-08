"""Shared fixtures for CARD-STAMP tests."""

from __future__ import annotations

import pytest

from card_stamp.config import CardStampConfig
from card_stamp.models.fake import FakeModelClient
from card_stamp.optimization.candidate import PromptCandidate


@pytest.fixture
def config():
    """Default test config with reduced sizes for speed."""
    return CardStampConfig(
        max_rounds=5,
        stagnation_patience=3,
        diagnostic_batch_size=4,
        validation_batch_size=8,
        parallel_workers=1,
        max_frontier_size=10,
        tier_cap=3,
    )


@pytest.fixture
def fake_model():
    """Fake model that returns a fixed response."""
    return FakeModelClient(responses="test answer")


@pytest.fixture
def reflector_model():
    """Fake reflector model that returns valid JSON."""
    def respond(messages):
        # Detect what kind of reflection is requested
        content = messages[-1].get("content", "")
        if "compressing" in content.lower():
            return '{"new_prompt": "Be concise.", "removed_sections": ["generic advice"], "preserved_sections": ["format"], "rationale": "removed fluff"}'
        elif "bundles" in content.lower():
            return '[{"bundle_name": "reasoning_fix", "failure_cluster": "reasoning", "patches": ["Think step by step.", "Verify your answer."], "rationale": "helps reasoning", "expected_token_cost": 10, "expected_failure_fix": "multi-hop errors"}]'
        elif "merging" in content.lower():
            return '{"new_prompt": "Be helpful. Think step by step.", "imported_from_detailed": ["step by step"], "rationale": "merged"}'
        elif "reallocating" in content.lower():
            return '{"new_prompt": "Answer precisely. Verify facts.", "removed_text": ["Be careful"], "added_text": ["Verify facts."], "net_token_delta_estimate": -2, "rationale": "replaced generic with specific"}'
        else:
            return '{"new_prompt": "Optimized prompt.", "rationale": "general optimization"}'

    return FakeModelClient(responses=respond)


@pytest.fixture
def sample_candidates() -> list[PromptCandidate]:
    """A set of sample candidates for frontier tests."""
    return [
        PromptCandidate(
            candidate_id="c1",
            prompt="Answer directly.",
            token_count=10,
            score_mean=0.70,
            score_variance=0.02,
            cluster_coverage=0.8,
        ),
        PromptCandidate(
            candidate_id="c2",
            prompt="You are a helpful assistant. Think step by step before answering.",
            token_count=50,
            score_mean=0.80,
            score_variance=0.01,
            cluster_coverage=0.9,
        ),
        PromptCandidate(
            candidate_id="c3",
            prompt="A very long detailed prompt " * 20,
            token_count=200,
            score_mean=0.82,
            score_variance=0.03,
            cluster_coverage=0.95,
        ),
        PromptCandidate(
            candidate_id="c4",
            prompt="Short and precise.",
            token_count=15,
            score_mean=0.75,
            score_variance=0.005,
            cluster_coverage=0.85,
        ),
    ]


@pytest.fixture
def sample_examples() -> list[dict]:
    """Sample evaluation examples."""
    return [
        {"id": f"ex_{i}", "input_text": f"Question {i}?", "expected_output": f"answer_{i}"}
        for i in range(32)
    ]
