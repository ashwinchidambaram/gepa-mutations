"""Shared fixtures for STAMP-V2 tests."""

from __future__ import annotations

import pytest

from stamp_v2.data.schemas import Constraint, EvalResult, TaskExample
from stamp_v2.optimization.patch import Patch
from stamp_v2.optimization.patch_bundle import PatchBundle
from stamp_v2.optimization.prompt_candidate import PromptCandidate


@pytest.fixture
def sample_examples() -> list[TaskExample]:
    """Generate sample task examples for testing."""
    return [
        TaskExample(
            id="test_001",
            input_text="Write exactly two sentences. Include the word apple.",
            constraints=[
                Constraint(type="exact_sentence_count", value=2),
                Constraint(type="contains", value="apple"),
            ],
        ),
        TaskExample(
            id="test_002",
            input_text="Write one sentence. Do not use the word banana. Start with 'The answer is'",
            constraints=[
                Constraint(type="exact_sentence_count", value=1),
                Constraint(type="forbidden", value="banana"),
                Constraint(type="starts_with", value="The answer is"),
            ],
        ),
        TaskExample(
            id="test_003",
            input_text="Use at most 20 words. Include the word ocean.",
            constraints=[
                Constraint(type="max_words", value=20),
                Constraint(type="contains", value="ocean"),
            ],
        ),
    ]


@pytest.fixture
def sample_eval_results() -> list[EvalResult]:
    """Sample evaluation results with failures."""
    return [
        EvalResult(
            example_id="test_001",
            score=0.5,
            passed=False,
            feedback="missing_required_word:apple",
            failure_modes=["missing_required_word:apple"],
        ),
        EvalResult(
            example_id="test_002",
            score=0.33,
            passed=False,
            feedback="wrong_sentence_count:2!=1; wrong_start",
            failure_modes=["wrong_sentence_count:2!=1", "wrong_start"],
        ),
        EvalResult(
            example_id="test_003",
            score=1.0,
            passed=True,
            feedback="All constraints satisfied.",
            failure_modes=[],
        ),
    ]


@pytest.fixture
def sample_bundle() -> PatchBundle:
    """Sample patch bundle."""
    return PatchBundle(
        id="bundle_test_001",
        name="constraint_checking_bundle",
        failure_cluster="constraint_following",
        patches=[
            Patch(
                id="patch_test_001",
                text="Before finalizing, check every explicit requirement.",
                failure_mode="missing_required_word",
                scope="general",
                style="natural",
                estimated_token_cost=8,
            ),
            Patch(
                id="patch_test_002",
                text="Output only the requested answer.",
                failure_mode="too_verbose",
                scope="formatting",
                style="terse",
                estimated_token_cost=5,
            ),
        ],
        rationale="Model is missing constraints and adding extra content.",
        style="natural",
        estimated_token_cost=13,
    )


@pytest.fixture
def seed_candidate() -> PromptCandidate:
    """Seed prompt candidate."""
    candidate = PromptCandidate(
        id="seed",
        base_rules=["Answer accurately.", "Follow all explicit constraints."],
    )
    candidate.compute_token_count()
    return candidate


class MockModelClient:
    """Mock model client for testing without Ollama."""

    def __init__(self, responses: list[str] | None = None):
        self._responses = responses or ["This is a mock response."]
        self._call_count = 0

    def generate(self, prompt: str, **kwargs) -> str:
        response = self._responses[self._call_count % len(self._responses)]
        self._call_count += 1
        return response

    def generate_chat(self, messages: list[dict[str, str]], **kwargs) -> str:
        response = self._responses[self._call_count % len(self._responses)]
        self._call_count += 1
        return response

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)
