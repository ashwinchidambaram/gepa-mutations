"""Tests for two-tier evaluation: diagnostic screening + validation."""

from __future__ import annotations

import pytest

from card_stamp.config import CardStampConfig
from card_stamp.evaluation.executor import BatchExecutor
from card_stamp.evaluation.two_tier import TwoTierEvaluator
from card_stamp.models.fake import FakeModelClient
from card_stamp.optimization.candidate import PromptCandidate
from card_stamp.routing.clusterer import ExecutionResult


@pytest.fixture
def config():
    return CardStampConfig(
        parallel_workers=1,
        diagnostic_batch_size=4,
        validation_batch_size=8,
        min_delta_score=0.005,
        min_examples_improved=1,
        max_examples_regressed=4,
    )


@pytest.fixture
def examples():
    return [
        {"id": f"ex_{i}", "input_text": f"Q{i}", "expected_output": "yes"}
        for i in range(8)
    ]


def _make_scorer(fixed_score: float):
    """Create a scorer that returns a fixed score."""
    def scorer(input_text, prediction, gold):
        return fixed_score, f"score={fixed_score}"
    return scorer


class TestDiagnosticScreening:
    def test_better_candidate_promoted(self, config, examples):
        """Candidate that scores higher than base should be promoted."""
        # Base model returns "no" (score 0), child model returns "yes" (score 1)
        base_model = FakeModelClient(responses="no")
        child_model = FakeModelClient(responses="yes")

        def scorer(input_text, prediction, gold):
            return (1.0 if prediction.strip().lower() == gold.strip().lower() else 0.0, "")

        base_executor = BatchExecutor(base_model, scorer, config)
        two_tier = TwoTierEvaluator(base_executor, config)

        base = PromptCandidate(candidate_id="base", prompt="base prompt", token_count=10)
        child = PromptCandidate(candidate_id="child", prompt="better prompt", token_count=15)

        # Evaluate base first to get base_results
        diag = examples[:4]
        base_results = base_executor.evaluate(base, diag)

        # Now screen with child model executor
        child_executor = BatchExecutor(child_model, scorer, config)
        child_two_tier = TwoTierEvaluator(child_executor, config)

        promoted = child_two_tier.screen([child], diag, base, base_results)
        assert len(promoted) == 1
        assert promoted[0].candidate_id == "child"

    def test_worse_candidate_rejected(self, config, examples):
        """Candidate that scores worse than base should be rejected."""
        model = FakeModelClient(responses="wrong")

        def scorer(input_text, prediction, gold):
            return (0.0, "wrong")

        executor = BatchExecutor(model, scorer, config)
        two_tier = TwoTierEvaluator(executor, config)

        base = PromptCandidate(candidate_id="base", prompt="base", token_count=10)
        child = PromptCandidate(candidate_id="child", prompt="worse", token_count=10)

        # Give base a good score via base_results
        base_results = [
            ExecutionResult(example_id=f"ex_{i}", score=0.8, candidate_id="base")
            for i in range(4)
        ]

        promoted = two_tier.screen([child], examples[:4], base, base_results)
        assert len(promoted) == 0

    def test_empty_candidates_returns_empty(self, config, examples):
        """Empty candidate list returns empty."""
        model = FakeModelClient(responses="x")
        executor = BatchExecutor(model, _make_scorer(0.5), config)
        two_tier = TwoTierEvaluator(executor, config)
        base = PromptCandidate(candidate_id="base", prompt="base", token_count=10)

        promoted = two_tier.screen([], examples[:4], base)
        assert promoted == []


class TestValidation:
    def test_validation_computes_stats(self, config, examples):
        """Validation should compute score_mean and score_variance."""
        model = FakeModelClient(responses="yes")

        def scorer(input_text, prediction, gold):
            # Vary scores slightly
            return (0.8, "ok")

        executor = BatchExecutor(model, scorer, config)
        two_tier = TwoTierEvaluator(executor, config)

        candidate = PromptCandidate(candidate_id="c1", prompt="test", token_count=10)
        validated = two_tier.validate([candidate], examples[:8])

        assert len(validated) == 1
        assert validated[0].score_mean == 0.8
        assert validated[0].score_variance == 0.0  # All same score
        assert validated[0].cluster_coverage == 1.0  # All > 0

    def test_validation_empty_returns_empty(self, config, examples):
        """Empty candidates returns empty."""
        model = FakeModelClient(responses="x")
        executor = BatchExecutor(model, _make_scorer(0.5), config)
        two_tier = TwoTierEvaluator(executor, config)

        validated = two_tier.validate([], examples)
        assert validated == []
