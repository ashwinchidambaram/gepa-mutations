"""Integration test for the STAMP-V2 optimizer with mock LMs."""

import json

from stamp_v2.config import StampConfig
from stamp_v2.data.schemas import BenchmarkSplit
from stamp_v2.data.splits import split_benchmark
from stamp_v2.data.synthetic_constraints import generate_synthetic_benchmark
from stamp_v2.evaluators.constraint_eval import ConstraintEvaluator
from stamp_v2.optimization.stamp_optimizer import STAMPV2Optimizer

from tests.stamp_v2.conftest import MockModelClient


def _make_mock_reflector_response() -> str:
    """Create a canned reflector response."""
    bundles = [
        {
            "bundle_name": "constraint_checking",
            "failure_cluster": "constraint_following",
            "style": "natural",
            "rationale": "Model misses explicit constraints.",
            "patches": [
                {
                    "patch": "Before finalizing, verify all explicit constraints are met.",
                    "failure_mode": "missing_required_word",
                    "scope": "general",
                    "style": "natural",
                    "estimated_token_cost": 9,
                    "risk": "low",
                },
                {
                    "patch": "Check required words, forbidden words, and format rules.",
                    "failure_mode": "constraint_following",
                    "scope": "general",
                    "style": "structured",
                    "estimated_token_cost": 10,
                    "risk": "low",
                },
            ],
        },
        {
            "bundle_name": "format_control",
            "failure_cluster": "formatting",
            "style": "terse",
            "rationale": "Model produces wrong format.",
            "patches": [
                {
                    "patch": "Follow the exact output format requested.",
                    "failure_mode": "wrong_start",
                    "scope": "formatting",
                    "style": "terse",
                    "estimated_token_cost": 7,
                    "risk": "low",
                },
            ],
        },
    ]
    return json.dumps(bundles)


class TestOptimizerIntegration:
    def test_runs_to_completion(self, tmp_path):
        """Optimizer completes within budget with mock models."""
        config = StampConfig(
            rollout_budget_candidate_evals=15,  # Small budget for test speed
            max_candidate_evals_per_round=3,
            diagnostic_batch_size=8,
            validation_batch_size=16,
            random_seed=42,
        )

        # Generate small benchmark
        examples = generate_synthetic_benchmark(n=50, seed=42)
        split = split_benchmark(
            examples,
            diagnostic_size=config.diagnostic_batch_size,
            validation_size=config.validation_batch_size,
            seed=42,
        )

        # Task model: returns something that partially satisfies constraints
        task_responses = [
            "The ocean is beautiful. I love apple pie.",
            "The answer is clear. The forest is green.",
            "In summary, the mountain is tall.",
            '{"result": "hello"}',
        ]
        task_model = MockModelClient(responses=task_responses)

        # Reflector: returns canned bundle proposals
        reflector_model = MockModelClient(responses=[_make_mock_reflector_response()])

        evaluator = ConstraintEvaluator()

        optimizer = STAMPV2Optimizer(
            task_model=task_model,
            reflector_model=reflector_model,
            evaluator=evaluator,
            config=config,
            output_dir=tmp_path,
        )

        result = optimizer.optimize(split)

        # Basic assertions
        assert result.rounds_completed >= 1
        assert result.total_candidate_evals <= config.rollout_budget_candidate_evals
        assert result.total_candidate_evals > 0
        assert len(result.frontier) >= 1
        assert result.best_raw is not None
        assert result.best_raw.score_mean is not None

    def test_budget_respected(self, tmp_path):
        """Optimizer never exceeds candidate eval budget."""
        config = StampConfig(
            rollout_budget_candidate_evals=5,
            max_candidate_evals_per_round=2,
            diagnostic_batch_size=4,
            validation_batch_size=8,
            random_seed=123,
        )

        examples = generate_synthetic_benchmark(n=30, seed=123)
        split = split_benchmark(examples, diagnostic_size=4, validation_size=8, seed=123)

        task_model = MockModelClient(responses=["A short answer with apple."])
        reflector_model = MockModelClient(responses=[_make_mock_reflector_response()])
        evaluator = ConstraintEvaluator()

        optimizer = STAMPV2Optimizer(
            task_model=task_model,
            reflector_model=reflector_model,
            evaluator=evaluator,
            config=config,
            output_dir=tmp_path,
        )

        result = optimizer.optimize(split)
        assert result.total_candidate_evals <= config.rollout_budget_candidate_evals

    def test_output_files_created(self, tmp_path):
        """Optimizer creates expected output files."""
        config = StampConfig(
            rollout_budget_candidate_evals=8,
            max_candidate_evals_per_round=3,
            diagnostic_batch_size=4,
            validation_batch_size=8,
            random_seed=42,
        )

        examples = generate_synthetic_benchmark(n=30, seed=42)
        split = split_benchmark(examples, diagnostic_size=4, validation_size=8, seed=42)

        task_model = MockModelClient(responses=["Ocean apple pie. Tastes great."])
        reflector_model = MockModelClient(responses=[_make_mock_reflector_response()])
        evaluator = ConstraintEvaluator()

        optimizer = STAMPV2Optimizer(
            task_model=task_model,
            reflector_model=reflector_model,
            evaluator=evaluator,
            config=config,
            output_dir=tmp_path,
        )

        optimizer.optimize(split)

        # Check JSONL files were created
        assert (tmp_path / "rounds.jsonl").exists()
        assert (tmp_path / "candidates.jsonl").exists()
        assert (tmp_path / "bundles.jsonl").exists()
