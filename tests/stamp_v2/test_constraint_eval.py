"""Tests for the constraint evaluator."""

from stamp_v2.data.schemas import Constraint, TaskExample
from stamp_v2.evaluators.constraint_eval import ConstraintEvaluator, check_constraint


class TestCheckConstraint:
    def test_contains_passes(self):
        passed, _ = check_constraint("I love apple pie.", Constraint(type="contains", value="apple"))
        assert passed

    def test_contains_case_insensitive(self):
        passed, _ = check_constraint("I love APPLE pie.", Constraint(type="contains", value="apple"))
        assert passed

    def test_contains_fails(self):
        passed, mode = check_constraint("I love pie.", Constraint(type="contains", value="apple"))
        assert not passed
        assert "missing_required_word:apple" == mode

    def test_forbidden_passes(self):
        passed, _ = check_constraint("I love apple.", Constraint(type="forbidden", value="banana"))
        assert passed

    def test_forbidden_fails(self):
        passed, mode = check_constraint(
            "I love banana.", Constraint(type="forbidden", value="banana")
        )
        assert not passed
        assert "forbidden_word_used:banana" == mode

    def test_max_words_passes(self):
        passed, _ = check_constraint("Hello world.", Constraint(type="max_words", value=10))
        assert passed

    def test_max_words_fails(self):
        text = " ".join(["word"] * 25)
        passed, mode = check_constraint(text, Constraint(type="max_words", value=20))
        assert not passed
        assert "too_verbose" in mode

    def test_exact_sentence_count_passes(self):
        passed, _ = check_constraint(
            "First sentence. Second sentence.",
            Constraint(type="exact_sentence_count", value=2),
        )
        assert passed

    def test_exact_sentence_count_fails(self):
        passed, mode = check_constraint(
            "Only one sentence.",
            Constraint(type="exact_sentence_count", value=2),
        )
        assert not passed
        assert "wrong_sentence_count" in mode

    def test_json_passes(self):
        passed, _ = check_constraint('{"key": "value"}', Constraint(type="json"))
        assert passed

    def test_json_fails(self):
        passed, mode = check_constraint("not json", Constraint(type="json"))
        assert not passed
        assert mode == "json_parse_error"

    def test_starts_with_passes(self):
        passed, _ = check_constraint(
            "The answer is 42.", Constraint(type="starts_with", value="The answer is")
        )
        assert passed

    def test_starts_with_fails(self):
        passed, mode = check_constraint(
            "Hello world.", Constraint(type="starts_with", value="The answer is")
        )
        assert not passed
        assert mode == "wrong_start"

    def test_ends_with_passes(self):
        passed, _ = check_constraint(
            "This is correct indeed.", Constraint(type="ends_with", value="indeed.")
        )
        assert passed

    def test_ends_with_fails(self):
        passed, mode = check_constraint(
            "This is wrong.", Constraint(type="ends_with", value="indeed.")
        )
        assert not passed
        assert mode == "wrong_end"


class TestConstraintEvaluator:
    def test_all_pass(self):
        evaluator = ConstraintEvaluator()
        example = TaskExample(
            id="ex1",
            input_text="test",
            constraints=[
                Constraint(type="contains", value="apple"),
                Constraint(type="max_words", value=10),
            ],
        )
        result = evaluator.evaluate(example, "I love apple pie.")
        assert result.score == 1.0
        assert result.passed
        assert result.failure_modes == []

    def test_partial_pass(self):
        evaluator = ConstraintEvaluator()
        example = TaskExample(
            id="ex2",
            input_text="test",
            constraints=[
                Constraint(type="contains", value="apple"),
                Constraint(type="contains", value="ocean"),
            ],
        )
        result = evaluator.evaluate(example, "I love apple pie.")
        assert result.score == 0.5
        assert not result.passed
        assert len(result.failure_modes) == 1

    def test_all_fail(self):
        evaluator = ConstraintEvaluator()
        example = TaskExample(
            id="ex3",
            input_text="test",
            constraints=[
                Constraint(type="contains", value="apple"),
                Constraint(type="contains", value="ocean"),
            ],
        )
        result = evaluator.evaluate(example, "I love banana.")
        assert result.score == 0.0
        assert not result.passed
        assert len(result.failure_modes) == 2

    def test_no_constraints(self):
        evaluator = ConstraintEvaluator()
        example = TaskExample(id="ex4", input_text="test", constraints=[])
        result = evaluator.evaluate(example, "Anything goes.")
        assert result.score == 1.0
        assert result.passed

    def test_deterministic(self):
        evaluator = ConstraintEvaluator()
        example = TaskExample(
            id="ex5",
            input_text="test",
            constraints=[
                Constraint(type="contains", value="apple"),
                Constraint(type="exact_sentence_count", value=2),
            ],
        )
        output = "I have an apple. It is red."
        r1 = evaluator.evaluate(example, output)
        r2 = evaluator.evaluate(example, output)
        assert r1.score == r2.score
        assert r1.failure_modes == r2.failure_modes
