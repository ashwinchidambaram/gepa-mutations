"""Tests for failure clustering."""

from stamp_v2.data.schemas import EvalResult
from stamp_v2.optimization.failure_clustering import (
    cluster_failures,
    map_failure_mode_to_cluster,
)


class TestMapFailureMode:
    def test_missing_word(self):
        assert map_failure_mode_to_cluster("missing_required_word:apple") == "constraint_following"

    def test_forbidden_word(self):
        assert map_failure_mode_to_cluster("forbidden_word_used:banana") == "constraint_following"

    def test_sentence_count(self):
        assert map_failure_mode_to_cluster("wrong_sentence_count:3!=2") == "constraint_following"

    def test_json_error(self):
        assert map_failure_mode_to_cluster("json_parse_error") == "formatting"

    def test_verbose(self):
        assert map_failure_mode_to_cluster("too_verbose:25>20") == "verbosity_control"

    def test_wrong_start(self):
        assert map_failure_mode_to_cluster("wrong_start") == "formatting"

    def test_unknown(self):
        assert map_failure_mode_to_cluster("some_random_error") == "other"


class TestClusterFailures:
    def test_groups_by_cluster(self, sample_eval_results):
        clusters = cluster_failures(sample_eval_results)
        assert "constraint_following" in clusters
        assert "formatting" in clusters

    def test_counts_correctly(self):
        results = [
            EvalResult(
                example_id="1", score=0.0, passed=False, feedback="",
                failure_modes=["missing_required_word:x", "forbidden_word_used:y"],
            ),
            EvalResult(
                example_id="2", score=0.5, passed=False, feedback="",
                failure_modes=["json_parse_error"],
            ),
        ]
        clusters = cluster_failures(results)
        assert clusters["constraint_following"] == 2
        assert clusters["formatting"] == 1

    def test_empty_results(self):
        clusters = cluster_failures([])
        assert clusters == {}

    def test_no_failures(self):
        results = [
            EvalResult(example_id="1", score=1.0, passed=True, feedback="OK", failure_modes=[]),
        ]
        clusters = cluster_failures(results)
        assert clusters == {}
