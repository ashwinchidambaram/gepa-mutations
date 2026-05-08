"""Tests for heuristic failure clustering."""

from __future__ import annotations

import pytest

from card_stamp.routing.clusterer import ExecutionResult, FailureClusterer


@pytest.fixture
def clusterer():
    return FailureClusterer()


class TestFailureClustering:
    def test_no_failures_no_clusters(self, clusterer):
        """All passing results -> no clusters."""
        results = [
            ExecutionResult(example_id="e1", score=1.0, prediction="correct"),
            ExecutionResult(example_id="e2", score=1.0, prediction="correct"),
        ]
        clusters = clusterer.cluster(results)
        assert clusters == []

    def test_format_error_clustered(self, clusterer):
        """Format errors detected from feedback."""
        results = [
            ExecutionResult(
                example_id="e1", score=0.0, prediction="WRONG",
                feedback="not in allowed labels", valid_format=True,
            ),
            ExecutionResult(
                example_id="e2", score=0.0, prediction="bad",
                feedback="invalid label format error", valid_format=True,
            ),
        ]
        clusters = clusterer.cluster(results)
        assert len(clusters) >= 1
        format_clusters = [c for c in clusters if c.cluster_type == "format"]
        assert len(format_clusters) >= 1

    def test_schema_error_clustered(self, clusterer):
        """Invalid format detected."""
        results = [
            ExecutionResult(
                example_id="e1", score=0.0, prediction="not json",
                valid_format=False,
            ),
            ExecutionResult(
                example_id="e2", score=0.0, prediction="{broken",
                valid_format=False,
            ),
        ]
        clusters = clusterer.cluster(results)
        schema_clusters = [c for c in clusters if c.cluster_type == "schema"]
        assert len(schema_clusters) == 1
        assert len(schema_clusters[0].example_ids) == 2

    def test_reasoning_error_clustered(self, clusterer):
        """Reasoning keywords in feedback."""
        results = [
            ExecutionResult(
                example_id="e1", score=0.0, prediction="wrong",
                feedback="missing bridge entity in multi-hop reasoning",
            ),
        ]
        clusters = clusterer.cluster(results)
        reasoning_clusters = [c for c in clusters if c.cluster_type == "reasoning"]
        assert len(reasoning_clusters) == 1

    def test_hallucination_clustered(self, clusterer):
        """Hallucination keywords in feedback."""
        results = [
            ExecutionResult(
                example_id="e1", score=0.0, prediction="made up fact",
                feedback="answer unsupported by evidence, hallucination detected",
            ),
        ]
        clusters = clusterer.cluster(results)
        hallu_clusters = [c for c in clusters if c.cluster_type == "hallucination"]
        assert len(hallu_clusters) == 1

    def test_mixed_failures_multiple_clusters(self, clusterer):
        """Mix of failure types produces multiple clusters."""
        results = [
            ExecutionResult(example_id="e1", score=0.0, valid_format=False, prediction="x"),
            ExecutionResult(example_id="e2", score=0.0, feedback="not in allowed labels", prediction="y"),
            ExecutionResult(example_id="e3", score=0.0, feedback="missing bridge entity", prediction="z"),
            ExecutionResult(example_id="e4", score=1.0, prediction="correct"),  # passing, ignored
        ]
        clusters = clusterer.cluster(results)
        assert len(clusters) >= 2  # schema, format, and/or reasoning

    def test_severity_calculation(self, clusterer):
        """Severity should reflect fraction of failures in cluster."""
        results = [
            ExecutionResult(example_id=f"e{i}", score=0.0, valid_format=False, prediction="x")
            for i in range(5)
        ] + [
            ExecutionResult(example_id="e5", score=0.0, feedback="not in allowed labels", prediction="y"),
        ]
        clusters = clusterer.cluster(results)
        # Schema cluster has 5/6 = 0.833 severity
        schema_clusters = [c for c in clusters if c.cluster_type == "schema"]
        assert len(schema_clusters) == 1
        assert schema_clusters[0].estimated_severity == pytest.approx(5 / 6, abs=0.01)

    def test_clusters_sorted_by_severity(self, clusterer):
        """Clusters should be sorted by severity (most impactful first)."""
        results = [
            ExecutionResult(example_id="e1", score=0.0, feedback="not in allowed labels", prediction="x"),
            ExecutionResult(example_id="e2", score=0.0, valid_format=False, prediction="y"),
            ExecutionResult(example_id="e3", score=0.0, valid_format=False, prediction="z"),
            ExecutionResult(example_id="e4", score=0.0, valid_format=False, prediction="w"),
        ]
        clusters = clusterer.cluster(results)
        if len(clusters) >= 2:
            assert clusters[0].estimated_severity >= clusters[1].estimated_severity
