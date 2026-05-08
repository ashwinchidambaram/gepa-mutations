"""Heuristic failure clustering."""

from __future__ import annotations

import re
import uuid
from typing import Literal

from pydantic import BaseModel, Field


ClusterType = Literal[
    "format",
    "label_normalization",
    "reasoning",
    "evidence",
    "retrieval",
    "arithmetic",
    "schema",
    "hallucination",
    "metric_mismatch",
    "variance",
    "unknown",
]


class FailureCluster(BaseModel):
    """A cluster of related failures."""

    cluster_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    cluster_type: ClusterType = "unknown"
    example_ids: list[str] = Field(default_factory=list)
    failure_summary: str = ""
    observed_patterns: list[str] = Field(default_factory=list)
    representative_traces: list[str] = Field(default_factory=list)
    estimated_severity: float = 0.0
    recurrence_count: int = 1


class ExecutionResult(BaseModel):
    """Result from evaluating one example."""

    candidate_id: str = ""
    example_id: str = ""
    prediction: str = ""
    gold: str | None = None
    score: float = 0.0
    loss: float = 0.0
    valid_format: bool = True
    prompt_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float | None = None
    trace: str | None = None
    error_type: str | None = None
    feedback: str = ""
    metadata: dict = Field(default_factory=dict)


class FailureClusterer:
    """Heuristic failure clustering (V1: rule-based, no LLM)."""

    # Patterns for detecting cluster types
    _JSON_ERROR_PATTERNS = [
        re.compile(r"invalid json", re.IGNORECASE),
        re.compile(r"malformed", re.IGNORECASE),
        re.compile(r"parse error", re.IGNORECASE),
    ]
    _FORMAT_KEYWORDS = ["not in allowed", "invalid label", "format error", "wrong format"]
    _NORMALIZATION_KEYWORDS = ["casing", "underscore", "normalization", "case mismatch"]
    _REASONING_KEYWORDS = ["bridge entity", "multi-hop", "reasoning", "decomposition"]
    _EVIDENCE_KEYWORDS = ["evidence", "unsupported", "hallucin"]

    def cluster(self, results: list[ExecutionResult]) -> list[FailureCluster]:
        """Cluster failed results into failure categories."""
        # Filter to failures only
        failures = [r for r in results if r.score < 1.0]

        if not failures:
            return []

        # Assign each failure to a cluster type
        type_groups: dict[ClusterType, list[ExecutionResult]] = {}

        for result in failures:
            cluster_type = self._classify_failure(result)
            type_groups.setdefault(cluster_type, []).append(result)

        # Build FailureCluster objects
        clusters = []
        for cluster_type, group in type_groups.items():
            cluster = FailureCluster(
                cluster_type=cluster_type,
                example_ids=[r.example_id for r in group],
                failure_summary=self._summarize(cluster_type, group),
                observed_patterns=self._extract_patterns(group),
                representative_traces=[
                    r.trace or r.prediction for r in group[:3]
                ],
                estimated_severity=len(group) / max(len(failures), 1),
                recurrence_count=len(group),
            )
            clusters.append(cluster)

        # Sort by severity (most impactful first)
        clusters.sort(key=lambda c: c.estimated_severity, reverse=True)
        return clusters

    def _classify_failure(self, result: ExecutionResult) -> ClusterType:
        """Classify a single failure into a cluster type."""
        feedback_lower = (result.feedback or "").lower()
        prediction_lower = (result.prediction or "").lower()
        error_type = (result.error_type or "").lower()

        # Schema errors (invalid JSON, malformed output)
        if not result.valid_format:
            return "schema"
        for pat in self._JSON_ERROR_PATTERNS:
            if pat.search(feedback_lower) or pat.search(prediction_lower):
                return "schema"

        # Format errors (wrong label set, etc.)
        if any(kw in feedback_lower for kw in self._FORMAT_KEYWORDS):
            return "format"

        # Label normalization (casing, underscore issues)
        if any(kw in feedback_lower for kw in self._NORMALIZATION_KEYWORDS):
            return "label_normalization"

        # Evidence/hallucination
        if any(kw in feedback_lower for kw in self._EVIDENCE_KEYWORDS):
            return "hallucination"

        # Reasoning failures
        if any(kw in feedback_lower for kw in self._REASONING_KEYWORDS):
            return "reasoning"

        # Check error_type field
        if "format" in error_type:
            return "format"
        if "schema" in error_type:
            return "schema"

        # Default: if score > 0 but < 1, likely partial reasoning failure
        if result.score > 0:
            return "reasoning"

        return "unknown"

    def _summarize(self, cluster_type: ClusterType, group: list[ExecutionResult]) -> str:
        """Generate a brief summary for the cluster."""
        count = len(group)
        avg_score = sum(r.score for r in group) / max(count, 1)
        return f"{cluster_type}: {count} failures, avg_score={avg_score:.3f}"

    def _extract_patterns(self, group: list[ExecutionResult]) -> list[str]:
        """Extract common patterns from failure group."""
        patterns = []
        feedbacks = [r.feedback for r in group if r.feedback]
        if feedbacks:
            # Find most common feedback snippets
            from collections import Counter
            words = []
            for fb in feedbacks[:10]:
                words.extend(fb.lower().split()[:5])
            common = Counter(words).most_common(3)
            patterns = [w for w, _ in common]
        return patterns
