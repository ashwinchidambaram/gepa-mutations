"""LLM reflector for generating mutations (compress, expand, merge, reallocate)."""

from __future__ import annotations

import logging
from typing import Any, TYPE_CHECKING

from card_stamp.reflection.parsers import parse_json_response

if TYPE_CHECKING:
    from card_stamp.models.base import BaseModelClient
    from card_stamp.routing.clusterer import FailureCluster

logger = logging.getLogger(__name__)


# Prompt templates (from spec section 12)
COMPRESSION_PROMPT = """You are compressing a prompt while preserving task behavior.

Remove:
- generic encouragement
- duplicated rules
- vague reasoning advice
- instructions not connected to observed failures

Preserve:
- output format constraints
- label definitions
- high-density rules
- instructions tied to recurring failure clusters
- examples that have proven validation lift

Current prompt:
{base_prompt}

Failure cluster being addressed: {cluster_type}
Failure summary: {failure_summary}
Target budget: approximately {target_budget} tokens

Return JSON:
{{
  "new_prompt": "...",
  "removed_sections": ["..."],
  "preserved_sections": ["..."],
  "rationale": "..."
}}"""

BUNDLE_PROPOSAL_PROMPT = """You are proposing sparse instruction bundles for prompt optimization.

A bundle is a group of 2-4 related instructions that target exactly one failure cluster.

Do not rewrite the full prompt.
Do not add generic advice.
Do not add examples unless they are likely to fix this specific failure cluster.
Prefer compact, high-density instructions.

Current prompt:
{base_prompt}

Failure cluster: {cluster_type}
Failure summary: {failure_summary}
Representative failures:
{representative_traces}

Return 2-3 candidate bundles as JSON:
[
  {{
    "bundle_name": "...",
    "failure_cluster": "...",
    "patches": ["...", "..."],
    "rationale": "...",
    "expected_token_cost": 0,
    "expected_failure_fix": "..."
  }}
]"""

MERGE_PROMPT = """You are merging two complementary prompts for a task.

Use the concise candidate as the base. Import only the instructions from the detailed candidate that explain its unique validation wins. Do not import generic caveats or duplicate rules.

Concise prompt:
{concise_prompt}

Detailed prompt:
{detailed_prompt}

Failure cluster to address: {cluster_type}
Failure summary: {failure_summary}

Return JSON:
{{
  "new_prompt": "...",
  "imported_from_detailed": ["..."],
  "rationale": "..."
}}"""

REALLOCATE_PROMPT = """You are reallocating prompt tokens.

Goal:
Remove low-value text and replace it with targeted instructions that fix the specified failure cluster.

Constraints:
- Keep total token count similar or lower if possible.
- Do not add generic rules.
- Do not remove protected schema or label instructions.
- Make the added instruction more specific than the removed instruction.

Current prompt:
{base_prompt}

Failure cluster: {cluster_type}
Failure summary: {failure_summary}
Representative failures:
{representative_traces}

Return JSON:
{{
  "new_prompt": "...",
  "removed_text": ["..."],
  "added_text": ["..."],
  "net_token_delta_estimate": 0,
  "rationale": "..."
}}"""


class Reflector:
    """LLM reflector for generating prompt mutations.

    Uses the reflector model client to generate mutations,
    then parses JSON responses with fallback strategies.
    """

    def __init__(self, model: "BaseModelClient"):
        self.model = model

    def compress(
        self,
        base_prompt: str,
        cluster: "FailureCluster",
        target_budget: int = 64,
    ) -> dict[str, Any] | None:
        """Generate a compressed variant of the prompt."""
        prompt = COMPRESSION_PROMPT.format(
            base_prompt=base_prompt,
            cluster_type=cluster.cluster_type,
            failure_summary=cluster.failure_summary,
            target_budget=target_budget,
        )
        return self._call_and_parse(prompt)

    def propose_bundles(
        self,
        base_prompt: str,
        cluster: "FailureCluster",
    ) -> list[dict[str, Any]]:
        """Propose 2-3 instruction bundles for a failure cluster."""
        traces = "\n".join(
            f"- {t[:200]}" for t in cluster.representative_traces[:3]
        )
        prompt = BUNDLE_PROPOSAL_PROMPT.format(
            base_prompt=base_prompt,
            cluster_type=cluster.cluster_type,
            failure_summary=cluster.failure_summary,
            representative_traces=traces or "(no traces)",
        )
        result = self._call_and_parse(prompt)
        if isinstance(result, list):
            return result
        return []

    def merge(
        self,
        concise_prompt: str,
        detailed_prompt: str,
        cluster: "FailureCluster",
    ) -> dict[str, Any] | None:
        """Merge two complementary prompts."""
        prompt = MERGE_PROMPT.format(
            concise_prompt=concise_prompt,
            detailed_prompt=detailed_prompt,
            cluster_type=cluster.cluster_type,
            failure_summary=cluster.failure_summary,
        )
        return self._call_and_parse(prompt)

    def reallocate(
        self,
        base_prompt: str,
        cluster: "FailureCluster",
    ) -> dict[str, Any] | None:
        """Reallocate tokens: remove low-value, add targeted guidance."""
        traces = "\n".join(
            f"- {t[:200]}" for t in cluster.representative_traces[:3]
        )
        prompt = REALLOCATE_PROMPT.format(
            base_prompt=base_prompt,
            cluster_type=cluster.cluster_type,
            failure_summary=cluster.failure_summary,
            representative_traces=traces or "(no traces)",
        )
        return self._call_and_parse(prompt)

    def _call_and_parse(self, prompt: str) -> dict[str, Any] | list[dict[str, Any]] | None:
        """Call model and parse JSON response with fallbacks."""
        messages = [{"role": "user", "content": prompt}]

        try:
            response = self.model.complete(messages)
            text = response.text
        except Exception as e:
            logger.warning("Reflector call failed: %s", e)
            return None

        if not text:
            return None

        result = parse_json_response(text)
        if result is None:
            logger.warning("Failed to parse reflector response (len=%d)", len(text))
            # One retry with repair prompt
            retry_messages = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": text},
                {"role": "user", "content": "Your response was not valid JSON. Please return ONLY the JSON object/array with no extra text."},
            ]
            try:
                retry_response = self.model.complete(retry_messages)
                result = parse_json_response(retry_response.text)
            except Exception:
                pass

        return result
