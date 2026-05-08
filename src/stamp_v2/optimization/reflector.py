"""Reflection model interface for proposing patch bundles."""

from __future__ import annotations

import json
import logging
import re
import uuid
from pathlib import Path

from stamp_v2.data.schemas import EvalResult, TaskExample
from stamp_v2.models.base import ModelClient
from stamp_v2.models.tokenizer import approximate_token_count
from stamp_v2.optimization.patch import Patch
from stamp_v2.optimization.patch_bundle import PatchBundle, is_duplicate_bundle

logger = logging.getLogger(__name__)

# Load reflection prompt template
_PROMPT_DIR = Path(__file__).parent.parent / "prompts"


def _load_reflection_prompt() -> str:
    """Load the reflection bundle prompt template."""
    path = _PROMPT_DIR / "reflection_bundle_prompt.txt"
    if path.exists():
        return path.read_text()
    # Fallback inline prompt
    return _FALLBACK_REFLECTION_PROMPT


_FALLBACK_REFLECTION_PROMPT = """You are optimizing a prompt by proposing instruction bundles.

You will receive:
1. The current prompt
2. A batch of task examples
3. The model outputs
4. Evaluator feedback
5. Failure clusters

Your job is not to rewrite the full prompt.

Propose small instruction bundles that target recurring failure clusters.

Important:
- A bundle may contain multiple related instructions.
- The instructions should work together.
- Do not assume each instruction is useful independently.
- Prefer bundles that address a clear failure cluster.
- Avoid repeating existing instructions.
- Include different styles when useful: terse, natural, structured, or exemplar-based.
- Do not over-compress. Natural instructions are allowed if they are likely to activate better behavior.
- Return valid JSON only.

Return 2 to 3 bundles.

Each bundle must use this schema:

[
  {
    "bundle_name": "...",
    "failure_cluster": "...",
    "style": "terse | natural | structured | exemplar",
    "rationale": "...",
    "patches": [
      {
        "patch": "...",
        "failure_mode": "...",
        "scope": "general | task_specific | formatting | reasoning | retrieval | safety",
        "style": "terse | natural | structured | exemplar",
        "estimated_token_cost": integer,
        "risk": "low | medium | high"
      }
    ]
  }
]

Keep each bundle reasonably compact.
Do not include more than 4 patches per bundle.

CRITICAL: Return ONLY the JSON array. No explanation, no markdown, no code blocks. Just the raw JSON array starting with [ and ending with ]."""


def _strip_think_blocks(text: str) -> str:
    """Strip <think>...</think> blocks from Qwen3 model output."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _repair_truncated_json(text: str) -> str:
    """Attempt to repair JSON truncated by max_tokens.

    Strategy: find valid complete objects within a truncated array.
    """
    # Find the last complete object (ends with })
    last_brace = text.rfind("}")
    if last_brace == -1:
        return text

    # Try progressively shorter substrings ending at closing braces
    candidate = text[: last_brace + 1]

    # Close any open array bracket
    if not candidate.rstrip().endswith("]"):
        candidate = candidate.rstrip().rstrip(",") + "\n]"

    return candidate


def _extract_json_array(text: str) -> list[dict]:
    """Extract JSON array from potentially messy LLM output."""
    # Strip think blocks first (Qwen3 wraps reasoning in <think> tags)
    text = _strip_think_blocks(text)

    # Try direct parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass

    # Try extracting array from text (greedy match for outermost brackets)
    match = re.search(r"\[\s*\{.*\}\s*\]", text, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    # Try extracting from code block
    code_match = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, flags=re.DOTALL)
    if code_match:
        try:
            return json.loads(code_match.group(1))
        except json.JSONDecodeError:
            pass

    # Try repairing truncated JSON (common with max_tokens cutoff)
    if text.lstrip().startswith("["):
        repaired = _repair_truncated_json(text)
        try:
            parsed = json.loads(repaired)
            if isinstance(parsed, list):
                logger.info(f"Recovered {len(parsed)} bundles from truncated JSON")
                return parsed
        except json.JSONDecodeError:
            pass

    # Find any complete JSON objects with bundle_name and try to assemble array
    objects = []
    for obj_match in re.finditer(r"\{[^{}]*\"bundle_name\"[^{}]*\"patches\"\s*:\s*\[.*?\]\s*\}", text, flags=re.DOTALL):
        try:
            obj = json.loads(obj_match.group(0))
            objects.append(obj)
        except json.JSONDecodeError:
            continue
    if objects:
        logger.info(f"Extracted {len(objects)} bundle objects via regex fallback")
        return objects

    raise ValueError(f"Could not extract JSON array from reflection output (len={len(text)})")


def _validate_bundle_dict(d: dict) -> bool:
    """Validate that a dict has the required bundle schema."""
    required = ["bundle_name", "failure_cluster", "style", "rationale", "patches"]
    for key in required:
        if key not in d:
            return False

    if not isinstance(d["patches"], list):
        return False
    if len(d["patches"]) == 0:
        return False
    if len(d["patches"]) > 4:
        return False

    return True


def _parse_bundle(raw: dict, bundle_idx: int) -> PatchBundle | None:
    """Parse a raw dict into a PatchBundle, or None if invalid."""
    if not _validate_bundle_dict(raw):
        return None

    patches = []
    for i, p in enumerate(raw["patches"]):
        if not isinstance(p, dict) or "patch" not in p:
            continue
        patches.append(
            Patch(
                id=f"patch_{bundle_idx}_{i}_{uuid.uuid4().hex[:6]}",
                text=p["patch"],
                failure_mode=p.get("failure_mode", "unknown"),
                scope=p.get("scope", "general"),
                style=p.get("style", "natural"),
                rationale=raw.get("rationale", ""),
                estimated_token_cost=p.get("estimated_token_cost", 0),
                risk=p.get("risk", "low"),
            )
        )

    if not patches:
        return None

    bundle = PatchBundle(
        id=f"bundle_{uuid.uuid4().hex[:8]}",
        name=raw["bundle_name"],
        failure_cluster=raw["failure_cluster"],
        patches=patches,
        rationale=raw["rationale"],
        style=raw["style"],
        estimated_token_cost=sum(p.estimated_token_cost for p in patches),
    )

    # Compute actual token cost from rendered text
    bundle.observed_token_cost = approximate_token_count(bundle.render())

    return bundle


class Reflector:
    """Proposes patch bundles by analyzing failures with a reflection model."""

    def __init__(self, model_client: ModelClient):
        self._model = model_client
        self._prompt_template = _load_reflection_prompt()

    def propose_bundles(
        self,
        current_prompt: str,
        failure_clusters: dict[str, int],
        examples: list[TaskExample],
        eval_results: list[EvalResult],
        existing_bundles: list[PatchBundle] | None = None,
        max_bundles: int = 3,
    ) -> list[PatchBundle]:
        """Ask reflection model to propose patch bundles.

        Args:
            current_prompt: The current system prompt text.
            failure_clusters: Cluster name -> count mapping.
            examples: Task examples that were evaluated.
            eval_results: Per-example evaluation results.
            existing_bundles: Previously proposed bundles (for dedup).
            max_bundles: Maximum bundles to request.

        Returns:
            List of parsed PatchBundle objects (may be fewer than max_bundles).
        """
        # Build reflection input
        reflection_input = self._build_input(
            current_prompt, failure_clusters, examples, eval_results
        )

        # Call reflection model with higher max_tokens to avoid truncation
        messages = [
            {"role": "system", "content": self._prompt_template},
            {"role": "user", "content": reflection_input},
        ]

        # Try up to 2 attempts (retry on parse failure with lower temperature)
        raw_bundles = None
        for attempt in range(2):
            temp = 0.7 if attempt == 0 else 0.3
            try:
                response = self._model.generate_chat(
                    messages, max_tokens=2048, temperature=temp
                )
            except Exception as e:
                logger.error(f"Reflection model call failed: {e}")
                return []

            # Parse response
            try:
                raw_bundles = _extract_json_array(response)
                break
            except ValueError as e:
                if attempt == 0:
                    logger.info(f"Parse failed (attempt 1), retrying with lower temp: {e}")
                else:
                    logger.warning(
                        f"Failed to parse reflection output after 2 attempts: {e}"
                    )
                    logger.debug(f"Raw response (first 500 chars): {response[:500]}")

        if raw_bundles is None:
            return []

        # Convert to PatchBundle objects
        bundles = []
        for i, raw in enumerate(raw_bundles[:max_bundles]):
            bundle = _parse_bundle(raw, i)
            if bundle is None:
                continue
            # Dedup check
            if existing_bundles and is_duplicate_bundle(bundle, existing_bundles):
                logger.debug(f"Skipping duplicate bundle: {bundle.name}")
                continue
            bundles.append(bundle)

        return bundles

    def _build_input(
        self,
        current_prompt: str,
        failure_clusters: dict[str, int],
        examples: list[TaskExample],
        eval_results: list[EvalResult],
    ) -> str:
        """Build structured input for the reflection model."""
        # Build example summaries (only failed ones)
        failed_examples = []
        for ex, result in zip(examples, eval_results):
            if not result.passed:
                failed_examples.append({
                    "id": ex.id,
                    "input": ex.input_text[:200],  # Truncate for token efficiency
                    "score": result.score,
                    "feedback": result.feedback,
                    "failure_modes": result.failure_modes,
                })

        input_data = {
            "current_prompt": current_prompt,
            "diagnostic_summary": {
                "num_examples": len(examples),
                "mean_score": (
                    sum(r.score for r in eval_results) / len(eval_results)
                    if eval_results
                    else 0.0
                ),
                "failure_clusters": failure_clusters,
            },
            "failed_examples": failed_examples[:5],  # Limit to 5 for token efficiency
            "existing_prompt_rules": current_prompt.split("\n"),
            "instructions": "Propose 2 to 3 synergistic instruction bundles.",
        }

        return json.dumps(input_data, indent=2)
