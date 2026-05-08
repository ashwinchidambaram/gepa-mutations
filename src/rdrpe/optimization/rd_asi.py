"""Rate-Distortion Actionable Side Information (RD-ASI) synthesizer.

Per D11: contrastive analysis uses the SAME candidate prompt's best- and
worst-scoring rollouts on DIFFERENT minibatch inputs. This isolates which
input properties trip the prompt's logic, which is the signal a downstream
Reflector needs to compress / repair the prompt.

Per D17: RD-ASI is emitted as a separate LM call so the result is an
inspectable JSON artifact (debuggable per generation). v1 may piggyback on
the Reflector call once gradients are verified stable.

The Reflector is asked to emit a strict JSON object with two string keys
(``utility_gradient``, ``rate_gradient``). The parser is robust to common LLM
deviations (markdown fences, leading prose, truncation) — patterns mirror
``src/stamp_v2/optimization/reflector.py`` but are independently re-implemented
here per D1 (no cross-package imports).
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from rdrpe.optimization.candidate import PromptCandidate
from rdrpe.optimization.trace import ExecutionTrace

logger = logging.getLogger(__name__)

_PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
_TEMPLATE_PATH = _PROMPT_DIR / "rd_asi_synthesizer.txt"


class RDASI(BaseModel):
    """Structured RD-ASI artifact persisted per generation per candidate."""

    utility_gradient: str
    rate_gradient: str
    degraded: bool = False
    raw_text: str | None = None  # populated only when degraded=True


# --- JSON extraction helpers (patterns mirror src/stamp_v2/optimization/reflector.py) ---

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _extract_json_object(raw: str) -> str | None:
    """Extract a single JSON object from raw text.

    Tries (1) plain raw, (2) inside a ```json``` fence, (3) the largest
    {...} substring. Returns the candidate JSON string or None.
    """
    raw = raw.strip()
    if raw.startswith("{"):
        return raw
    m = _FENCE_RE.search(raw)
    if m:
        return m.group(1).strip()
    # Find first { ... last } as a last-ditch attempt.
    first = raw.find("{")
    last = raw.rfind("}")
    if first != -1 and last > first:
        return raw[first : last + 1]
    return None


def _repair_truncated_json(s: str) -> str | None:
    """Try to close unbalanced braces / brackets / quotes for truncated JSON.

    Returns the repaired string or None if it can't be salvaged.
    """
    if not s:
        return None
    # Balance braces/brackets/quotes (very conservative; copy-pasted in many repos)
    open_b = s.count("{") - s.count("}")
    open_sq = s.count("[") - s.count("]")
    quotes = s.count('"') - s.count('\\"')
    repaired = s
    if quotes % 2 == 1:
        repaired = repaired + '"'
    repaired = repaired + ("]" * max(0, open_sq)) + ("}" * max(0, open_b))
    return repaired


# --- Synthesizer ---


def _load_template() -> str:
    return _TEMPLATE_PATH.read_text(encoding="utf-8")


def _format_trace_block(t: ExecutionTrace) -> str:
    block = (
        f"input:\n{t.input}\n\n"
        f"raw_output:\n{t.raw_output}\n\n"
        f"score: {t.score:.3f}\n"
        f"stratum: {t.stratum}\n"
        f"input_tokens: {t.input_tokens} | output_tokens: {t.output_tokens}\n"
    )
    if t.feedback:
        block += f"\nevaluator_feedback:\n{t.feedback}\n"
    return block


def _build_prompt(candidate: PromptCandidate, best: ExecutionTrace, worst: ExecutionTrace) -> str:
    template = _load_template()
    return template.format(
        candidate_text=candidate.text,
        best_trace_block=_format_trace_block(best),
        worst_trace_block=_format_trace_block(worst),
    )


class RDASISynthesizer:
    """Generate Rate-Distortion Actionable Side Information from rollout traces.

    Per D11: best vs. worst trace from the SAME candidate, DIFFERENT inputs.
    Per D17: separate LM call (debuggable JSON artifact).
    """

    STRICT_RETRY_PREFIX = (
        "Your previous response was not valid JSON. Emit a SINGLE JSON object "
        "with exactly two string keys: utility_gradient, rate_gradient. "
        "No markdown, no prose, no commentary.\n\n"
    )

    def __init__(self, reflector_lm: Any, run_dir: Path | None = None):
        self.reflector_lm = reflector_lm
        self.run_dir = Path(run_dir) if run_dir else None

    def synthesize(
        self,
        candidate: PromptCandidate,
        traces: list[ExecutionTrace],
        generation: int,
    ) -> RDASI:
        if not traces:
            return RDASI(
                utility_gradient="(no traces — synthesis skipped)",
                rate_gradient="(no traces — synthesis skipped)",
                degraded=True,
                raw_text=None,
            )
        best = max(traces, key=lambda t: t.score)
        worst = min(traces, key=lambda t: t.score)

        prompt = _build_prompt(candidate, best, worst)
        result = self._call_and_parse(prompt)

        # Retry once on parse failure.
        if result is None:
            retry_prompt = self.STRICT_RETRY_PREFIX + prompt
            raw_retry = self.reflector_lm(retry_prompt)
            result = self._parse(raw_retry)
            if result is None:
                rdasi = RDASI(
                    utility_gradient="",
                    rate_gradient="",
                    degraded=True,
                    raw_text=raw_retry,
                )
            else:
                rdasi = result
        else:
            rdasi = result

        self._persist(rdasi, candidate, generation)
        return rdasi

    def _call_and_parse(self, prompt: str) -> RDASI | None:
        raw = self.reflector_lm(prompt)
        return self._parse(raw)

    def _parse(self, raw: str) -> RDASI | None:
        candidate_json = _extract_json_object(raw)
        if candidate_json is None:
            return None
        for attempt in (candidate_json, _repair_truncated_json(candidate_json)):
            if attempt is None:
                continue
            try:
                data = json.loads(attempt)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue
            try:
                return RDASI(**data)
            except ValidationError:
                continue
        return None

    def _persist(self, rdasi: RDASI, candidate: PromptCandidate, generation: int) -> None:
        if self.run_dir is None:
            return
        out_dir = self.run_dir / "generations" / f"{generation:04d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"rd_asi_{candidate.id}.json"
        path.write_text(rdasi.model_dump_json(indent=2), encoding="utf-8")
