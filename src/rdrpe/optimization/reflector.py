"""Reflector: applies COMPRESS (single-parent) and MERGE (two-parent) mutations.

Per D3 (Minimal Modification Principle, Level A rhetorical):
- COMPRESS: aggressively prune `rate_gradient` filler, preserve high-leverage
  tokens, only ADD on REPEATING failure modes from `utility_gradient`.
- MERGE: graft the accuracy-strong parent's load-bearing logic onto the
  rate-strong parent's concise structure.

Per D13: the 70/30 compress/merge mix is the optimization loop's responsibility,
not the Reflector's; this module only exposes the two operators.

Per D16: the `reflector_lm` passed in here is expected to be configured with
``max_tokens=1024`` so the model has room to emit the new prompt without
truncation.

Output contract: the Reflector LM emits the new prompt fenced between the
literal markers ``<<<NEW_PROMPT>>>`` and ``<<<END>>>``. We extract the inner
text and discard everything else. On parse failure we retry once with a
stricter prefix; on second failure we return the parent unchanged with
``degraded=True`` so the optimization loop can log/handle it.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from rdrpe.optimization.candidate import (
    MutationKind,
    PromptCandidate,
    count_tokens,
)
from rdrpe.optimization.rd_asi import RDASI

logger = logging.getLogger(__name__)

_PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
_COMPRESS_TEMPLATE_PATH = _PROMPT_DIR / "reflector_compress.txt"
_MERGE_TEMPLATE_PATH = _PROMPT_DIR / "reflector_merge.txt"

_FENCE_RE = re.compile(
    r"<<<\s*NEW_PROMPT\s*>>>(.*?)<<<\s*END\s*>>>",
    flags=re.DOTALL,
)

# Fallback patterns for models that deviate from strict markers:
# 1. Backtick-wrapped markers: ```NEW_PROMPT``` ... ```END```
_BACKTICK_FENCE_RE = re.compile(
    r"```\s*NEW_PROMPT\s*```(.*?)```\s*END\s*```",
    flags=re.DOTALL,
)
# 2. Markdown code block containing the prompt (no markers at all)
_MARKDOWN_BLOCK_RE = re.compile(
    r"```(?:text|prompt)?\s*\n(.*?)```",
    flags=re.DOTALL,
)
# 3. XML-style tags: <NEW_PROMPT>...</NEW_PROMPT> or <prompt>...</prompt>
_XML_PROMPT_RE = re.compile(
    r"<(?:NEW_PROMPT|new_prompt|prompt)>(.*?)</(?:NEW_PROMPT|new_prompt|prompt)>",
    flags=re.DOTALL,
)
# 4. Quoted block after "New prompt:" or "Here is the new prompt:" header
_HEADER_BLOCK_RE = re.compile(
    r"(?:(?:new|revised|compressed|merged|updated)\s+prompt|here\s+is\s+the\s+(?:new|revised|compressed|merged)\s+prompt)\s*:?\s*\n+(.*)",
    flags=re.DOTALL | re.IGNORECASE,
)

_STRICT_RETRY_PREFIX = (
    "Your previous response did not contain the required "
    "<<<NEW_PROMPT>>>...<<<END>>> markers. Emit ONLY the new prompt text "
    "between those exact markers, nothing else.\n\n"
)


def _extract_new_prompt(raw: str) -> str | None:
    """Return the text between ``<<<NEW_PROMPT>>>`` and ``<<<END>>>`` (or fallbacks).

    Tries multiple extraction strategies in priority order to handle models
    that deviate from the exact marker contract:
    1. Canonical <<<NEW_PROMPT>>>...<<<END>>> (with optional whitespace)
    2. Backtick-wrapped markers: ```NEW_PROMPT``` ... ```END```
    3. XML-style tags: <NEW_PROMPT>...</NEW_PROMPT> or <prompt>...</prompt>
    4. Markdown code block: ```text\\n...``` or ```prompt\\n...```
    5. Header-based: "New prompt:\\n..." (takes everything after the header)
    6. Last resort: if response has no preamble/commentary indicators and looks
       like a bare prompt (no JSON, no explanation markers), use the whole text.
    """
    # Strategy 1: canonical markers (with flexible whitespace)
    m = _FENCE_RE.search(raw)
    if m:
        text = m.group(1).strip()
        if text:
            return text

    # Strategy 2: backtick-wrapped markers
    m = _BACKTICK_FENCE_RE.search(raw)
    if m:
        text = m.group(1).strip()
        if text:
            return text

    # Strategy 3: XML-style tags
    m = _XML_PROMPT_RE.search(raw)
    if m:
        text = m.group(1).strip()
        if text:
            return text

    # Strategy 4: markdown code block
    m = _MARKDOWN_BLOCK_RE.search(raw)
    if m:
        text = m.group(1).strip()
        if text:
            return text

    # Strategy 5: header-based extraction
    m = _HEADER_BLOCK_RE.search(raw)
    if m:
        text = m.group(1).strip()
        # Strip trailing commentary lines (common LLM epilog patterns)
        text = re.split(
            r"\n\s*(?:---+|Hope this|Let me know|Note:|I hope|This should)",
            text,
            maxsplit=1,
        )[0].strip()
        if text and len(text) > 10:
            return text

    # Strategy 6: bare prompt detection — if the raw response doesn't contain
    # any obvious meta-commentary patterns and is reasonable length, treat the
    # whole thing as the prompt. This handles models that simply emit the prompt
    # without any markers or preamble.
    stripped = raw.strip()
    meta_indicators = [
        "sure,", "here is", "here's", "certainly", "i'll", "i will",
        "let me", "of course", "happy to", "<<<", "```",
        "note:", "explanation:", "the above", "this prompt",
    ]
    has_meta = any(stripped.lower().startswith(ind) for ind in meta_indicators)
    # Also reject if it looks like JSON (RD-ASI output leaked) or is too short
    if (
        not has_meta
        and not stripped.startswith("{")
        and not stripped.startswith("[")
        and len(stripped) > 20
        and "\n" not in stripped[:50]  # Prose intro usually has early newlines
    ):
        # Heuristic: if the text reads like an instruction/system prompt
        # (starts with imperative verb or "You are"), accept it
        prompt_starters = [
            "you are", "you're", "as a", "given", "analyze", "determine",
            "evaluate", "classify", "answer", "respond", "for each",
            "read the", "consider", "your task", "instructions:",
        ]
        if any(stripped.lower().startswith(s) for s in prompt_starters):
            return stripped

    return None


def _new_candidate(
    text: str,
    parent_ids: tuple[str, ...],
    mutation_kind: MutationKind,
    generation: int,
) -> PromptCandidate:
    """Construct a candidate with empty score/consistency placeholders.

    The optimization loop fills accuracy / consistency / scores_per_example /
    strata_per_example after evaluating the candidate on a minibatch.
    """
    return PromptCandidate.from_text(
        text=text,
        parent_ids=parent_ids,
        mutation_kind=mutation_kind,
        accuracy=0.0,
        token_count=count_tokens(text),
        consistency=0.0,
        generation=generation,
        scores_per_example={},
        strata_per_example={},
    )


class Reflector:
    """Reflector mutator: compress (single parent) and merge (two parents).

    Per D13: 70/30 compress/merge mix is the loop's responsibility, not here.
    Per D16: ``reflector_lm`` should be configured with ``max_tokens=1024``.
    """

    def __init__(self, reflector_lm: Any):
        self.reflector_lm = reflector_lm
        self._compress_template = _COMPRESS_TEMPLATE_PATH.read_text(encoding="utf-8")
        self._merge_template = _MERGE_TEMPLATE_PATH.read_text(encoding="utf-8")

    def mutate_compress(
        self,
        parent: PromptCandidate,
        rd_asi: RDASI,
        generation: int,
    ) -> tuple[PromptCandidate, bool]:
        """Apply a COMPRESS mutation. Returns ``(child, degraded)``.

        ``degraded=True`` means either (a) the LM output had to be coerced via
        retry, or (b) parsing failed twice and the child is the parent
        unchanged. The caller decides whether to keep or discard the child.
        """
        prompt = self._compress_template.format(
            parent_text=parent.text,
            utility_gradient=rd_asi.utility_gradient,
            rate_gradient=rd_asi.rate_gradient,
        )
        text, degraded = self._call_extract_with_retry(prompt)
        if text is None:
            logger.warning(
                "compress mutation failed parsing twice; returning parent unchanged "
                "(parent_id=%s, generation=%d).",
                parent.id,
                generation,
            )
            child = _new_candidate(
                text=parent.text,
                parent_ids=(parent.id,),
                mutation_kind="compress",
                generation=generation,
            )
            return child, True
        child = _new_candidate(
            text=text,
            parent_ids=(parent.id,),
            mutation_kind="compress",
            generation=generation,
        )
        return child, degraded

    def mutate_merge(
        self,
        parent_acc: PromptCandidate,
        parent_rate: PromptCandidate,
        rd_asi: RDASI,
        generation: int,
    ) -> tuple[PromptCandidate, bool]:
        """Apply a MERGE mutation. Returns ``(child, degraded)``.

        On double parse failure the child is the ACCURACY-STRONG parent
        unchanged (we prefer the accuracy floor over the rate-strong parent).
        """
        prompt = self._merge_template.format(
            parent_acc_text=parent_acc.text,
            parent_acc_accuracy=f"{parent_acc.accuracy:.3f}",
            parent_acc_tokens=parent_acc.token_count,
            parent_rate_text=parent_rate.text,
            parent_rate_accuracy=f"{parent_rate.accuracy:.3f}",
            parent_rate_tokens=parent_rate.token_count,
            utility_gradient=rd_asi.utility_gradient,
            rate_gradient=rd_asi.rate_gradient,
        )
        text, degraded = self._call_extract_with_retry(prompt)
        if text is None:
            logger.warning(
                "merge mutation failed parsing twice; returning acc-parent unchanged "
                "(acc_id=%s, rate_id=%s, generation=%d).",
                parent_acc.id,
                parent_rate.id,
                generation,
            )
            child = _new_candidate(
                text=parent_acc.text,
                parent_ids=(parent_acc.id, parent_rate.id),
                mutation_kind="merge",
                generation=generation,
            )
            return child, True
        child = _new_candidate(
            text=text,
            parent_ids=(parent_acc.id, parent_rate.id),
            mutation_kind="merge",
            generation=generation,
        )
        return child, degraded

    def _call_extract_with_retry(self, prompt: str) -> tuple[str | None, bool]:
        """Call the LM, extract fenced output, retry once with stricter prefix.

        Returns ``(extracted_text or None, degraded_flag)``.

        ``degraded=True`` when the first attempt failed and we had to retry,
        even if the retry succeeded — it reflects "the model had to be
        coerced into respecting the contract", which is a useful signal for
        the optimization loop's logs.
        """
        raw = self.reflector_lm(prompt)
        text = _extract_new_prompt(raw)
        if text is not None:
            return text, False
        retry_prompt = _STRICT_RETRY_PREFIX + prompt
        raw_retry = self.reflector_lm(retry_prompt)
        text_retry = _extract_new_prompt(raw_retry)
        if text_retry is not None:
            return text_retry, True  # degraded but recovered
        return None, True
