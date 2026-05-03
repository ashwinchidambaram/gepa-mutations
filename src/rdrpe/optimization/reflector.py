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
    r"<<<NEW_PROMPT>>>(.*?)<<<END>>>",
    flags=re.DOTALL,
)

_STRICT_RETRY_PREFIX = (
    "Your previous response did not contain the required "
    "<<<NEW_PROMPT>>>...<<<END>>> markers. Emit ONLY the new prompt text "
    "between those exact markers, nothing else.\n\n"
)


def _extract_new_prompt(raw: str) -> str | None:
    """Return the text between ``<<<NEW_PROMPT>>>`` and ``<<<END>>>``, or None."""
    m = _FENCE_RE.search(raw)
    if not m:
        return None
    text = m.group(1).strip()
    return text or None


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
