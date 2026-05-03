"""LM factories for RDRPE.

Per D6: a single endpoint serves both the executor and the reflector.
Per D2: SupportVectors raycluster (Qwen3.5-27B underneath, no thinking-mode toggle).
Per D16: reflector ``max_tokens=1024``.

Both factories return a configured :class:`gepa_mutations.runner.experiment.LM`
— that class already wires LiteLLM, ``THINKING_DISABLED_EXTRA_BODY``, the
``call_with_timeout`` budget, ``<think>`` block stripping, and ``_last_usage``
exposure for ``TrackedLM`` accumulation. Do **not** extract or re-implement.
"""

from __future__ import annotations

from gepa_mutations.config import Settings, api_base_kwargs, model_id
from gepa_mutations.runner.experiment import LM


def make_executor(settings: Settings, max_tokens: int = 512) -> LM:
    """Build the executor LM used to score candidate prompts on the minibatch.

    Greedy-ish sampling (``temperature=0.0``) for stable, low-variance evaluation
    of candidate prompts. Same endpoint as the reflector per D6.
    """
    return LM(
        model=model_id(settings),
        temperature=0.0,
        max_tokens=max_tokens,
        **api_base_kwargs(settings),
    )


def make_reflector(settings: Settings, max_tokens: int = 1024) -> LM:
    """Build the reflector LM used for RD-ASI synthesis and prompt mutations.

    Sampling per the spec: ``temperature=0.6``, ``top_p=0.95``. ``top_p`` is
    forwarded straight through ``LM(**kwargs)`` into ``completion_kwargs`` and
    on to LiteLLM, which routes it as a top-level sampling parameter.

    Per D16: ``max_tokens=1024`` to leave headroom for brief reasoning + the
    mutated prompt without truncation. Same endpoint as the executor per D6.
    """
    return LM(
        model=model_id(settings),
        temperature=0.6,
        max_tokens=max_tokens,
        top_p=0.95,
        **api_base_kwargs(settings),
    )
