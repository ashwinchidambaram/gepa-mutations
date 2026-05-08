"""Token counting utilities for STAMP-V2."""

from __future__ import annotations


def approximate_token_count(text: str) -> int:
    """Approximate token count using character-based heuristic.

    Uses ~4 characters per token as a reasonable approximation for
    English text with most tokenizers. This is intentionally simple
    for the MVP — swap with a real tokenizer (e.g., HuggingFace) later.

    Args:
        text: Input text to count tokens for.

    Returns:
        Approximate token count (minimum 1).
    """
    return max(1, len(text) // 4)
