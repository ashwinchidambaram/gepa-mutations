"""Model client protocol for STAMP-V2."""

from __future__ import annotations

from typing import Protocol


class ModelClient(Protocol):
    """Protocol for LLM clients used by STAMP-V2."""

    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a completion from a text prompt."""
        ...

    def generate_chat(self, messages: list[dict[str, str]], **kwargs) -> str:
        """Generate a completion from chat messages."""
        ...

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        ...
