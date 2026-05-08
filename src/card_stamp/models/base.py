"""BaseModelClient protocol + ModelResponse."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class ModelResponse:
    """Response from a model client."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class BaseModelClient(Protocol):
    """Protocol for model clients used by CARD-STAMP.

    Sync interface — parallelism handled at evaluator level via ThreadPoolExecutor.
    """

    def complete(self, messages: list[dict[str, str]]) -> ModelResponse:
        """Send messages and get a response."""
        ...
