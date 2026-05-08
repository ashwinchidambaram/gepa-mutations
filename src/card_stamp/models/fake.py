"""FakeModelClient for testing — returns canned/configurable responses."""

from __future__ import annotations

from typing import Any, Callable

from card_stamp.models.base import ModelResponse


class FakeModelClient:
    """Deterministic model client for unit tests.

    Can be configured with:
    - A fixed response string
    - A list of responses (cycled through)
    - A callable that takes messages and returns a string
    """

    def __init__(
        self,
        responses: str | list[str] | Callable[[list[dict[str, str]]], str] = "test response",
        prompt_tokens: int = 10,
        completion_tokens: int = 20,
    ):
        if isinstance(responses, str):
            self._responses = [responses]
        elif isinstance(responses, list):
            self._responses = responses
        else:
            self._callable = responses
            self._responses = None

        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens
        self._call_count = 0
        self._calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]) -> ModelResponse:
        """Return a canned response."""
        self._calls.append(messages)

        if self._responses is not None:
            text = self._responses[self._call_count % len(self._responses)]
        else:
            text = self._callable(messages)

        self._call_count += 1

        return ModelResponse(
            text=text,
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
            total_tokens=self._prompt_tokens + self._completion_tokens,
        )

    @property
    def call_count(self) -> int:
        return self._call_count

    @property
    def calls(self) -> list[list[dict[str, str]]]:
        return self._calls
