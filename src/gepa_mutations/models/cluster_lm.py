"""Shared direct-HTTP LM client for all optimization methods.

Replaces LiteLLM wrappers with a simple requests.post to the vLLM endpoint.
Thread-safe for parallel evaluation via ThreadPoolExecutor.

Interface: __call__(messages | str) -> str

Tracks: total_tokens, prompt_tokens, completion_tokens, call_count, errors.
All counters are thread-safe (use threading.Lock).
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from typing import Any

import requests

__all__ = ["ClusterLM"]

logger = logging.getLogger(__name__)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ClusterLM:
    """Direct HTTP client for OpenAI-compatible vLLM endpoints.

    Thread-safe — all token counters use a lock. Safe for ThreadPoolExecutor.

    Args:
        base_url: Inference endpoint (e.g., "http://10.0.10.66:8123/v1")
        model: Model name as registered on the server (e.g., "openai/gpt-oss-120b")
        temperature: Sampling temperature
        max_tokens: Max completion tokens
        top_p: Nucleus sampling
        timeout: Request timeout in seconds
        disable_thinking: Send chat_template_kwargs to disable Qwen3 thinking mode
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float = 0.6,
        max_tokens: int = 512,
        top_p: float = 0.95,
        timeout: float = 120.0,
        disable_thinking: bool = True,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.timeout = timeout
        self.disable_thinking = disable_thinking

        # Thread-safe counters
        self._lock = threading.Lock()
        self.total_tokens = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.call_count = 0
        self.errors = 0

        # Last usage (for TrackedLM compatibility)
        self._last_usage: Usage | None = None

    def __call__(self, prompt: str | list[dict[str, Any]]) -> str:
        """Generate a response. Accepts messages list or plain string."""
        if isinstance(prompt, str):
            messages = [{"role": "user", "content": prompt}]
        else:
            messages = list(prompt)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }
        if self.disable_thinking:
            payload["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False}
            }

        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()

            msg = data["choices"][0]["message"]
            text = (
                msg.get("content")
                or msg.get("reasoning_content")
                or msg.get("reasoning")
                or ""
            )
            # Strip <think> blocks
            text = _THINK_RE.sub("", text).strip()

            # Track usage (thread-safe)
            usage = data.get("usage", {})
            pt = usage.get("prompt_tokens", 0)
            ct = usage.get("completion_tokens", 0)
            tt = usage.get("total_tokens", pt + ct)

            with self._lock:
                self.prompt_tokens += pt
                self.completion_tokens += ct
                self.total_tokens += tt
                self.call_count += 1
                self._last_usage = Usage(pt, ct, tt)

            return text

        except Exception as e:
            with self._lock:
                self.errors += 1
                self._last_usage = None
            logger.warning("ClusterLM call error: %s", e)
            return ""

    def generate_chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        """Alias for __call__ — compatibility with STAMP-V2's ModelClient protocol.

        Accepts and ignores extra kwargs (e.g., max_tokens override from reflector)
        since this instance already has its max_tokens configured at construction.
        """
        return self(messages)

    def reset_counters(self) -> None:
        """Reset all tracking counters."""
        with self._lock:
            self.total_tokens = 0
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self.call_count = 0
            self.errors = 0

    def __repr__(self) -> str:
        return f"ClusterLM(model={self.model!r}, base_url={self.base_url!r})"
