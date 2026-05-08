"""OpenAI-compatible client for STAMP-V2 (works with vLLM endpoints)."""

from __future__ import annotations

import logging
import time

import httpx

from stamp_v2.models.tokenizer import approximate_token_count

logger = logging.getLogger(__name__)


class OpenAICompatibleClient:
    """Client for OpenAI-compatible APIs (vLLM, etc.).

    Conforms to the ModelClient protocol.
    """

    def __init__(
        self,
        model_name: str = "openai/gpt-oss-120b",
        base_url: str = "http://10.0.10.66:8123/v1",
        api_key: str = "EMPTY",
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: int = 512,
        timeout: float = 120.0,
        max_retries: int = 3,
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self._client = httpx.Client(timeout=timeout)

        # Track last call metadata
        self.last_prompt_tokens: int | None = None
        self.last_completion_tokens: int | None = None

    def generate(self, prompt: str, **kwargs) -> str:
        """Generate from a single text prompt (wraps as user message)."""
        messages = [{"role": "user", "content": prompt}]
        return self.generate_chat(messages, **kwargs)

    def generate_chat(self, messages: list[dict[str, str]], **kwargs) -> str:
        """Generate via OpenAI-compatible /chat/completions endpoint.

        Args:
            messages: List of {"role": ..., "content": ...} dicts.
            **kwargs: Override temperature, max_tokens, etc.

        Returns:
            Generated text response.
        """
        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)

        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "top_p": kwargs.get("top_p", self.top_p),
            "max_tokens": max_tokens,
            # Disable thinking mode for Qwen3
            "chat_template_kwargs": {"enable_thinking": False},
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        for attempt in range(self.max_retries):
            try:
                response = self._client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
                data = response.json()

                # Extract token counts
                usage = data.get("usage", {})
                self.last_prompt_tokens = usage.get("prompt_tokens")
                self.last_completion_tokens = usage.get("completion_tokens")

                # Extract content (handle thinking mode fallback)
                choice = data["choices"][0]
                content = choice["message"].get("content") or ""

                # If content is empty but there's reasoning, use that
                if not content.strip():
                    reasoning = choice["message"].get("reasoning_content", "")
                    if reasoning:
                        import re
                        content = re.sub(
                            r"<think>.*?</think>", "", reasoning, flags=re.DOTALL
                        ).strip()

                return content

            except (httpx.HTTPStatusError, httpx.ConnectError, httpx.ReadTimeout) as e:
                if attempt < self.max_retries - 1:
                    wait = 2 ** attempt
                    logger.warning(
                        f"Request failed (attempt {attempt + 1}): {e}. "
                        f"Retrying in {wait}s..."
                    )
                    time.sleep(wait)
                else:
                    raise

        raise RuntimeError("All retries exhausted")

    def count_tokens(self, text: str) -> int:
        """Approximate token count."""
        return approximate_token_count(text)

    def close(self) -> None:
        """Close the HTTP client."""
        self._client.close()
