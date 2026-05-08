"""Ollama HTTP client for STAMP-V2."""

from __future__ import annotations

import logging
import time

import httpx

from stamp_v2.models.tokenizer import approximate_token_count

logger = logging.getLogger(__name__)


class OllamaClient:
    """Direct HTTP client for Ollama API.

    Uses /api/chat for chat completions. Conforms to the ModelClient protocol.
    """

    def __init__(
        self,
        model_name: str = "qwen3:8b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: int = 1024,
        timeout: float = 120.0,
        max_retries: int = 3,
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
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
        """Generate from chat messages via Ollama /api/chat.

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
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": kwargs.get("top_p", self.top_p),
                "num_predict": max_tokens,
            },
        }

        for attempt in range(self.max_retries):
            try:
                response = self._client.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()

                # Extract token counts from response
                self.last_prompt_tokens = data.get("prompt_eval_count")
                self.last_completion_tokens = data.get("eval_count")

                return data["message"]["content"]

            except (httpx.HTTPStatusError, httpx.ConnectError, httpx.ReadTimeout) as e:
                if attempt < self.max_retries - 1:
                    wait = 2 ** attempt
                    logger.warning(
                        f"Ollama request failed (attempt {attempt + 1}): {e}. "
                        f"Retrying in {wait}s..."
                    )
                    time.sleep(wait)
                else:
                    raise

        # Should not reach here, but satisfy type checker
        raise RuntimeError("All retries exhausted")

    def count_tokens(self, text: str) -> int:
        """Approximate token count."""
        return approximate_token_count(text)

    def close(self) -> None:
        """Close the HTTP client."""
        self._client.close()

    def __del__(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
