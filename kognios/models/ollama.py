from __future__ import annotations

import os

from .openai import OpenAIModel


class OllamaModel(OpenAIModel):
    """Local Ollama model via its OpenAI-compatible API.

    The gateway asks it to answer without thinking (reasoning_effort "none"), because a small
    model's thinking eats a short answer's whole token budget and the reply comes back empty.
    OLLAMA_THINK=1 lets it think.
    """

    reasoning_effort: str | None = None if os.environ.get("OLLAMA_THINK") == "1" else "none"

    def __init__(
        self,
        model: str = "llama3.3",
        base_url: str | None = None,
        **kwargs,
    ):
        super().__init__(
            model=model,
            api_key="ollama",
            base_url=base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            **kwargs,
        )


class RemoteOllamaModel(OllamaModel):
    """An Ollama on another machine, usually one with a GPU (OLLAMA_REMOTE_URL).

    It fails fast when that machine is asleep or away: a two-second connect timeout and no
    retries, so a gateway can fall through to the next model at once. It takes prompts up to
    max_prompt_tokens (OLLAMA_REMOTE_MAX_TOKENS, default 32000), which should match the
    context length its server runs with (OLLAMA_CONTEXT_LENGTH on that machine).
    """

    def __init__(
        self,
        model: str = "qwen3:8b",
        base_url: str | None = None,
        max_prompt_tokens: int | None = None,
        **kwargs,
    ):
        import httpx

        url = base_url or os.environ.get("OLLAMA_REMOTE_URL", "")
        if not url:
            raise ValueError("RemoteOllamaModel needs base_url or OLLAMA_REMOTE_URL")
        url = url.rstrip("/")
        if not url.endswith("/v1"):
            url += "/v1"
        super().__init__(model=model, base_url=url, **kwargs)
        self.base_url = url
        self.max_prompt_tokens = max_prompt_tokens or int(
            os.environ.get("OLLAMA_REMOTE_MAX_TOKENS", "32000")
        )
        timeout = httpx.Timeout(300.0, connect=2.0)
        self._client = self._client.with_options(timeout=timeout, max_retries=0)
        self._async_client = self._async_client.with_options(timeout=timeout, max_retries=0)

    @property
    def root_url(self) -> str:
        """The server's own address, without /v1, for /api/version probes."""
        return self.base_url.removesuffix("/v1")
