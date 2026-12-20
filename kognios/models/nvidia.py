from __future__ import annotations

import os

from .openai import OpenAIModel


class NvidiaModel(OpenAIModel):
    """NVIDIA NIM (build.nvidia.com) via its OpenAI-compatible API.

    Free for prototyping with an NVIDIA Developer Program key, about 40 requests a minute per
    model. Its free endpoints serve large open models (Kimi, Nemotron Ultra, GLM, MiniMax), but
    they queue: in December 2026 the big ones often took one to two minutes to send a first token.
    So a call that sends nothing for NVIDIA_TIMEOUT seconds (default 20) gives up, with no
    retries, and a chain or gateway moves on to the next model instead of waiting.
    """

    def __init__(
        self,
        model: str = "moonshotai/kimi-k3.1-pro",
        api_key: str | None = None,
        timeout: float | None = None,
        **kwargs,
    ):
        import httpx

        super().__init__(
            model=model,
            api_key=api_key or os.environ.get("NVIDIA_API_KEY", "nvidia"),
            base_url="https://integrate.api.nvidia.com/v1",
            **kwargs,
        )
        wait = timeout or float(os.environ.get("NVIDIA_TIMEOUT", "20"))
        t = httpx.Timeout(wait, connect=5.0)
        self._client = self._client.with_options(timeout=t, max_retries=0)
        self._async_client = self._async_client.with_options(timeout=t, max_retries=0)
