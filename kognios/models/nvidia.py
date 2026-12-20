from __future__ import annotations

import os

from .openai import OpenAIModel


class NvidiaModel(OpenAIModel):
    """NVIDIA NIM (build.nvidia.com) via its OpenAI-compatible API.

    Free for prototyping with an NVIDIA Developer Program key, about 40 requests a minute per
    model, and it serves frontier open models (Kimi, Nemotron Ultra, GLM, MiniMax) that the Groq
    and Gemini free tiers don't.
    """

    def __init__(
        self, model: str = "moonshotai/kimi-k3.1-pro", api_key: str | None = None, **kwargs
    ):
        super().__init__(
            model=model,
            api_key=api_key or os.environ.get("NVIDIA_API_KEY", "nvidia"),
            base_url="https://integrate.api.nvidia.com/v1",
            **kwargs,
        )
