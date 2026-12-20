from __future__ import annotations

import os

from .openai import OpenAIModel


class OpenRouterModel(OpenAIModel):
    """OpenRouter via its OpenAI-compatible API. Model ids ending in ':free' cost nothing."""

    def __init__(
        self, model: str = "openai/gpt-oss-120b:free", api_key: str | None = None, **kwargs
    ):
        super().__init__(
            model=model,
            api_key=api_key or os.environ.get("OPENROUTER_API_KEY", "openrouter"),
            base_url="https://openrouter.ai/api/v1",
            **kwargs,
        )
