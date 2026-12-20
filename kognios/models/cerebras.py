from __future__ import annotations

import os

from .openai import OpenAIModel


class CerebrasModel(OpenAIModel):
    """Cerebras Inference via its OpenAI-compatible API. Very fast; a paid or trial key since July 2026."""

    def __init__(self, model: str = "gpt-oss-120b", api_key: str | None = None, **kwargs):
        super().__init__(
            model=model,
            api_key=api_key or os.environ.get("CEREBRAS_API_KEY", "cerebras"),
            base_url="https://api.cerebras.ai/v1",
            **kwargs,
        )
