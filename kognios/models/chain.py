from __future__ import annotations

import os
import random
import re
import time
from collections.abc import AsyncIterator, Iterator

from .base import BaseModel, ModelChunk, ModelResponse


# ── Free-tier model pools for free_tier_chain() ───────────────────────────────
# Order within each pool: best quality / most quota first, fastest fallback last.

_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]

_GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    # 2.5 is closed to new projects but still serves keys that already used it, so it stays
    # as the last resort for existing deployments that were running on it before 1.5.0.
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

_TOGETHER_MODELS = [
    "deepseek-ai/DeepSeek-V4.1-Flash",
    "deepseek-ai/DeepSeek-V4-Flash-0731",
    "meta-llama/Llama-3.3-70B-Instruct-Turbo",
]

_CEREBRAS_MODELS = [
    "gpt-oss-120b",
    "qwen-3-235b-a22b-instruct-2507",
    "llama-3.3-70b",
]

_MISTRAL_MODELS = [
    "mistral-medium-latest",
    "mistral-small-latest",
]

# Free endpoints on build.nvidia.com, strongest first, with the fast Qwen4 last: the big ones
# queue on the free tier, and NvidiaModel gives up on them after NVIDIA_TIMEOUT seconds.
_NVIDIA_MODELS = [
    "moonshotai/kimi-k3.1-pro",
    "z-ai/glm-5.3-flash",
    "minimaxai/minimax-m3.1-flash",
    "qwen/qwen4-35b-a3b",
]

# OpenRouter's ':free' list changes often; openrouter/free routes to whichever free model is up.
_OPENROUTER_MODELS = [
    "z-ai/glm-5.3:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "openrouter/free",
]

_XAI_MODELS = [
    "grok-4.7",
    "grok-4.5",
    "grok-4.3",
]

_ANTHROPIC_MODELS = [
    "claude-sonnet-5-5",
    "claude-haiku-4-5-20251001",
]

# ── Think-block stripping ─────────────────────────────────────────────────────
# Reasoning models (Qwen3, DeepSeek-R1, some GPT-OSS variants) emit
# <think>...</think> preambles. Strip them so callers see clean output.

_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think>.*", re.DOTALL)


def _strip_think(text: str) -> str:
    text = _THINK_CLOSED_RE.sub("", text)
    text = _THINK_OPEN_RE.sub("", text)
    return text.strip()


# ── Multi-key collector ───────────────────────────────────────────────────────


def collect_keys(base_env: str, max_keys: int = 10) -> list[str]:
    """Return all keys for a provider from PROVIDER_KEY, PROVIDER_KEY_2, ...

    Scans every slot up to *max_keys*, so a gap such as a missing _2 does not
    hide _3. De-duplicates so the same key pasted twice (with or without
    whitespace) only appears once.
    """
    out: list[str] = []
    seen: set[str] = set()
    primary = (os.environ.get(base_env) or "").strip()
    if primary and primary not in seen:
        out.append(primary)
        seen.add(primary)
    for i in range(2, max_keys + 1):
        val = (os.environ.get(f"{base_env}_{i}") or "").strip()
        if val and val not in seen:
            out.append(val)
            seen.add(val)
    return out


# Kept so code written against the old private name keeps working.
_collect_keys = collect_keys


# ── ModelChain ────────────────────────────────────────────────────────────────


class ModelChain(BaseModel):
    """Try models in order with 429-aware backoff and per-model cooldown.

    Drop-in replacement for any single model. Enhancements over a bare
    fallback loop:

    * Dead-model tracking: 401, 403, 404, and decommissioned-400 responses
      permanently skip that instance for the lifetime of this chain object,
      so subsequent calls jump straight past it.
    * Rate pacing: min_interval seconds between outbound calls keeps the
      process under free-tier per-minute ceilings.
    * Think-block stripping: removes <think>...</think> from reasoning-model
      output when strip_think=True (default).
    * Overall deadline: overall_timeout seconds cap across the whole call so
      one slow provider cannot stall the run forever.
    * 429 backoff: exponential back-off for max_retries attempts, then marks
      that model cooling for the retry-after window and moves on.

    Raises RuntimeError when every model has been exhausted.

    Usage::

        from kognios.models.chain import ModelChain, free_tier_chain

        # Simple explicit chain
        chain = ModelChain([GroqModel(), GeminiModel(), AnthropicModel()])

        # Factory that reads keys from env and builds the full pool
        chain = free_tier_chain(preferred="gemini")
        response = chain.complete(messages, system=system_prompt)
    """

    def __init__(
        self,
        models: list[BaseModel],
        min_interval: float = 2.0,
        default_cooldown: float = 65.0,
        max_retries: int = 2,
        max_backoff: float = 30.0,
        overall_timeout: float = 180.0,
        strip_think: bool = True,
    ):
        self.models = models
        self.min_interval = min_interval
        self.default_cooldown = default_cooldown
        self.max_retries = max_retries
        self.max_backoff = max_backoff
        self.overall_timeout = overall_timeout
        self.strip_think = strip_think
        self._cooldown_until: dict[int, float] = {}
        self._dead: set[int] = set()
        self._last_call: float = 0.0

    def _pace(self) -> None:
        gap = time.time() - self._last_call
        if gap < self.min_interval:
            time.sleep(self.min_interval - gap)
        self._last_call = time.time()

    def _parse_retry_after(self, exc: Exception) -> float:
        try:
            headers = exc.response.headers  # type: ignore[attr-defined]
            ra = headers.get("retry-after") or headers.get("Retry-After")
            if ra:
                return max(1.0, float(ra))
        except Exception:
            pass
        return self.default_cooldown

    def _is_rate_limit(self, exc: Exception) -> bool:
        return getattr(exc, "status_code", None) == 429

    def _is_dead_error(self, exc: Exception) -> bool:
        sc = getattr(exc, "status_code", None)
        if sc in (401, 402, 403, 404):
            return True
        if sc == 400:
            msg = str(exc).lower()
            return "decommission" in msg or "not found" in msg
        return False

    def _exhausted(self, last_err: Exception | None) -> RuntimeError:
        if not self.models:
            return RuntimeError(
                "All models in chain exhausted: the chain has no models. free_tier_chain() adds one "
                "model per API key it finds in the environment, so set GROQ_API_KEY (or GEMINI_API_KEY, NVIDIA_API_KEY, "
                "OPENROUTER_API_KEY, TOGETHER_API_KEY, XAI_API_KEY, ANTHROPIC_API_KEY), or OLLAMA_MODELS for a local "
                "Ollama, first."
            )
        return RuntimeError(f"All models in chain exhausted. Last error: {last_err}")

    def _clean(self, text: str) -> str:
        return _strip_think(text) if self.strip_think else text

    def _deadline(self) -> float:
        return (time.time() + self.overall_timeout) if self.overall_timeout else float("inf")

    def complete(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        system: str = "",
        **call_kwargs,
    ) -> ModelResponse:
        deadline = self._deadline()
        last_err: Exception | None = None
        for model in self.models:
            mid = id(model)
            if mid in self._dead:
                continue
            if time.time() > deadline:
                break
            wait = self._cooldown_until.get(mid, 0.0) - time.time()
            if wait > 0:
                if time.time() + wait > deadline:
                    continue
                time.sleep(wait)

            for attempt in range(self.max_retries + 1):
                if time.time() > deadline:
                    break
                self._pace()
                try:
                    resp = model.complete(messages, tools=tools, system=system, **call_kwargs)
                    resp.content = self._clean(resp.content)
                    if not resp.model:
                        resp.model = getattr(model, "model", type(model).__name__)
                    if not resp.content.strip() and not resp.tool_calls:
                        # A response that isn't an error is still not usable
                        # if think-stripping (or the provider itself) left
                        # nothing behind, e.g. a reasoning model that spent
                        # its whole budget on an unclosed <think> block and
                        # never reached the answer. Treat it the same as any
                        # other per-model failure: record it and fall
                        # through to the next model instead of handing back
                        # an empty "success".
                        last_err = RuntimeError(
                            f"{type(model).__name__} returned no usable content "
                            "after cleaning (empty, or reasoning-only)"
                        )
                        break
                    return resp
                except Exception as exc:
                    last_err = exc
                    if self._is_dead_error(exc):
                        self._dead.add(mid)
                        break
                    if self._is_rate_limit(exc):
                        if attempt < self.max_retries:
                            delay = min(
                                1.2 * (2**attempt) + random.uniform(0, 0.4),
                                self.max_backoff,
                            )
                            time.sleep(delay)
                        else:
                            self._cooldown_until[mid] = time.time() + self._parse_retry_after(exc)
                            break
                    else:
                        break

        raise self._exhausted(last_err)

    def stream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        system: str = "",
    ) -> Iterator[ModelChunk]:
        deadline = self._deadline()
        last_err: Exception | None = None
        for model in self.models:
            mid = id(model)
            if mid in self._dead:
                continue
            if time.time() > deadline:
                break
            wait = self._cooldown_until.get(mid, 0.0) - time.time()
            if wait > 0:
                if time.time() + wait > deadline:
                    continue
                time.sleep(wait)
            self._pace()
            try:
                for chunk in model.stream(messages, tools=tools, system=system):
                    if not chunk.model:
                        chunk.model = getattr(model, "model", type(model).__name__)
                    yield chunk
                return
            except Exception as exc:
                last_err = exc
                if self._is_dead_error(exc):
                    self._dead.add(mid)
                elif self._is_rate_limit(exc):
                    self._cooldown_until[mid] = time.time() + self._parse_retry_after(exc)

        raise self._exhausted(last_err)

    async def astream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        system: str = "",
    ) -> AsyncIterator[ModelChunk]:
        import asyncio

        deadline = self._deadline()
        last_err: Exception | None = None
        for model in self.models:
            mid = id(model)
            if mid in self._dead:
                continue
            if time.time() > deadline:
                break
            wait = self._cooldown_until.get(mid, 0.0) - time.time()
            if wait > 0:
                if time.time() + wait > deadline:
                    continue
                await asyncio.sleep(wait)
            try:
                async for chunk in model.astream(messages, tools=tools, system=system):
                    if not chunk.model:
                        chunk.model = getattr(model, "model", type(model).__name__)
                    yield chunk
                return
            except Exception as exc:
                last_err = exc
                if self._is_dead_error(exc):
                    self._dead.add(mid)
                elif self._is_rate_limit(exc):
                    self._cooldown_until[mid] = time.time() + self._parse_retry_after(exc)

        raise self._exhausted(last_err)

    async def acomplete(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        system: str = "",
    ) -> ModelResponse:
        import asyncio

        deadline = self._deadline()
        last_err: Exception | None = None
        for model in self.models:
            mid = id(model)
            if mid in self._dead:
                continue
            if time.time() > deadline:
                break
            wait = self._cooldown_until.get(mid, 0.0) - time.time()
            if wait > 0:
                if time.time() + wait > deadline:
                    continue
                await asyncio.sleep(wait)
            try:
                resp = await model.acomplete(messages, tools=tools, system=system)
                resp.content = self._clean(resp.content)
                if not resp.model:
                    resp.model = getattr(model, "model", type(model).__name__)
                if not resp.content.strip() and not resp.tool_calls:
                    # See the matching comment in complete(): a response
                    # that isn't an error can still be unusable once
                    # think-stripped, and should fall through the same way
                    # a provider error does rather than being returned as
                    # if it were a valid completion.
                    last_err = RuntimeError(
                        f"{type(model).__name__} returned no usable content "
                        "after cleaning (empty, or reasoning-only)"
                    )
                    continue
                return resp
            except Exception as exc:
                last_err = exc
                if self._is_dead_error(exc):
                    self._dead.add(mid)
                elif self._is_rate_limit(exc):
                    self._cooldown_until[mid] = time.time() + self._parse_retry_after(exc)

        raise self._exhausted(last_err)


# ── Factory ───────────────────────────────────────────────────────────────────


def free_tier_chain(
    preferred: str | None = None,
    min_interval: float = 2.0,
    overall_timeout: float = 180.0,
    groq_models: list[str] | None = None,
    gemini_models: list[str] | None = None,
    together_models: list[str] | None = None,
    xai_models: list[str] | None = None,
    cerebras_models: list[str] | None = None,
    mistral_models: list[str] | None = None,
    openrouter_models: list[str] | None = None,
    nvidia_models: list[str] | None = None,
    anthropic_models: list[str] | None = None,
    ollama_models: list[str] | None = None,
    remote_ollama_models: list[str] | None = None,
    paid: bool = True,
    **model_kwargs,
) -> ModelChain:
    """Build a ModelChain with free-tier providers first, paid providers last.

    Reads GROQ_API_KEY, GROQ_API_KEY_2, ..., GROQ_API_KEY_N from env and
    similarly for GEMINI, TOGETHER, XAI, ANTHROPIC. Creates one model instance
    per (key, model_name) pair so each has its own cooldown bucket: a 429
    on key1/model-A does not block key2/model-A.

    Default provider order: Groq -> Cerebras -> OpenRouter -> Gemini -> NVIDIA -> Mistral ->
    Together -> xAI -> Anthropic -> Ollama. OpenRouter's free GLM 5.3 is the strongest free model
    that answers quickly (a 30k-token request with tools in 3-10 s), but only 50 requests a day,
    after which its 429s pass requests on to Gemini. NVIDIA (NVIDIA_API_KEY) has strong models
    too, but they queue, so it comes after Gemini. Cerebras and Mistral are paid or trial-only now,
    so they only join when their keys are set. Each provider's model list can be replaced with a comma-separated
    <PROVIDER>_MODELS env var (GROQ_MODELS, GEMINI_MODELS, CEREBRAS_MODELS, ...).
    Pass preferred="gemini" to promote that provider to the front.

    Ollama is the local, keyless last resort: its models come from ollama_models
    or the comma-separated OLLAMA_MODELS env var (none by default), served from
    OLLAMA_BASE_URL (default http://localhost:11434/v1). With no API keys at all,
    a chain with Ollama models still answers. paid=False leaves Anthropic out.

    A second Ollama on another machine, such as a laptop with a GPU, goes first when
    OLLAMA_REMOTE_URL is set: its models come from remote_ollama_models or
    OLLAMA_REMOTE_MODELS. It fails fast while that machine is off, so the rest of the chain
    answers as before. OLLAMA_REMOTE_FIRST=0 puts it just before the local Ollama instead.

    This is a quality tradeoff, not just a cost optimization: the free-tier
    providers rarely error or rate-limit on typical workloads, so they end
    up serving the large majority of requests even with Anthropic present
    later in the chain. Fine for high-volume or low-stakes generation;
    pass preferred="anthropic" for anything where output quality matters
    more than the marginal cost of a paid call. Check ModelResponse.model
    (or ModelChunk.model) on what comes back if you want to confirm which
    provider actually answered rather than assuming.

    Extra keyword arguments (e.g. max_tokens=400, temperature=0.25) are
    forwarded to every model constructor.
    """
    from .groq import GroqModel
    from .gemini import GeminiModel
    from .together import TogetherModel
    from .xai import XAIModel
    from .cerebras import CerebrasModel
    from .mistral import MistralModel
    from .openrouter import OpenRouterModel
    from .nvidia import NvidiaModel

    def _pool(explicit, env, default):
        """An explicit list, else a comma-separated <PROVIDER>_MODELS env var, else the default."""
        if explicit:
            return explicit
        listed = [m.strip() for m in os.environ.get(env, "").split(",") if m.strip()]
        return listed or default

    from .anthropic import AnthropicModel
    from .ollama import OllamaModel, RemoteOllamaModel

    if ollama_models is None:
        ollama_models = [
            m.strip() for m in os.environ.get("OLLAMA_MODELS", "").split(",") if m.strip()
        ]

    remote_url = os.environ.get("OLLAMA_REMOTE_URL", "").strip()
    if remote_ollama_models is None:
        remote_ollama_models = (
            [m.strip() for m in os.environ.get("OLLAMA_REMOTE_MODELS", "").split(",") if m.strip()]
            if remote_url
            else []
        )

    groq_pool = _pool(groq_models, "GROQ_MODELS", _GROQ_MODELS)
    gemini_pool = _pool(gemini_models, "GEMINI_MODELS", _GEMINI_MODELS)
    together_pool = _pool(together_models, "TOGETHER_MODELS", _TOGETHER_MODELS)
    xai_pool = _pool(xai_models, "XAI_MODELS", _XAI_MODELS)
    anthropic_pool = _pool(anthropic_models, "ANTHROPIC_MODELS", _ANTHROPIC_MODELS)

    # Fastest first: Groq and Cerebras answer in well under a second but cap request size on their
    # free tiers. OpenRouter's GLM 5.3 is the strongest that still answers in seconds; Gemini takes
    # what its daily cap leaves. NVIDIA's big models queue, so they come after.
    provider_order = [
        "groq",
        "cerebras",
        "openrouter",
        "gemini",
        "nvidia",
        "mistral",
        "together",
        "xai",
        "anthropic",
        "ollama",
    ]
    if remote_ollama_models:
        if os.environ.get("OLLAMA_REMOTE_FIRST", "1").strip().lower() in ("0", "false", "no"):
            provider_order.insert(provider_order.index("ollama"), "ollama_remote")
        else:
            provider_order.insert(0, "ollama_remote")
    if not paid:
        provider_order.remove("anthropic")
    if preferred and preferred in provider_order:
        provider_order = [preferred] + [p for p in provider_order if p != preferred]

    models: list[BaseModel] = []
    for provider in provider_order:
        if provider == "groq":
            for key in collect_keys("GROQ_API_KEY"):
                for name in groq_pool:
                    models.append(GroqModel(model=name, api_key=key, **model_kwargs))
        elif provider == "gemini":
            for key in collect_keys("GEMINI_API_KEY"):
                for name in gemini_pool:
                    models.append(GeminiModel(model=name, api_key=key, **model_kwargs))
        elif provider == "together":
            for key in collect_keys("TOGETHER_API_KEY"):
                for name in together_pool:
                    models.append(TogetherModel(model=name, api_key=key, **model_kwargs))
        elif provider == "cerebras":
            for key in collect_keys("CEREBRAS_API_KEY"):
                for name in _pool(cerebras_models, "CEREBRAS_MODELS", _CEREBRAS_MODELS):
                    models.append(CerebrasModel(model=name, api_key=key, **model_kwargs))
        elif provider == "mistral":
            for key in collect_keys("MISTRAL_API_KEY"):
                for name in _pool(mistral_models, "MISTRAL_MODELS", _MISTRAL_MODELS):
                    models.append(MistralModel(model=name, api_key=key, **model_kwargs))
        elif provider == "openrouter":
            for key in collect_keys("OPENROUTER_API_KEY"):
                for name in _pool(openrouter_models, "OPENROUTER_MODELS", _OPENROUTER_MODELS):
                    models.append(OpenRouterModel(model=name, api_key=key, **model_kwargs))
        elif provider == "nvidia":
            for key in collect_keys("NVIDIA_API_KEY"):
                for name in _pool(nvidia_models, "NVIDIA_MODELS", _NVIDIA_MODELS):
                    models.append(NvidiaModel(model=name, api_key=key, **model_kwargs))
        elif provider == "xai":
            for key in collect_keys("XAI_API_KEY"):
                for name in xai_pool:
                    models.append(XAIModel(model=name, api_key=key, **model_kwargs))
        elif provider == "anthropic":
            for key in collect_keys("ANTHROPIC_API_KEY"):
                for name in anthropic_pool:
                    models.append(AnthropicModel(model=name, api_key=key, **model_kwargs))
        elif provider == "ollama_remote":
            for name in remote_ollama_models:
                models.append(
                    RemoteOllamaModel(model=name, base_url=remote_url or None, **model_kwargs)
                )
        elif provider == "ollama":
            for name in ollama_models:
                models.append(OllamaModel(model=name, **model_kwargs))

    return ModelChain(
        models,
        min_interval=min_interval,
        overall_timeout=overall_timeout,
    )
