"""OpenAI-compatible gateway in front of a ModelChain.

Anything that speaks the OpenAI Chat Completions API (OpenBot, LangChain, the openai SDK) can point
its base URL here and get kogniOS's free-tier-first fallback, with a local Ollama as the last
resort, behind one address and one key.

    kognios gateway --port 8808 --ollama qwen3:4b
    OPENAI_BASE_URL=http://localhost:8808/v1  OPENAI_API_KEY=<gateway key>

Requests are passed through to the first model that accepts them, in the OpenAI format, so every
model in the chain must speak it: Groq, Gemini, NVIDIA, Cerebras, Mistral, OpenRouter, Together, xAI and
Ollama all do. A model that cannot (Anthropic, with --paid) is answered through its own adapter.

Streaming is real: the first model that accepts streams straight through, token by token. A fallback
happens only before the first token, so a slow or failing provider costs one quick refusal, never a
silence. The gateway remembers what each model refused:

* 401, 402, 403 and 404 retire that model instance for good (bad key, no credit, no such model);
* 429 cools it down for its Retry-After;
* 413, or a 400 about context length, marks that model too small for requests of that size, for
  every key, so the next big request skips it at once;
* local models (Ollama) are skipped for requests over ``local_max_tokens``, because a CPU reading a
  long prompt takes minutes.

Requires: pip install 'kognios[serve]'
"""

import asyncio
import contextlib
import hmac
import json
import re
import time
import uuid
from collections.abc import Iterator

from .models.base import BaseModel, ModelResponse

GATEWAY_MODEL = "kognios"

# Request fields passed on to whichever model answers. The model name is not: the chain picks it.
_PASS_THROUGH = (
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "seed",
    "tool_choice",
    "parallel_tool_calls",
    "response_format",
    "n",
    "presence_penalty",
    "frequency_penalty",
    "logprobs",
    "top_logprobs",
    "logit_bias",
    "user",
    "reasoning_effort",
)

REFUSALS_KEPT = 50  # /health shows the last ten; older ones are dropped

_CONTEXT_400 = re.compile(r"context|too long|too large|maximum.*tokens|token limit", re.I)


def estimate_tokens(messages: list, tools: list | None) -> int:
    """Rough prompt size: four characters a token, as the providers' own rule of thumb."""
    return (len(json.dumps(messages)) + len(json.dumps(tools or []))) // 4


def _is_local(model) -> bool:
    return type(model).__name__ == "OllamaModel"


UNREACHABLE_COOLDOWN = 30.0
PROBE_EVERY = 15.0


def _unreachable(exc: Exception) -> bool:
    """A connection that never opened or timed out, as opposed to an answer refusing the call."""
    names = {c.__name__ for c in type(exc).__mro__}
    return bool(names & {"APIConnectionError", "APITimeoutError", "ConnectError", "ConnectTimeout"})


def _remote(model) -> bool:
    return hasattr(model, "root_url")


async def probe_remote(router: "Router", client=None) -> dict[str, bool]:
    """Ask each remote Ollama for /api/version; mark it cooling while it doesn't answer."""
    import httpx

    status: dict[str, bool] = {}
    roots: dict[str, list] = {}
    for m in router.models:
        if _remote(m) and id(m) not in router.dead:
            roots.setdefault(m.root_url, []).append(m)
    own = client is None
    client = client or httpx.AsyncClient(timeout=httpx.Timeout(2.0))
    try:
        for root, models in roots.items():
            try:
                up = (await client.get(f"{root}/api/version")).status_code == 200
            except Exception:
                up = False
            status[root] = up
            for m in models:
                if up:
                    router.unreachable.pop(id(m), None)
                else:
                    router.unreachable[id(m)] = time.time() + UNREACHABLE_COOLDOWN
    finally:
        if own:
            await client.aclose()
    return status


def _family(model) -> tuple:
    """Instances that share limits: the same provider and model name, whatever the key."""
    return (type(model).__name__, getattr(model, "model", ""))


async def _create(model, params: dict):
    """One upstream call through the model's own OpenAI client. Patched in tests.

    The SDK's own retries are off: they would sit out a 429's backoff (20 to 30 seconds on a busy
    free model) when the router can cool that model and hand the request to the next one at once.
    """
    client = model._async_client.with_options(max_retries=0)
    return await client.chat.completions.create(**params)


class _Think:
    """Drops <think>...</think> from streamed text, including a block split across chunks.

    A tag split between chunks (``"<thi"`` then ``"nk>"``) is held back until the next chunk says
    whether it was one; ``flush`` hands back held text that turned out to be ordinary.
    """

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self):
        self.inside = False
        self.pending = ""

    def __call__(self, text: str) -> str:
        text, self.pending = self.pending + text, ""
        out = []
        while text:
            tag = self.CLOSE if self.inside else self.OPEN
            at = text.find(tag)
            if at >= 0:
                if not self.inside:
                    out.append(text[:at])
                text, self.inside = text[at + len(tag) :], not self.inside
                continue
            keep = next(
                (
                    k
                    for k in range(min(len(tag) - 1, len(text)), 0, -1)
                    if tag.startswith(text[-k:])
                ),
                0,
            )
            if not self.inside:
                out.append(text[: len(text) - keep])
            self.pending = text[len(text) - keep :]
            break
        return "".join(out)

    def flush(self) -> str:
        rest = "" if self.inside else self.pending
        self.pending = ""
        return rest


class _Thinks(dict):
    """One _Think per choice index, so n > 1 choices don't share state."""

    def __missing__(self, index):
        self[index] = _Think()
        return self[index]


class Router:
    """Picks the model for each request and remembers what each one refused."""

    def __init__(self, chain: BaseModel, local_max_tokens: int = 6000):
        self.models = list(getattr(chain, "models", [chain]))
        self.chain = chain
        self.local_max_tokens = local_max_tokens
        self.dead: set[int] = getattr(chain, "_dead", set())
        self.cooling: dict[int, float] = getattr(chain, "_cooldown_until", {})
        self.too_small: dict[tuple, int] = {}
        self.default_cooldown = getattr(chain, "default_cooldown", 65.0)
        # Separate from cooling (a 429's Retry-After), so a probe that finds a machine up never
        # cuts a rate limit short.
        self.unreachable: dict[int, float] = {}
        # Seconds between two calls to the same model (the chain's min_interval). Per model, so a
        # fallback to another provider never waits.
        self.min_interval = float(getattr(chain, "min_interval", 0) or 0)
        self._last_call: dict[int, float] = {}
        self._pace_lock: asyncio.Lock | None = None

    async def pace(self, m) -> None:
        if self.min_interval <= 0:
            return
        if self._pace_lock is None:
            self._pace_lock = asyncio.Lock()
        async with self._pace_lock:
            wait = self._last_call.get(id(m), 0.0) + self.min_interval - time.monotonic()
            self._last_call[id(m)] = time.monotonic() + max(0.0, wait)
        if wait > 0:
            await asyncio.sleep(wait)

    def usable(self, m, size: int, need: int | None = None) -> bool:
        """size: the prompt; need: the prompt plus the answer asked for, which size limits count."""
        now = time.time()
        if id(m) in self.dead or self.cooling.get(id(m), 0) > now:
            return False
        if self.unreachable.get(id(m), 0) > now:
            return False
        if (need if need is not None else size) >= self.too_small.get(_family(m), 1 << 62):
            return False
        limit = getattr(m, "max_prompt_tokens", None)
        if limit is not None and size > limit:
            return False
        return not (_is_local(m) and size > self.local_max_tokens)

    def candidates(self, size: int, need: int | None = None) -> list:
        return [m for m in self.models if self.usable(m, size, need)]

    def refused(self, model, exc: Exception, size: int) -> str:
        code = getattr(exc, "status_code", None)
        msg = str(exc)
        if code in (401, 402, 403, 404):
            self.dead.add(id(model))
        elif code == 429:
            retry = self.default_cooldown
            try:
                retry = max(1.0, float(exc.response.headers.get("retry-after")))  # type: ignore[attr-defined]
            except Exception:
                pass
            self.cooling[id(model)] = time.time() + retry
        elif code == 413 or (code == 400 and _CONTEXT_400.search(msg)):
            fam = _family(model)
            self.too_small[fam] = min(size, self.too_small.get(fam, 1 << 62))
        elif code is None and _unreachable(exc):
            # A machine that is off or away: skip it until the probe sees it again.
            self.unreachable[id(model)] = time.time() + UNREACHABLE_COOLDOWN
        return f"{getattr(model, 'model', type(model).__name__)}: {code or type(exc).__name__}"


def _params(model, body: dict, stream: bool) -> dict:
    # The model's own defaults first (free_tier_chain(max_tokens=400) and the like), then the request.
    defaults = getattr(model, "kwargs", None) or {}
    p = {k: v for k, v in defaults.items() if k in _PASS_THROUGH}
    p.update({"model": model.model, "messages": body["messages"], "stream": stream})
    if body.get("tools"):
        p["tools"] = body["tools"]
    for k in _PASS_THROUGH:
        if body.get(k) is not None:
            p[k] = body[k]
    if stream and body.get("stream_options"):
        p["stream_options"] = body["stream_options"]
    forced = getattr(model, "reasoning_effort", None)
    if isinstance(forced, str):  # Ollama: answer without thinking
        p["reasoning_effort"] = forced
    return p


def _chunk_dict(chunk, name: str, answered_by: str, thinks: _Thinks) -> dict:
    d = chunk.model_dump(exclude_none=True) if hasattr(chunk, "model_dump") else dict(chunk)
    d["model"] = name
    d["system_fingerprint"] = answered_by
    for choice in d.get("choices") or []:
        delta = choice.get("delta") or {}
        if isinstance(delta.get("content"), str):
            delta["content"] = thinks[choice.get("index", 0)](delta["content"])
        delta.pop("reasoning", None)
        delta.pop("reasoning_content", None)
    return d


def _sse(d: dict) -> str:
    return f"data: {json.dumps(d)}\n\n"


def _says_something(d: dict, key: str) -> bool:
    """Whether a chunk (key "delta") or an answer (key "message") carries anything a caller uses:
    text, a tool call, a refusal, or a content-filter stop."""
    for choice in d.get("choices") or []:
        part = choice.get(key) or {}
        if part.get("content") or part.get("tool_calls") or part.get("refusal"):
            return True
        if choice.get("finish_reason") == "content_filter":
            return True
    return False


def _flush_chunk(thinks: _Thinks, template: dict) -> dict | None:
    """Text a split tag held back at the end of a stream, as one more chunk."""
    rest = {i: t.flush() for i, t in thinks.items()}
    if not any(rest.values()):
        return None
    return {
        **{
            k: template[k]
            for k in ("id", "object", "created", "model", "system_fingerprint")
            if k in template
        },
        "choices": [
            {"index": i, "delta": {"content": text}, "finish_reason": None}
            for i, text in rest.items()
            if text
        ],
    }


# ── Answers for models without an OpenAI client (the --paid Anthropic adapter) ─────────────────


def _tool_calls_out(resp: ModelResponse) -> list[dict]:
    return [
        {
            "id": tc.get("id") or f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": tc["name"], "arguments": json.dumps(tc.get("input") or {})},
        }
        for tc in resp.tool_calls
    ]


def _usage(resp: ModelResponse) -> dict:
    i = int(resp.usage.get("input_tokens", 0) or 0)
    o = int(resp.usage.get("output_tokens", 0) or 0)
    return {"prompt_tokens": i, "completion_tokens": o, "total_tokens": i + o}


def completion_body(resp: ModelResponse, model: str) -> dict:
    """A chat.completion object for a finished ModelResponse."""
    calls = _tool_calls_out(resp)
    message: dict = {"role": "assistant", "content": resp.content or None}
    if calls:
        message["tool_calls"] = calls
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "system_fingerprint": resp.model or None,
        "choices": [
            {"index": 0, "message": message, "finish_reason": "tool_calls" if calls else "stop"}
        ],
        "usage": _usage(resp),
    }


def completion_chunks(
    resp: ModelResponse, model: str, include_usage: bool = False
) -> Iterator[str]:
    """A finished answer as server-sent chat.completion.chunk events, ending with [DONE]."""
    cid = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    def event(delta: dict, finish: str | None = None) -> str:
        body = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "system_fingerprint": resp.model or None,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        return f"data: {json.dumps(body)}\n\n"

    yield event({"role": "assistant", "content": ""})
    if resp.content:
        yield event({"content": resp.content})
    calls = _tool_calls_out(resp)
    if calls:
        yield event({"tool_calls": [{"index": i, **c} for i, c in enumerate(calls)]})
    yield event({}, "tool_calls" if calls else "stop")
    if include_usage:
        body = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": _usage(resp),
        }
        yield f"data: {json.dumps(body)}\n\n"
    yield "data: [DONE]\n\n"


# ── App ───────────────────────────────────────────────────────────────────────────────────────


def create_app(
    chain: BaseModel,
    api_key: str | None = None,
    model_name: str = GATEWAY_MODEL,
    local_max_tokens: int = 6000,
):
    """FastAPI app serving GET /v1/models, POST /v1/chat/completions and GET /health.

    With api_key set, every /v1 request must send ``Authorization: Bearer <api_key>``.
    Whatever model a request names, the chain answers; the name is echoed back, and the model that
    actually answered is in ``system_fingerprint`` and the ``x-kognios-model`` header.
    """
    from fastapi import Depends, FastAPI, Header, HTTPException, Request
    from fastapi.responses import JSONResponse, StreamingResponse

    router = Router(chain, local_max_tokens=local_max_tokens)
    log: list[dict] = []  # last refusals, for /health

    def note(size: int, why: str) -> None:
        log.append({"t": int(time.time()), "size": size, "refused": why})
        del log[:-REFUSALS_KEPT]

    remote_status: dict[str, bool] = {}

    async def probe_loop():
        while True:
            remote_status.update(await probe_remote(router))
            await asyncio.sleep(PROBE_EVERY)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        task = None
        if any(_remote(m) for m in router.models):
            remote_status.update(await probe_remote(router))
            task = asyncio.create_task(probe_loop())
        yield
        if task:
            task.cancel()

    app = FastAPI(title="Kognios gateway", version="1.2", lifespan=lifespan)

    def check_key(authorization: str | None = Header(default=None)) -> None:
        if not api_key:
            return
        token = (authorization or "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(token.encode(), api_key.encode()):
            raise HTTPException(status_code=401, detail="invalid API key")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "models": [getattr(m, "model", type(m).__name__) for m in router.models],
            "retired": len(router.dead),
            "remote_ollama": {root: ("up" if up else "down") for root, up in remote_status.items()},
            "too_small": {f"{k[0]}:{k[1]}": v for k, v in router.too_small.items()},
            "recent_refusals": log[-10:],
        }

    @app.get("/v1/models", dependencies=[Depends(check_key)])
    def list_models():
        return {
            "object": "list",
            "data": [{"id": model_name, "object": "model", "owned_by": "kognios"}],
        }

    def exhausted(size: int, tried: list[str]):
        why = "; ".join(tried[-6:]) or "no model takes a request this size"
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "message": f"No model could take this request (~{size} tokens). {why}",
                    "type": "kognios_chain_exhausted",
                }
            },
        )

    @app.post("/v1/chat/completions", dependencies=[Depends(check_key)])
    async def chat_completions(request: Request):
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="the body is not valid JSON")
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="the body must be a JSON object")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise HTTPException(status_code=400, detail="messages is required")
        name = body.get("model") or model_name
        stream = bool(body.get("stream"))
        size = estimate_tokens(messages, body.get("tools"))
        budget = body.get("max_completion_tokens") or body.get("max_tokens") or 0
        need = size + (budget if isinstance(budget, int) else 0)
        tried: list[str] = []

        for model in router.candidates(size, need):
            if not router.usable(model, size, need):  # a refusal earlier in this request covers it
                continue
            answered_by = getattr(model, "model", type(model).__name__)
            headers = {"x-kognios-model": answered_by}
            await router.pace(model)

            client = getattr(model, "_async_client", None)
            if client is None or not hasattr(client, "chat"):  # not an OpenAI client (Anthropic)
                try:
                    extras = {k: body[k] for k in _PASS_THROUGH if body.get(k) is not None}
                    extras.pop("n", None)
                    resp = await asyncio.to_thread(
                        model.complete, messages, tools=body.get("tools"), **extras
                    )
                    resp.model = resp.model or answered_by
                except Exception as exc:
                    tried.append(router.refused(model, exc, need))
                    note(size, tried[-1])
                    continue
                if not (resp.content or resp.tool_calls):
                    tried.append(f"{answered_by}: empty answer")
                    continue
                if stream:
                    usage = bool((body.get("stream_options") or {}).get("include_usage"))
                    return StreamingResponse(
                        completion_chunks(resp, name, usage),
                        media_type="text/event-stream",
                        headers=headers,
                    )
                return JSONResponse(completion_body(resp, name), headers=headers)

            thinks = _Thinks()
            held: list[dict] = []  # chunks before the first one that says something
            it = None
            try:
                upstream = await _create(model, _params(model, body, stream))
                if stream:
                    it = upstream.__aiter__()
                    # Commit to this model only once it says something: a role-only or
                    # thinking-only start can still end in nothing, and then the next one answers.
                    while True:
                        d = _chunk_dict(await it.__anext__(), name, answered_by, thinks)
                        held.append(d)
                        if _says_something(d, "delta"):
                            break
            except StopAsyncIteration:
                tried.append(f"{answered_by}: empty answer")
                note(size, tried[-1])
                continue
            except Exception as exc:
                tried.append(router.refused(model, exc, need))
                note(size, tried[-1])
                continue

            if not stream:
                d = upstream.model_dump(exclude_none=True)
                d["model"], d["system_fingerprint"] = name, answered_by
                for choice in d.get("choices") or []:
                    msg = choice.get("message") or {}
                    if isinstance(msg.get("content"), str):
                        think = _Think()
                        msg["content"] = (think(msg["content"]) + think.flush()).strip()
                    msg.pop("reasoning", None)
                    msg.pop("reasoning_content", None)
                if not _says_something(d, "message"):
                    tried.append(f"{answered_by}: empty answer")
                    note(size, tried[-1])
                    continue
                return JSONResponse(d, headers=headers)

            async def relay(held=held, it=it, answered_by=answered_by, thinks=thinks):
                last = held[-1]
                try:
                    for d in held:
                        yield _sse(d)
                    async for chunk in it:
                        last = _chunk_dict(chunk, name, answered_by, thinks)
                        yield _sse(last)
                except Exception as exc:  # mid-stream: too late to fall back, so say so
                    err = {"error": {"message": f"{answered_by} stopped: {exc}"}}
                    yield f"data: {json.dumps(err)}\n\n"
                tail = _flush_chunk(thinks, last)
                if tail:
                    yield _sse(tail)
                yield "data: [DONE]\n\n"

            return StreamingResponse(relay(), media_type="text/event-stream", headers=headers)

        return exhausted(size, tried)

    return app
