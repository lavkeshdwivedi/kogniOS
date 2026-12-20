"""OpenAI-compatible gateway in front of a ModelChain.

Anything that speaks the OpenAI Chat Completions API (OpenBot, LangChain, the openai SDK) can point
its base URL here and get kogniOS's free-tier-first fallback, with a local Ollama as the last
resort, behind one address and one key.

    kognios gateway --port 8808 --ollama qwen3:4b
    OPENAI_BASE_URL=http://localhost:8808/v1  OPENAI_API_KEY=<gateway key>

Requests are passed through to the first model that accepts them, in the OpenAI format, so every
model in the chain must speak it: Groq, Gemini, Cerebras, Mistral, OpenRouter, Together, xAI and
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
from collections.abc import AsyncIterator, Iterator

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
)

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
                    router.cooling.pop(id(m), None)
                else:
                    router.cooling[id(m)] = time.time() + UNREACHABLE_COOLDOWN
    finally:
        if own:
            await client.aclose()
    return status


def _family(model) -> tuple:
    """Instances that share limits: the same provider and model name, whatever the key."""
    return (type(model).__name__, getattr(model, "model", ""))


async def _create(model, params: dict):
    """One upstream call through the model's own OpenAI client. Patched in tests."""
    return await model._async_client.chat.completions.create(**params)


class _Think:
    """Drops <think>...</think> from streamed text, including a block split across chunks."""

    def __init__(self):
        self.inside = False

    def __call__(self, text: str) -> str:
        out = []
        while text:
            if self.inside:
                end = text.find("</think>")
                if end < 0:
                    return "".join(out)
                text, self.inside = text[end + 8 :], False
            else:
                start = text.find("<think>")
                if start < 0:
                    out.append(text)
                    break
                out.append(text[:start])
                text, self.inside = text[start + 7 :], True
        return "".join(out)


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

    def usable(self, m, size: int) -> bool:
        if id(m) in self.dead or self.cooling.get(id(m), 0) > time.time():
            return False
        if size >= self.too_small.get(_family(m), 1 << 62):
            return False
        limit = getattr(m, "max_prompt_tokens", None)
        if limit is not None and size > limit:
            return False
        return not (_is_local(m) and size > self.local_max_tokens)

    def candidates(self, size: int) -> list:
        return [m for m in self.models if self.usable(m, size)]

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
            self.cooling[id(model)] = time.time() + UNREACHABLE_COOLDOWN
        return f"{getattr(model, 'model', type(model).__name__)}: {code or type(exc).__name__}"


def _params(model, body: dict, stream: bool) -> dict:
    p = {"model": model.model, "messages": body["messages"], "stream": stream}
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


def _chunk_json(chunk, name: str, answered_by: str, think: _Think) -> str | None:
    d = chunk.model_dump(exclude_none=True) if hasattr(chunk, "model_dump") else dict(chunk)
    d["model"] = name
    d["system_fingerprint"] = answered_by
    for choice in d.get("choices") or []:
        delta = choice.get("delta") or {}
        if isinstance(delta.get("content"), str):
            delta["content"] = think(delta["content"])
        delta.pop("reasoning", None)
        delta.pop("reasoning_content", None)
    return f"data: {json.dumps(d)}\n\n"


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
    log = []  # last refusals, for /health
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
        body = await request.json()
        if not body.get("messages"):
            raise HTTPException(status_code=400, detail="messages is required")
        name = body.get("model") or model_name
        stream = bool(body.get("stream"))
        size = estimate_tokens(body["messages"], body.get("tools"))
        tried: list[str] = []

        for model in router.candidates(size):
            if not router.usable(model, size):  # a refusal earlier in this request covers it
                continue
            answered_by = getattr(model, "model", type(model).__name__)
            headers = {"x-kognios-model": answered_by}

            if not hasattr(model, "_async_client"):  # a non-OpenAI adapter
                try:
                    extras = {k: body[k] for k in _PASS_THROUGH if body.get(k) is not None}
                    resp = await asyncio.to_thread(
                        model.complete, body["messages"], tools=body.get("tools"), **extras
                    )
                    resp.model = resp.model or answered_by
                except Exception as exc:
                    tried.append(router.refused(model, exc, size))
                    continue
                if stream:
                    usage = bool((body.get("stream_options") or {}).get("include_usage"))
                    return StreamingResponse(
                        completion_chunks(resp, name, usage),
                        media_type="text/event-stream",
                        headers=headers,
                    )
                return JSONResponse(completion_body(resp, name), headers=headers)

            try:
                upstream = await _create(model, _params(model, body, stream))
                if stream:
                    it = upstream.__aiter__()
                    first = await it.__anext__()  # a refusal arrives before the first chunk
            except StopAsyncIteration:
                tried.append(f"{answered_by}: empty stream")
                continue
            except Exception as exc:
                tried.append(router.refused(model, exc, size))
                log.append({"t": int(time.time()), "size": size, "refused": tried[-1]})
                continue

            if not stream:
                d = upstream.model_dump(exclude_none=True)
                d["model"], d["system_fingerprint"] = name, answered_by
                think = _Think()
                for choice in d.get("choices") or []:
                    msg = choice.get("message") or {}
                    if isinstance(msg.get("content"), str):
                        msg["content"] = think(msg["content"]).strip()
                    msg.pop("reasoning", None)
                    msg.pop("reasoning_content", None)
                return JSONResponse(d, headers=headers)

            async def relay(first=first, it=it, answered_by=answered_by) -> AsyncIterator[str]:
                think = _Think()
                try:
                    yield _chunk_json(first, name, answered_by, think)
                    async for chunk in it:
                        yield _chunk_json(chunk, name, answered_by, think)
                except Exception as exc:  # mid-stream: too late to fall back, so say so
                    err = {"error": {"message": f"{answered_by} stopped: {exc}"}}
                    yield f"data: {json.dumps(err)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(relay(), media_type="text/event-stream", headers=headers)

        return exhausted(size, tried)

    return app
