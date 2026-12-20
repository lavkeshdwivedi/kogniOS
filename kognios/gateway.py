"""OpenAI-compatible gateway in front of a ModelChain.

Anything that speaks the OpenAI Chat Completions API (OpenBot, LangChain, the openai SDK) can point
its base URL here and get kogniOS's free-tier-first fallback, with a local Ollama as the last
resort, behind one address and one key.

    kognios gateway --port 8808 --ollama qwen3:4b
    OPENAI_BASE_URL=http://localhost:8808/v1  OPENAI_API_KEY=<gateway key>

Every model in the chain must speak the OpenAI message format, because requests are passed through
unchanged: Groq, Gemini, Together, xAI and Ollama all do. Anthropic does not, so the CLI leaves it
out unless asked.

Streaming requests are answered from one complete call, sent as a stream of chunks: a fallback
can only happen before the first byte, so the chain finishes first and then streams the result.

Requires: pip install 'kognios[serve]'
"""

import asyncio
import hmac
import json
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
)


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
    """The same answer as server-sent chat.completion.chunk events, ending with [DONE]."""
    cid = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    def event(delta: dict, finish: str | None = None, **extra) -> str:
        body = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "system_fingerprint": resp.model or None,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            **extra,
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


def create_app(chain: BaseModel, api_key: str | None = None, model_name: str = GATEWAY_MODEL):
    """FastAPI app serving GET /v1/models, POST /v1/chat/completions and GET /health.

    With api_key set, every /v1 request must send ``Authorization: Bearer <api_key>``.
    Whatever model a request names, the chain answers; the name is echoed back, and the model that
    actually answered is in ``system_fingerprint`` and the ``x-kognios-model`` header.
    """
    from fastapi import Depends, FastAPI, Header, HTTPException, Request
    from fastapi.responses import JSONResponse, StreamingResponse

    app = FastAPI(title="Kognios gateway", version="1.0")

    def check_key(authorization: str | None = Header(default=None)) -> None:
        if not api_key:
            return
        token = (authorization or "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(token.encode(), api_key.encode()):
            raise HTTPException(status_code=401, detail="invalid API key")

    @app.get("/health")
    def health():
        models = [getattr(m, "model", type(m).__name__) for m in getattr(chain, "models", [chain])]
        return {"status": "ok", "models": models}

    @app.get("/v1/models", dependencies=[Depends(check_key)])
    def list_models():
        return {
            "object": "list",
            "data": [{"id": model_name, "object": "model", "owned_by": "kognios"}],
        }

    @app.post("/v1/chat/completions", dependencies=[Depends(check_key)])
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages") or []
        if not messages:
            raise HTTPException(status_code=400, detail="messages is required")
        tools = body.get("tools") or None
        name = body.get("model") or model_name
        try:
            extras = {k: body[k] for k in _PASS_THROUGH if body.get(k) is not None}
            # complete(), not acomplete(): only the sync path retries 429s and forwards extras.
            resp = await asyncio.to_thread(chain.complete, messages, tools=tools, **extras)
        except Exception as exc:  # every model failed or none is configured
            return JSONResponse(
                status_code=503,
                content={"error": {"message": str(exc), "type": "kognios_chain_exhausted"}},
            )
        headers = {"x-kognios-model": resp.model or ""}
        if body.get("stream"):
            usage = bool((body.get("stream_options") or {}).get("include_usage"))
            return StreamingResponse(
                completion_chunks(resp, name, usage),
                media_type="text/event-stream",
                headers=headers,
            )
        return JSONResponse(completion_body(resp, name), headers=headers)

    return app
