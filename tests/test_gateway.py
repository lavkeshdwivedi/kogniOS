"""Tests for the OpenAI-compatible gateway and the providers in free_tier_chain."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import kognios.gateway as gw  # noqa: E402
from kognios.models.base import ModelResponse  # noqa: E402
from kognios.models.chain import ModelChain, free_tier_chain  # noqa: E402

MSGS = [{"role": "user", "content": "hi"}]


class Fake:
    """A chain model with an OpenAI client; what it answers is set per test."""

    def __init__(self, model, answer=None, exc=None, chunks=None):
        self.model = model
        self._async_client = object()
        self.answer, self.exc, self.chunks = answer, exc, chunks
        self.calls = []


class OllamaModel(Fake):  # named like the real one, which the router treats as local
    pass


class Dumpable(dict):
    def model_dump(self, exclude_none=True):
        return json.loads(json.dumps(self))


class Err(Exception):
    def __init__(self, code, msg="err"):
        super().__init__(msg)
        self.status_code = code


async def _aiter(items):
    for i in items:
        yield i


@pytest.fixture(autouse=True)
def fake_create(monkeypatch):
    async def create(model, params):
        model.calls.append(params)
        if model.exc:
            raise model.exc
        if params["stream"]:
            return _aiter([Dumpable(c) for c in model.chunks])
        return Dumpable(model.answer)

    monkeypatch.setattr(gw, "_create", create)


def _answer(text, calls=None):
    msg = {"role": "assistant", "content": text}
    if calls:
        msg["tool_calls"] = calls
    return {
        "id": "x",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }


def _chunk(content=None, finish=None, **delta):
    if content is not None:
        delta["content"] = content
    return {
        "id": "c",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def _client(*models, key=None, local_max_tokens=6000):
    chain = ModelChain(list(models), min_interval=0)
    return TestClient(
        create_app := gw.create_app(chain, api_key=key, local_max_tokens=local_max_tokens)
    ), create_app


def test_passes_request_through():
    m = Fake("m1", answer=_answer("hello"))
    c, _ = _client(m)
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    r = c.post(
        "/v1/chat/completions",
        json={"model": "kognios", "messages": MSGS, "tools": tools, "temperature": 0.1},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["choices"][0]["message"]["content"] == "hello"
    assert body["model"] == "kognios" and body["system_fingerprint"] == "m1"
    assert r.headers["x-kognios-model"] == "m1"
    sent = m.calls[0]
    assert sent["model"] == "m1" and sent["tools"] == tools and sent["temperature"] == 0.1


def test_streams_from_first_model_and_strips_think():
    chunks = [
        _chunk("", role="assistant"),
        _chunk("<think>plan"),
        _chunk("ning</think>Hi"),
        _chunk(" there", "stop"),
    ]
    c, _ = _client(Fake("m1", chunks=chunks))
    r = c.post("/v1/chat/completions", json={"messages": MSGS, "stream": True})
    events = [line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    text = "".join(json.loads(e)["choices"][0]["delta"].get("content", "") for e in events[:-1])
    assert text == "Hi there"
    assert all(json.loads(e)["system_fingerprint"] == "m1" for e in events[:-1])


def test_falls_back_before_first_token_and_retires_dead():
    dead = Fake("broke", exc=Err(402))
    ok = Fake("good", chunks=[_chunk("ok", "stop")])
    c, _ = _client(dead, ok)
    for _ in range(2):
        r = c.post("/v1/chat/completions", json={"messages": MSGS, "stream": True})
        assert '"ok"' in r.text and r.headers["x-kognios-model"] == "good"
    assert len(dead.calls) == 1  # 402 retired it after the first refusal


def test_too_small_skips_family_for_big_requests_only():
    small_a = Fake("groq-x", exc=Err(413, "Request too large"))
    small_b = Fake("groq-x", exc=Err(413, "Request too large"))  # same model, another key
    big = Fake("roomy", answer=_answer("fine"))
    c, app = _client(small_a, small_b, big)
    huge = [{"role": "user", "content": "x" * 40000}]
    assert (
        c.post("/v1/chat/completions", json={"messages": huge}).json()["choices"][0]["message"][
            "content"
        ]
        == "fine"
    )
    assert len(small_a.calls) == 1 and len(small_b.calls) == 0  # family marked after one refusal
    c.post("/v1/chat/completions", json={"messages": huge})
    assert len(small_a.calls) == 1
    small_a.exc = None
    small_a.answer = _answer("quick")
    assert (
        c.post("/v1/chat/completions", json={"messages": MSGS}).json()["choices"][0]["message"][
            "content"
        ]
        == "quick"
    )


def test_local_skipped_for_big_prompts():
    local = OllamaModel("qwen3:4b", answer=_answer("slow"))
    c, _ = _client(local, local_max_tokens=100)
    r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "y" * 2000}]})
    assert r.status_code == 503 and not local.calls
    assert "tokens" in r.json()["error"]["message"]
    assert (
        c.post("/v1/chat/completions", json={"messages": MSGS}).json()["choices"][0]["message"][
            "content"
        ]
        == "slow"
    )


def test_rate_limit_cools_down():
    limited = Fake("busy", exc=Err(429))
    other = Fake("free", answer=_answer("yes"))
    c, _ = _client(limited, other)
    c.post("/v1/chat/completions", json={"messages": MSGS})
    c.post("/v1/chat/completions", json={"messages": MSGS})
    assert len(limited.calls) == 1


def test_exhausted_is_503():
    c, _ = _client(Fake("dead", exc=Err(401)))
    r = c.post("/v1/chat/completions", json={"messages": MSGS})
    assert r.status_code == 503 and r.json()["error"]["type"] == "kognios_chain_exhausted"


def test_non_openai_adapter_still_works():
    class Adapter:
        model = "claude"

        def complete(self, messages, tools=None, **kw):
            return ModelResponse(
                content="", tool_calls=[{"id": "c1", "name": "f", "input": {"a": 1}}]
            )

    c, _ = _client(Adapter())
    r = c.post("/v1/chat/completions", json={"messages": MSGS, "stream": True})
    assert '"tool_calls"' in r.text and r.text.rstrip().endswith("[DONE]")
    r = c.post("/v1/chat/completions", json={"messages": MSGS})
    call = r.json()["choices"][0]["message"]["tool_calls"][0]
    assert json.loads(call["function"]["arguments"]) == {"a": 1}


def test_api_key_required():
    c, _ = _client(Fake("m1", answer=_answer("x")), key="s3cret")
    assert c.post("/v1/chat/completions", json={"messages": MSGS}).status_code == 401
    ok = c.post(
        "/v1/chat/completions", json={"messages": MSGS}, headers={"Authorization": "Bearer s3cret"}
    )
    assert ok.status_code == 200
    assert c.get("/health").json()["status"] == "ok"


def test_empty_messages_400():
    c, _ = _client(Fake("m1", answer=_answer("x")))
    assert c.post("/v1/chat/completions", json={}).status_code == 400


def _clear_keys(monkeypatch):
    for p in (
        "GROQ",
        "GEMINI",
        "TOGETHER",
        "XAI",
        "ANTHROPIC",
        "CEREBRAS",
        "MISTRAL",
        "OPENROUTER",
    ):
        monkeypatch.delenv(f"{p}_API_KEY", raising=False)
        monkeypatch.delenv(f"{p}_MODELS", raising=False)
    monkeypatch.delenv("OLLAMA_MODELS", raising=False)


def test_free_tier_chain_order(monkeypatch):
    _clear_keys(monkeypatch)
    for p in ("GROQ", "CEREBRAS", "GEMINI", "MISTRAL", "OPENROUTER", "ANTHROPIC"):
        monkeypatch.setenv(f"{p}_API_KEY", "k")
    monkeypatch.setenv("CEREBRAS_MODELS", "cb")
    chain = free_tier_chain(
        groq_models=["g"],
        gemini_models=["ge"],
        mistral_models=["mi"],
        openrouter_models=["or"],
        anthropic_models=["a"],
        ollama_models=["q"],
    )
    assert [m.model for m in chain.models] == ["g", "cb", "ge", "mi", "or", "a", "q"]
    assert "a" not in [m.model for m in free_tier_chain(groq_models=["g"], paid=False).models]


def test_free_tier_chain_ollama_from_env_only(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("OLLAMA_MODELS", "qwen3:4b, llama3.2:3b")
    assert [m.model for m in free_tier_chain().models] == ["qwen3:4b", "llama3.2:3b"]
    monkeypatch.delenv("OLLAMA_MODELS")
    assert free_tier_chain().models == []


# ── A remote Ollama (a GPU laptop that is not always on) ───────────────────────────────────────

_REAL_CREATE = gw._create


class Remote(Fake):
    """A remote Ollama as the router sees it: a root_url to probe and a prompt limit."""

    def __init__(self, model, root_url="http://laptop:11434", max_prompt_tokens=32000, **kw):
        super().__init__(model, **kw)
        self.root_url = root_url
        self.max_prompt_tokens = max_prompt_tokens


def _clear_remote(monkeypatch):
    for v in ("OLLAMA_REMOTE_URL", "OLLAMA_REMOTE_MODELS", "OLLAMA_REMOTE_FIRST", "OLLAMA_MODELS"):
        monkeypatch.delenv(v, raising=False)


def test_unreachable_remote_falls_through_fast_and_is_skipped(monkeypatch):
    """A real RemoteOllamaModel at an address nobody serves: the real openai error, no retries."""
    import time

    from kognios.models.ollama import RemoteOllamaModel

    fake = gw._create

    async def create(model, params):
        if isinstance(model, RemoteOllamaModel):
            return await _REAL_CREATE(model, params)
        return await fake(model, params)

    monkeypatch.setattr(gw, "_create", create)
    remote = RemoteOllamaModel(model="qwen3:8b", base_url="http://127.0.0.1:9")
    ok = Fake("cloud", answer=_answer("from cloud"))
    c, _ = _client(remote, ok)
    started = time.monotonic()
    r = c.post("/v1/chat/completions", json={"messages": MSGS})
    assert time.monotonic() - started < 3
    assert r.headers["x-kognios-model"] == "cloud"
    assert (
        c.get("/health").json()["recent_refusals"][-1]["refused"] == "qwen3:8b: APIConnectionError"
    )
    r = c.post("/v1/chat/completions", json={"messages": MSGS})
    assert r.headers["x-kognios-model"] == "cloud" and len(ok.calls) == 2


def test_remote_answers_first_when_up_and_respects_its_limit():
    remote = Remote("qwen3:8b", answer=_answer("from gpu"), max_prompt_tokens=50)
    cloud = Fake("cloud", answer=_answer("from cloud"))
    c, _ = _client(remote, cloud)
    r = c.post("/v1/chat/completions", json={"messages": MSGS})
    assert r.headers["x-kognios-model"] == "qwen3:8b"
    big = [{"role": "user", "content": "x" * 1000}]
    r = c.post("/v1/chat/completions", json={"messages": big})
    assert r.headers["x-kognios-model"] == "cloud" and len(remote.calls) == 1


def test_probe_marks_remote_down_then_up():
    import asyncio

    import httpx

    remote = Remote("qwen3:8b")
    router = gw.Router(ModelChain([remote, Fake("cloud")], min_interval=0))
    state = {"up": False}

    def handler(request):
        assert request.url.path == "/api/version"
        return httpx.Response(200 if state["up"] else 503, json={"version": "0.13"})

    async def probe():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await gw.probe_remote(router, client)

    assert asyncio.run(probe()) == {"http://laptop:11434": False}
    assert router.candidates(10)[0].model == "cloud"
    state["up"] = True
    assert asyncio.run(probe()) == {"http://laptop:11434": True}
    assert router.candidates(10)[0] is remote


def test_free_tier_chain_puts_remote_ollama_first(monkeypatch):
    _clear_keys(monkeypatch)
    _clear_remote(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("OLLAMA_REMOTE_URL", "http://gpu-laptop:11434")
    monkeypatch.setenv("OLLAMA_REMOTE_MODELS", "qwen3:14b,qwen3:8b")
    monkeypatch.setenv("OLLAMA_MODELS", "qwen3:4b")
    chain = free_tier_chain(groq_models=["g"])
    assert [m.model for m in chain.models] == ["qwen3:14b", "qwen3:8b", "g", "qwen3:4b"]
    first = chain.models[0]
    assert type(first).__name__ == "RemoteOllamaModel"
    assert first.base_url == "http://gpu-laptop:11434/v1" and first.root_url == "http://gpu-laptop:11434"
    assert first._async_client.max_retries == 0 and first._async_client.timeout.connect == 2.0
    monkeypatch.setenv("OLLAMA_REMOTE_FIRST", "0")
    names = [m.model for m in free_tier_chain(groq_models=["g"]).models]
    assert names == ["g", "qwen3:14b", "qwen3:8b", "qwen3:4b"]
    monkeypatch.delenv("OLLAMA_REMOTE_URL")
    assert [m.model for m in free_tier_chain(groq_models=["g"]).models] == ["g", "qwen3:4b"]


def test_ollama_models_are_asked_not_to_think():
    from kognios.models.ollama import OllamaModel as RealOllama
    from kognios.models.ollama import RemoteOllamaModel

    remote = RemoteOllamaModel(model="qwen3:1.7b", base_url="http://laptop:11434")
    assert gw._params(remote, {"messages": MSGS}, False)["reasoning_effort"] == "none"
    assert (
        gw._params(RealOllama(model="qwen3:4b"), {"messages": MSGS}, False)["reasoning_effort"]
        == "none"
    )
    assert "reasoning_effort" not in gw._params(Fake("cloud"), {"messages": MSGS}, False)
