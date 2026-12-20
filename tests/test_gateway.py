"""Tests for the OpenAI-compatible gateway and Ollama in free_tier_chain."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from kognios.gateway import create_app  # noqa: E402
from kognios.models.base import ModelResponse  # noqa: E402
from kognios.models.chain import ModelChain, free_tier_chain  # noqa: E402

MSGS = [{"role": "user", "content": "hi"}]


def _model(name, resp=None, exc=None):
    m = MagicMock()
    m.model = name
    if exc is not None:
        m.complete.side_effect = exc
    else:
        m.complete.return_value = resp
    return m


class _Dead(Exception):
    status_code = 401


def _client(*models, key=None):
    return TestClient(create_app(ModelChain(list(models), min_interval=0), api_key=key))


def test_completion_text():
    c = _client(
        _model("m1", ModelResponse(content="hello", usage={"input_tokens": 3, "output_tokens": 2}))
    )
    r = c.post("/v1/chat/completions", json={"model": "kognios", "messages": MSGS})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "hello"}
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    assert r.headers["x-kognios-model"] == "m1"


def test_tool_calls_round_trip():
    resp = ModelResponse(
        content="", tool_calls=[{"id": "call_1", "name": "get_weather", "input": {"city": "Pune"}}]
    )
    m = _model("m1", resp)
    tools = [
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
    ]
    r = _client(m).post(
        "/v1/chat/completions", json={"messages": MSGS, "tools": tools, "temperature": 0.1}
    )
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    call = choice["message"]["tool_calls"][0]
    assert call["id"] == "call_1" and call["type"] == "function"
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Pune"}
    args, kwargs = m.complete.call_args
    assert args[0] == MSGS and kwargs["tools"] == tools and kwargs["temperature"] == 0.1
    assert "model" not in kwargs


def test_falls_back_past_dead_model():
    dead = _model("dead", exc=_Dead("unauthorized"))
    ok = _model("local", ModelResponse(content="from ollama"))
    r = _client(dead, ok).post("/v1/chat/completions", json={"messages": MSGS})
    assert r.json()["choices"][0]["message"]["content"] == "from ollama"
    assert r.json()["system_fingerprint"] == "local"


def test_exhausted_is_503():
    r = _client(_model("dead", exc=_Dead("unauthorized"))).post(
        "/v1/chat/completions", json={"messages": MSGS}
    )
    assert r.status_code == 503
    assert r.json()["error"]["type"] == "kognios_chain_exhausted"


def test_stream_chunks():
    resp = ModelResponse(content="hi there", tool_calls=[{"id": "c1", "name": "f", "input": {}}])
    r = _client(_model("m1", resp)).post(
        "/v1/chat/completions",
        json={"messages": MSGS, "stream": True, "stream_options": {"include_usage": True}},
    )
    assert r.headers["content-type"].startswith("text/event-stream")
    events = [line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
    assert "".join(d.get("content", "") for d in deltas) == "hi there"
    assert deltas[-1] == {} and chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"
    assert any("tool_calls" in d for d in deltas)
    assert chunks[-1]["choices"] == [] and "usage" in chunks[-1]


def test_api_key_required():
    c = _client(_model("m1", ModelResponse(content="x")), key="s3cret")
    assert c.post("/v1/chat/completions", json={"messages": MSGS}).status_code == 401
    ok = c.post(
        "/v1/chat/completions", json={"messages": MSGS}, headers={"Authorization": "Bearer s3cret"}
    )
    assert ok.status_code == 200
    assert (
        c.get("/v1/models", headers={"Authorization": "Bearer s3cret"}).json()["data"][0]["id"]
        == "kognios"
    )
    assert c.get("/health").status_code == 200


def test_empty_messages_400():
    assert (
        _client(_model("m1", ModelResponse(content="x")))
        .post("/v1/chat/completions", json={})
        .status_code
        == 400
    )


def _clear_keys(monkeypatch):
    for p in ("GROQ", "GEMINI", "TOGETHER", "XAI", "ANTHROPIC"):
        monkeypatch.delenv(f"{p}_API_KEY", raising=False)


def test_free_tier_chain_ollama_last(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a")
    chain = free_tier_chain(groq_models=["gm"], anthropic_models=["am"], ollama_models=["qwen3:4b"])
    assert [m.model for m in chain.models] == ["gm", "am", "qwen3:4b"]
    assert [
        m.model for m in free_tier_chain(groq_models=["gm"], ollama_models=["q"], paid=False).models
    ] == [
        "gm",
        "q",
    ]


def test_free_tier_chain_ollama_from_env_only(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("OLLAMA_MODELS", "qwen3:4b, llama3.2:3b")
    assert [m.model for m in free_tier_chain().models] == ["qwen3:4b", "llama3.2:3b"]
    monkeypatch.delenv("OLLAMA_MODELS")
    assert free_tier_chain().models == []
