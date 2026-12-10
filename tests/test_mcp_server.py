"""Tests for the kognios MCP server."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("mcp")

from kognios.mcp.server import build_server  # noqa: E402


@pytest.fixture
def server(tmp_path):
    return build_server(str(tmp_path / "memory.db"))


async def call(server, tool, **args):
    result = await server.call_tool(tool, args)
    content = result[0] if isinstance(result, tuple) else result
    return "\n".join(c.text for c in content)


async def test_every_tool_is_annotated(server):
    tools = await server.list_tools()
    assert {t.name for t in tools} == {
        "remember",
        "recall",
        "forget",
        "save_note",
        "search_notes",
    }
    for tool in tools:
        assert tool.annotations.title
        assert tool.annotations.readOnlyHint is (tool.name in {"recall", "search_notes"})


async def test_remember_recall_forget(server):
    await call(server, "remember", key="deploy", value="make release")
    assert json.loads(await call(server, "recall", key="deploy")) == {"deploy": "make release"}
    await call(server, "forget", key="deploy")
    assert json.loads(await call(server, "recall", key="deploy")) == {}


async def test_search_survives_fts_syntax(server):
    await call(server, "save_note", text="Notes on claude-duet AND pricing")
    for query in ["claude-duet", 'pricing"', "AND", "(notes)"]:
        assert "claude-duet" in await call(server, "search_notes", query=query)


async def test_note_that_looks_like_a_path_is_stored_literally(server, tmp_path):
    hidden = tmp_path / "hidden.txt"
    hidden.write_text("zebracontents", encoding="utf-8")
    await call(server, "save_note", text=str(hidden))
    assert "zebracontents" not in await call(server, "search_notes", query="hidden")
