"""Tests for the kognios MCP server."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys

import pytest

pytest.importorskip("mcp")

from kognios.knowledge.sqlite_fts import _chunk  # noqa: E402
from kognios.mcp.server import build_server, default_db_path  # noqa: E402
from kognios.storage.sqlite import get_connection  # noqa: E402

READ_ONLY = {"recall", "search_notes"}


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "memory.db")


@pytest.fixture
def server(db):
    return build_server(db)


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
        "delete_note",
    }
    for tool in tools:
        assert tool.annotations.title
        assert tool.annotations.readOnlyHint is (tool.name in READ_ONLY)


async def test_remember_recall_forget(server):
    await call(server, "remember", key="deploy", value="make release")
    assert json.loads(await call(server, "recall", key="deploy")) == {"deploy": "make release"}
    await call(server, "forget", key="deploy")
    assert json.loads(await call(server, "recall", key="deploy")) == {}


async def test_recall_all_is_bounded(server):
    for i in range(20):
        await call(server, "remember", key=f"k{i}", value="x" * 4000)
    assert len(await call(server, "recall")) < 25_000


async def test_oversized_fact_is_rejected(server):
    with pytest.raises(Exception, match="limit"):
        await call(server, "remember", key="big", value="x" * 5000)


async def test_note_replace_and_delete(server):
    await call(server, "save_note", label="roadmap", text="ship in spring")
    await call(server, "save_note", label="roadmap", text="ship in summer")
    found = await call(server, "search_notes", query="roadmap")
    assert "summer" in found and "spring" not in found
    await call(server, "delete_note", label="roadmap")
    assert "summer" not in await call(server, "search_notes", query="roadmap")


async def test_search_survives_fts_syntax(server):
    await call(server, "save_note", label="n", text="Notes on claude-duet AND pricing")
    for query in ["claude-duet", 'pricing"', "AND", "(notes)"]:
        assert "claude-duet" in await call(server, "search_notes", query=query)


async def test_search_keeps_non_ascii_words_whole(server):
    await call(server, "save_note", label="a", text="İstanbul office address")
    await call(server, "save_note", label="b", text="क्या तुम बाहर हो")
    assert "office" in await call(server, "search_notes", query="İstanbul")
    assert "क्या" not in await call(server, "search_notes", query="किताब")


async def test_note_that_looks_like_a_path_is_stored_literally(server, tmp_path):
    hidden = tmp_path / "hidden.txt"
    hidden.write_text("zebracontents", encoding="utf-8")
    await call(server, "save_note", label="p", text=str(hidden))
    assert "zebracontents" not in await call(server, "search_notes", query="hidden")


async def test_failed_write_does_not_wedge_the_connection(server, db):
    conn = get_connection(db)
    conn.execute("PRAGMA busy_timeout=100")
    other = sqlite3.connect(db)
    other.execute("BEGIN IMMEDIATE")
    with pytest.raises(Exception, match="locked"):
        await call(server, "remember", key="a", value="1")
    other.rollback()
    other.close()
    assert not conn.in_transaction
    await call(server, "remember", key="a", value="1")


def test_processes_can_create_the_database_together(tmp_path):
    code = "import sys; from kognios.mcp.server import build_server; build_server(sys.argv[1])"
    for round_ in range(3):
        db = str(tmp_path / f"{round_}.db")
        procs = [
            subprocess.Popen([sys.executable, "-c", code, db], stderr=subprocess.PIPE)
            for _ in range(3)
        ]
        for proc in procs:
            _, err = proc.communicate(timeout=120)
            assert proc.returncode == 0, err.decode()


def test_relative_db_path_is_anchored_to_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("KOGNIOS_DB", "other.db")
    assert default_db_path() == str(tmp_path / ".kognios" / "other.db")


def test_short_tail_does_not_make_a_duplicate_chunk():
    assert len(_chunk("x" * 2048)) == 1
    assert len(_chunk("x" * 2049)) == 2


@pytest.mark.parametrize(
    "path",
    [
        "agent.Agent",
        "models.anthropic.AnthropicModel",
        "models.chain.ModelChain",
        "knowledge.numpy_vector.NumpyVectorKnowledge",
        "storage.sqlite.get_connection",
        "tools.registry.tool",
        "memory.long_term.LongTermMemory",
        "checkpoint.Checkpoint",
        "plugins.load_plugins",
    ],
)
def test_submodules_are_reachable_after_bare_import(path):
    subprocess.run([sys.executable, "-c", f"import kognios; kognios.{path}"], check=True)


async def test_recall_says_when_facts_are_left_out(server):
    for i in range(300):
        await call(server, "remember", key=f"key-{i:03d}-" + "k" * 100, value="v")
    assert "more facts" in await call(server, "recall")


async def test_label_matches_words_deep_in_a_long_note(server):
    await call(server, "save_note", label="zanzibar", text="filler " * 800 + "needle")
    assert "needle" in await call(server, "search_notes", query="zanzibar needle")
    assert await call(server, "search_notes", query="\x00") == ""


async def test_deleted_note_leaves_no_trace_in_the_file(server, db):
    if sqlite3.sqlite_version_info < (3, 42):
        pytest.skip("FTS5 secure-delete needs SQLite 3.42")
    await call(server, "save_note", label="s", text="xylophonequartz")
    await call(server, "delete_note", label="s")
    get_connection(db).execute("PRAGMA wal_checkpoint(TRUNCATE)")
    with open(db, "rb") as f:
        assert b"xylophonequartz" not in f.read()


def test_server_import_does_not_load_model_sdks():
    code = "import sys, kognios.mcp.server; assert not {'anthropic', 'openai'} & set(sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)
