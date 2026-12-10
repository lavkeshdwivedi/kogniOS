"""MCP server that gives Claude persistent, local memory backed by Kogni·OS.

Run with ``kognios-mcp`` (stdio). Data stays in one SQLite database, by default
``~/.kognios/claude.db``; set ``KOGNIOS_DB`` to use another path.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from ..knowledge.sqlite_fts import SQLiteKnowledge
from ..memory.long_term import LongTermMemory
from ..storage.sqlite import get_connection

MAX_FACT_CHARS = 4_000
MAX_NOTE_CHARS = 100_000
MAX_LABEL_CHARS = 200
MAX_RECALL_CHARS = 20_000


def default_db_path() -> str:
    home = Path("~/.kognios").expanduser()
    raw = os.environ.get("KOGNIOS_DB")
    if raw:
        path = Path(os.path.expandvars(raw)).expanduser()
        # A relative path would give every project its own memory, so anchor it.
        if not path.is_absolute():
            path = home / path
    else:
        path = home / "claude.db"
    if path.is_dir():
        raise ValueError(f"KOGNIOS_DB must be a file path, but {path} is a directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


def _required(name: str, text: str, limit: int) -> str:
    if not text.strip():
        raise ValueError(f"{name} must not be empty")
    if len(text) > limit:
        raise ValueError(f"{name} is {len(text)} characters; the limit is {limit}")
    return text


def _scrub_deleted_notes(path: str) -> None:
    # PRAGMA secure_delete does not reach the full-text index, which has its own switch.
    conn = get_connection(path)
    try:
        with conn:
            conn.execute(
                "INSERT INTO knowledge_chunks(knowledge_chunks, rank) VALUES ('secure-delete', 1)"
            )
    except sqlite3.OperationalError as exc:
        # SQLite older than 3.42 does not have the option.
        if "locked" in str(exc):
            raise


def build_server(db_path: str | None = None):
    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.types import ToolAnnotations
    except ImportError as exc:
        raise ImportError(
            f"The MCP server needs a current mcp package: pip install 'kognios[mcp]' ({exc})"
        ) from exc

    path = db_path or default_db_path()
    memory = LongTermMemory(path)
    notes = SQLiteKnowledge(path)
    _scrub_deleted_notes(path)
    server = FastMCP("kognios-memory")

    def read_only(title: str) -> ToolAnnotations:
        return ToolAnnotations(title=title, readOnlyHint=True, openWorldHint=False)

    def destructive(title: str) -> ToolAnnotations:
        return ToolAnnotations(
            title=title, readOnlyHint=False, destructiveHint=True, openWorldHint=False
        )

    @server.tool(annotations=destructive("Remember a fact"))
    def remember(key: str, value: str) -> str:
        """Save a short fact under a key. An existing fact with the same key is replaced.

        Use only when the user asks you to remember something.
        """
        _required("key", key, MAX_LABEL_CHARS)
        memory.store(key, _required("value", value, MAX_FACT_CHARS))
        return f"Saved '{key}'."

    @server.tool(annotations=read_only("Recall facts"))
    def recall(key: str = "") -> dict[str, str]:
        """Return the fact stored under key, or all facts when key is empty.

        Use when the user asks what was saved earlier. In a long list, facts that do
        not fit have an empty value (recall them by key), and an entry named
        "(not listed)" says how many more there are.
        """
        if key:
            value = memory.recall(key)
            return {} if value is None else {key: value}
        facts: dict[str, str] = {}
        used = 0
        everything = memory.all_facts()
        for name, value in everything.items():
            used += len(name)
            if used > MAX_RECALL_CHARS:
                facts["(not listed)"] = f"{len(everything) - len(facts)} more facts"
                break
            fits = used + len(value) <= MAX_RECALL_CHARS
            facts[name] = value if fits else ""
            used += len(value) if fits else 0
        return facts

    @server.tool(annotations=destructive("Forget a fact"))
    def forget(key: str) -> str:
        """Delete the fact stored under key. Use only when the user asks you to forget it."""
        if memory.recall(key) is None:
            return f"Nothing saved under '{key}'."
        memory.delete(key)
        return f"Deleted '{key}'."

    @server.tool(annotations=destructive("Save a note"))
    def save_note(label: str, text: str) -> str:
        """Save longer text under a label. A note with the same label is replaced.

        Use only when the user asks you to save it.
        """
        _required("label", label, MAX_LABEL_CHARS)
        _required("text", text, MAX_NOTE_CHARS)
        notes.replace(label, text)
        return f"Saved note '{label}'."

    @server.tool(annotations=read_only("Search notes"))
    def search_notes(query: str, top_k: int = 5) -> list[dict[str, str]]:
        """Search saved notes. All words must appear in the same passage of a note.

        Use when the user asks about something they saved earlier.
        """
        hits = notes.search_words(query, top_k=max(1, min(top_k, 20)))
        return [{"label": label, "text": text} for label, text in hits]

    @server.tool(annotations=destructive("Delete a note"))
    def delete_note(label: str) -> str:
        """Delete the note saved under label. Use only when the user asks for that."""
        if not notes.delete(label):
            return f"No note labelled '{label}'."
        return f"Deleted note '{label}'."

    return server


def main() -> None:
    build_server().run()


if __name__ == "__main__":
    main()
