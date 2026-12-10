"""MCP server that gives Claude persistent, local memory backed by Kogni·OS.

Run with ``kognios-mcp`` (stdio). Data stays in one SQLite file, by default
``~/.kognios/claude.db``; set ``KOGNIOS_DB`` to use another path.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from ..knowledge.sqlite_fts import SQLiteKnowledge
from ..memory.long_term import LongTermMemory


def default_db_path() -> str:
    path = Path(os.environ.get("KOGNIOS_DB") or "~/.kognios/claude.db").expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


def _fts_query(text: str) -> str:
    # FTS5 treats punctuation and uppercase AND/OR/NOT as syntax, so keep plain words only.
    return " ".join(re.findall(r"\w+", text.lower()))


def build_server(db_path: str | None = None):
    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.types import ToolAnnotations
    except ImportError as exc:
        raise ImportError("The MCP server needs the mcp extra: pip install 'kognios[mcp]'") from exc

    path = db_path or default_db_path()
    memory = LongTermMemory(path)
    notes = SQLiteKnowledge(path)
    server = FastMCP("kognios-memory")

    def read_only(title: str) -> ToolAnnotations:
        return ToolAnnotations(title=title, readOnlyHint=True, openWorldHint=False)

    def writes(title: str, destructive: bool) -> ToolAnnotations:
        return ToolAnnotations(
            title=title, readOnlyHint=False, destructiveHint=destructive, openWorldHint=False
        )

    @server.tool(annotations=writes("Remember a fact", destructive=True))
    def remember(key: str, value: str) -> str:
        """Save a fact under a short key. An existing fact with the same key is replaced."""
        if not key.strip():
            raise ValueError("key must not be empty")
        memory.store(key, value)
        return f"Saved '{key}'."

    @server.tool(annotations=read_only("Recall facts"))
    def recall(key: str = "") -> dict[str, str]:
        """Return the fact stored under key, or every saved fact when key is empty."""
        if not key:
            return memory.all_facts()
        value = memory.recall(key)
        return {} if value is None else {key: value}

    @server.tool(annotations=writes("Forget a fact", destructive=True))
    def forget(key: str) -> str:
        """Permanently delete the fact stored under key."""
        if memory.recall(key) is None:
            return f"Nothing saved under '{key}'."
        memory.delete(key)
        return f"Deleted '{key}'."

    @server.tool(annotations=writes("Save a note", destructive=False))
    def save_note(text: str, label: str = "note") -> str:
        """Save longer text so it can be found later with search_notes."""
        if not text.strip():
            raise ValueError("text must not be empty")
        notes.add(text, label)
        return f"Saved note '{label}'."

    @server.tool(annotations=read_only("Search notes"))
    def search_notes(query: str, top_k: int = 5) -> list[str]:
        """Full-text search over saved notes. Every word in the query must match."""
        words = _fts_query(query)
        if not words:
            return []
        return notes.search(words, top_k=max(1, min(top_k, 20)))

    return server


def main() -> None:
    build_server().run()


if __name__ == "__main__":
    main()
