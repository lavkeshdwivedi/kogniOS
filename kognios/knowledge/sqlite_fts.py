from __future__ import annotations

from pathlib import Path

from .base import KnowledgeBase
from .loaders import load_text as _load_text_source
from ..storage.sqlite import get_connection

_CHUNK_TOKENS = 512
_OVERLAP_TOKENS = 64
_CHARS_PER_TOKEN = 4


def _chunk(text: str) -> list[str]:
    chunk_size = _CHUNK_TOKENS * _CHARS_PER_TOKEN
    step = (_CHUNK_TOKENS - _OVERLAP_TOKENS) * _CHARS_PER_TOKEN
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        if start + chunk_size >= len(text):
            break
        start += step
    return chunks


class SQLiteKnowledge(KnowledgeBase):
    def __init__(self, db_path: str = "kognios.db"):
        self._conn = get_connection(db_path)
        self._check_fts5()

    def _check_fts5(self) -> None:
        try:
            self._conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS _fts5_probe USING fts5(x)")
        except Exception as exc:
            if "locked" in str(exc):
                raise
            raise RuntimeError(
                "SQLite FTS5 is not available in this Python build. "
                "Install a Python distribution compiled with FTS5 support."
            )

    def load(self, source: str | Path, source_type: str = "text") -> int:
        text = self._fetch(source, source_type)
        chunks = _chunk(text)
        src_label = str(source)[:200]
        with self._conn:
            self._insert(chunks, src_label)
        return len(chunks)

    def replace(self, label: str, text: str) -> int:
        """Store text under label exactly as given, replacing what was there.

        Unlike load, never reads a file or fetches a URL. Every chunk starts with the
        label, so a search can combine the label with words from anywhere in the text.
        """
        chunks = [f"{label}\n{c}" for c in _chunk(text)]
        with self._conn:
            self._conn.execute("DELETE FROM knowledge_chunks WHERE source = ?", (label,))
            self._insert(chunks, label)
        return len(chunks)

    def delete(self, label: str) -> int:
        """Delete every chunk stored under label and return how many there were."""
        with self._conn:
            cur = self._conn.execute("DELETE FROM knowledge_chunks WHERE source = ?", (label,))
        return cur.rowcount

    def _insert(self, chunks: list[str], label: str) -> None:
        self._conn.executemany(
            "INSERT INTO knowledge_chunks(chunk, source) VALUES (?, ?)",
            [(c, label) for c in chunks],
        )

    def search(self, query: str, top_k: int = 5) -> list[str]:
        safe_query = query.replace('"', '""')
        return [chunk for _, chunk in self._match(safe_query, top_k)]

    def search_words(self, text: str, top_k: int = 5) -> list[tuple[str, str]]:
        """Return (label, chunk) pairs containing every word of text, taken literally."""
        # Quoting each word stops FTS5 reading punctuation or AND/OR/NOT as syntax.
        words = [w for w in text.replace("\x00", " ").split() if any(c.isalnum() for c in w)]
        if not words:
            return []
        query = " ".join('"' + w.replace('"', '""') + '"' for w in words)
        return self._match(query, top_k)

    def _match(self, query: str, top_k: int) -> list[tuple[str, str]]:
        return self._conn.execute(
            "SELECT source, chunk FROM knowledge_chunks"
            " WHERE knowledge_chunks MATCH ?"
            " ORDER BY rank LIMIT ?",
            (query, top_k),
        ).fetchall()

    def _fetch(self, source: str | Path, source_type: str) -> str:
        return _load_text_source(source, source_type)
