from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable

_connections: dict[str, sqlite3.Connection] = {}


def get_connection(db_path: str = "kognios.db") -> sqlite3.Connection:
    # Never cache :memory: connections — each caller gets its own isolated DB.
    if db_path == ":memory:":
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        conn.execute("PRAGMA foreign_keys=ON")
        run_migrations(conn)
        return conn
    if db_path not in _connections:
        conn = sqlite3.connect(db_path, check_same_thread=False)
        _retry_while_locked(lambda: conn.execute("PRAGMA journal_mode=WAL"))
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA secure_delete=ON")
        _retry_while_locked(lambda: run_migrations(conn))
        _connections[db_path] = conn
    return _connections[db_path]


def _retry_while_locked(step: Callable[[], object], attempts: int = 50) -> None:
    # Processes opening a new database together can collide. SQLite does not wait on
    # the WAL switch, so retry it here.
    for attempt in range(attempts):
        try:
            step()
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or attempt == attempts - 1:
                raise
            time.sleep(0.1)


def run_migrations(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS long_term_memory (
            key       TEXT PRIMARY KEY,
            value     TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_chunks
            USING fts5(chunk, source UNINDEXED);

        CREATE TABLE IF NOT EXISTS agent_checkpoints (
            run_id     TEXT NOT NULL,
            seq        INTEGER NOT NULL,
            status     TEXT NOT NULL,
            state      TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (run_id, seq)
        );
    """)
    # Add embedding column if it doesn't exist yet
    cols = [r[1] for r in conn.execute("PRAGMA table_info(long_term_memory)").fetchall()]
    if "embedding" not in cols:
        try:
            conn.execute("ALTER TABLE long_term_memory ADD COLUMN embedding BLOB")
        except sqlite3.OperationalError as exc:
            # Another process added it between the check and the ALTER.
            if "duplicate column name" not in str(exc):
                raise
    conn.commit()
