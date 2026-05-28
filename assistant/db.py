"""Local SQLite store for conversation history.

Lets the assistant persist every exchange so the user can pick up where they left
off, and (later) so the LLM brain can be given prior context. The DB file lives in
the project root and is gitignored (per-machine, may contain personal data).

Connections are opened per call and closed immediately, which keeps usage safe
across threads.
"""

import datetime
import os
import sqlite3

import config

DB_PATH = os.path.join(config.PROJECT_ROOT, "assistant_data.db")


def _connect():
    return sqlite3.connect(DB_PATH)


def init():
    with _connect() as c:
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS turns (
                id      INTEGER PRIMARY KEY AUTOINCREMENT,
                ts      TEXT NOT NULL,
                role    TEXT NOT NULL,   -- 'user' or 'assistant'
                content TEXT NOT NULL
            )
            """
        )


def log_turn(role: str, content: str):
    with _connect() as c:
        c.execute(
            "INSERT INTO turns (ts, role, content) VALUES (?, ?, ?)",
            (datetime.datetime.now().isoformat(timespec="seconds"), role, content),
        )


def recent_turns(limit: int = 20):
    """Return up to `limit` most recent turns, oldest-first, as (role, content, ts)."""
    with _connect() as c:
        rows = c.execute(
            "SELECT role, content, ts FROM turns ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return list(reversed(rows))


def first_turn_of(role: str) -> str | None:
    """Earliest message ever stored for the given role ('user' or 'assistant')."""
    with _connect() as c:
        row = c.execute(
            "SELECT content FROM turns WHERE role = ? ORDER BY id ASC LIMIT 1", (role,)
        ).fetchone()
    return row[0] if row else None


def last_turn_of(role: str) -> str | None:
    """Most recent message stored for the given role."""
    with _connect() as c:
        row = c.execute(
            "SELECT content FROM turns WHERE role = ? ORDER BY id DESC LIMIT 1", (role,)
        ).fetchone()
    return row[0] if row else None
