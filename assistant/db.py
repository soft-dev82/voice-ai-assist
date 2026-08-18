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
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS facts (
                id      INTEGER PRIMARY KEY AUTOINCREMENT,
                ts      TEXT NOT NULL,
                key     TEXT,            -- e.g. 'favorite color'; NULL for freeform notes
                content TEXT NOT NULL    -- the value, or the note text
            )
            """
        )
    # Self-heal: strip any tool-call JSON that leaked into history so it can't
    # keep poisoning the model's context on every launch.
    removed = purge_tool_json_turns()
    if removed:
        from assistant.log import log
        log(f"db.init: purged {removed} poisoned tool-call turn(s) from history")


def purge_tool_json_turns() -> int:
    """Delete assistant turns that are raw tool-call JSON which leaked into
    history (from before the salvage fix). Left in place they poison context and
    teach the model to emit JSON instead of talking. Only assistant-role turns
    that look like a bare JSON object with tool-call keys are removed — real
    conversation and all facts are untouched. Returns how many were deleted."""
    with _connect() as c:
        rows = c.execute(
            "SELECT id, content FROM turns WHERE role='assistant'").fetchall()
        bad = []
        for tid, content in rows:
            s = (content or "").strip()
            if s.startswith("{") and s.endswith("}") and any(
                    marker in s for marker in
                    ('"name"', '"parameters"', '"arguments"', '"action"',
                     'tool_call', '"function"')):
                bad.append((tid,))
        if bad:
            c.executemany("DELETE FROM turns WHERE id = ?", bad)
    return len(bad)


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


def search_turns(term: str):
    """User turns whose text contains `term` (oldest-first), as (role, content)."""
    with _connect() as c:
        rows = c.execute(
            "SELECT role, content FROM turns WHERE role='user' AND content LIKE ? "
            "ORDER BY id ASC",
            (f"%{term}%",),
        ).fetchall()
    return rows


# --- facts / explicit memory ---
def save_fact(content: str, key: str | None = None):
    """Store a fact. If `key` is given, it replaces any prior fact with that key."""
    with _connect() as c:
        if key:
            c.execute("DELETE FROM facts WHERE key = ?", (key,))
        c.execute(
            "INSERT INTO facts (ts, key, content) VALUES (?, ?, ?)",
            (datetime.datetime.now().isoformat(timespec="seconds"), key, content),
        )


def delete_fact(key: str) -> int:
    """Remove a stored fact by key. Returns how many rows were deleted."""
    with _connect() as c:
        cur = c.execute("DELETE FROM facts WHERE key = ?", (key,))
        return cur.rowcount


def get_fact(key: str) -> str | None:
    with _connect() as c:
        row = c.execute(
            "SELECT content FROM facts WHERE key = ? ORDER BY id DESC LIMIT 1", (key,)
        ).fetchone()
    return row[0] if row else None


def all_facts():
    """All stored facts, oldest-first, as (key, content)."""
    with _connect() as c:
        rows = c.execute("SELECT key, content FROM facts ORDER BY id ASC").fetchall()
    return rows


def search_facts(term: str):
    """Facts whose key or content contains `term`, as (key, content)."""
    like = f"%{term}%"
    with _connect() as c:
        rows = c.execute(
            "SELECT key, content FROM facts WHERE content LIKE ? OR key LIKE ?",
            (like, like),
        ).fetchall()
    return rows
