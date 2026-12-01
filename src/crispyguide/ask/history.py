"""Every question asked, with its full answer, and the questions saved as favourites.

One SQLite file, <data dir>/ask/ask.db, readable by its owner only (answers can
name holdings). A history entry keeps what's needed to show the answer again:
the text, each tool call's input, output and tables, and the cost.
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .tools import ToolOutput

SCHEMA_VERSION = 3
# A question's own cost, where only the conversation's running total was kept:
# the total after it, less the total after the question before it.
FILL_QUESTION_COSTS = """
UPDATE asks SET question_cost_cents = cost_cents - coalesce(
    (SELECT max(b.cost_cents) FROM asks b WHERE b.session_id = asks.session_id AND b.id < asks.id),
    0)
WHERE question_cost_cents IS NULL AND cost_cents IS NOT NULL
"""
# The current tables, for a new database.
SCHEMA = """
CREATE TABLE asks (
    id                  INTEGER PRIMARY KEY,
    asked_at            TEXT NOT NULL,
    session_id          TEXT NOT NULL,
    question            TEXT NOT NULL,
    answer              TEXT NOT NULL,
    stop_reason         TEXT NOT NULL,
    cost_cents          INTEGER,  -- the whole conversation so far
    question_cost_cents INTEGER,  -- this question alone, where known
    calls               TEXT NOT NULL,  -- JSON: each tool call with its output and tables
    scheduled           INTEGER NOT NULL DEFAULT 0  -- asked by the scheduler, not a person
);
CREATE INDEX asks_by_session ON asks (session_id, id);
CREATE TABLE favorites (
    id             INTEGER PRIMARY KEY,
    title          TEXT,
    question       TEXT NOT NULL UNIQUE,
    created_at     TEXT NOT NULL,
    schedule       TEXT,  -- when the scheduler asks it (schedule.py); NULL for never
    due_on         TEXT,  -- the last day it fell due
    done_on        TEXT,  -- the due day its last scheduled answer was for
    answered_close TEXT   -- the latest close when the scheduler last asked it
);
"""
# Changes to bring an older database up to date, by the version they arrive in.
MIGRATIONS = {
    3: ["ALTER TABLE asks ADD COLUMN scheduled INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE favorites ADD COLUMN schedule TEXT",
        "ALTER TABLE favorites ADD COLUMN due_on TEXT",
        "ALTER TABLE favorites ADD COLUMN done_on TEXT",
        "ALTER TABLE favorites ADD COLUMN answered_close TEXT"],
}


def path(data_dir: Path) -> Path:
    return data_dir / "ask" / "ask.db"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect(data_dir: Path):
    file = path(data_dir)
    file.parent.mkdir(parents=True, exist_ok=True)
    new = not file.exists()
    if os.name == "posix":
        if new:
            os.close(os.open(file, os.O_CREAT | os.O_WRONLY, 0o600))
        elif file.stat().st_mode & 0o077:
            file.chmod(0o600)
    con = sqlite3.connect(file, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        con.execute("PRAGMA journal_mode = WAL")
        version = con.execute("PRAGMA user_version").fetchone()[0]
        if version < SCHEMA_VERSION:
            if version == 0:
                con.executescript(SCHEMA)
                _import_old_log(con, data_dir)
            else:
                for upgrade in range(version + 1, SCHEMA_VERSION + 1):
                    for statement in MIGRATIONS.get(upgrade, []):
                        con.execute(statement)
            con.execute(FILL_QUESTION_COSTS)  # version 2
            con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            con.commit()
        with con:
            yield con
    finally:
        con.close()


def _import_old_log(con, data_dir: Path) -> None:
    """Bring in history.jsonl, the log kept before this database existed."""
    old = data_dir / "ask" / "history.jsonl"
    if not old.exists():
        return
    for line in old.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        calls = [{"name": t["name"], "input": t.get("input", {}), "is_error": t.get("error", False),
                  "seconds": 0.0, "text": "", "tables": []} for t in r.get("tools", [])]
        con.execute(
            "INSERT INTO asks (asked_at, session_id, question, answer, stop_reason, cost_cents, "
            "calls) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (r["asked_at"], r["session_id"], r["question"], r.get("answer", ""),
             r.get("stop_reason", "end_turn"), r.get("cost_cents"), json.dumps(calls)))
    con.commit()
    old.rename(old.with_name("history.jsonl.imported"))


# ---------------------------------------------------------------- history


def _frame_json(frame: pd.DataFrame) -> str:
    return frame.to_json(orient="split", index=False, date_format="iso")


def _frame(text: str) -> pd.DataFrame:
    return pd.read_json(io.StringIO(text), orient="split")


def record(data_dir: Path, question: str, answer, scheduled: bool = False) -> int:
    """Save an answered question; returns its history id."""
    calls = [
        {"name": c.name, "input": c.input, "is_error": c.output.is_error, "seconds": c.seconds,
         "text": c.output.text,
         "tables": [{"title": t, "frame": _frame_json(f)} for t, f in c.output.tables]}
        for c in answer.calls
    ]
    with connect(data_dir) as con:
        before = con.execute("SELECT max(cost_cents) FROM asks WHERE session_id = ?",
                             (answer.session_id,)).fetchone()[0]
        alone = None
        if answer.cost_cents is not None:
            alone = answer.cost_cents - (before or 0)
        cur = con.execute(
            "INSERT INTO asks (asked_at, session_id, question, answer, stop_reason, cost_cents, "
            "question_cost_cents, calls, scheduled) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (_now(), answer.session_id, question, answer.text, answer.stop_reason,
             answer.cost_cents, alone, json.dumps(calls), int(scheduled)))
        return cur.lastrowid


def entries(data_dir: Path, search: str = "", limit: int = 200) -> list[dict]:
    """Past questions, newest first, without their full answers."""
    with connect(data_dir) as con:
        rows = con.execute(
            "SELECT id, asked_at, session_id, question, stop_reason, cost_cents, "
            "question_cost_cents, scheduled FROM asks WHERE question LIKE ? OR answer LIKE ? "
            "ORDER BY id DESC LIMIT ?",
            (f"%{search}%", f"%{search}%", limit)).fetchall()
    return [dict(r) for r in rows]


def load(data_dir: Path, ask_id: int):
    """A past question and its answer, rebuilt as the Answer the session returned."""
    from .session import Answer, ToolCall  # session imports this module

    with connect(data_dir) as con:
        row = con.execute("SELECT * FROM asks WHERE id = ?", (ask_id,)).fetchone()
    if row is None:
        raise ValueError(f"no question {ask_id} in the history")
    calls = [
        ToolCall(c["name"], c["input"],
                 ToolOutput(c["text"], [(t["title"], _frame(t["frame"])) for t in c["tables"]],
                            c["is_error"]),
                 c["seconds"])
        for c in json.loads(row["calls"])
    ]
    answer = Answer(session_id=row["session_id"], text=row["answer"], calls=calls,
                    stop_reason=row["stop_reason"], cost_cents=row["cost_cents"],
                    ask_id=row["id"])
    return dict(row), answer


def conversation(data_dir: Path, session_id: str) -> list[tuple[str, object]]:
    """Every (question, answer) in one conversation, in order."""
    with connect(data_dir) as con:
        ids = [r[0] for r in con.execute(
            "SELECT id FROM asks WHERE session_id = ? ORDER BY id", (session_id,))]
    return [(row["question"], answer) for row, answer in (load(data_dir, i) for i in ids)]


# ---------------------------------------------------------------- favourites


def favorites(data_dir: Path, scheduled_only: bool = False) -> list[dict]:
    """Saved questions with their last answer, alphabetical by title."""
    with connect(data_dir) as con:
        rows = con.execute(
            "SELECT f.*, a.id AS last_ask_id, a.asked_at AS last_asked_at, "
            "a.scheduled AS last_scheduled FROM favorites f LEFT JOIN asks a "
            "ON a.id = (SELECT max(b.id) FROM asks b WHERE b.question = f.question) "
            + ("WHERE f.schedule IS NOT NULL " if scheduled_only else "")
            + "ORDER BY lower(coalesce(f.title, f.question))").fetchall()
    return [dict(r) for r in rows]


def is_favorite(data_dir: Path, question: str) -> bool:
    with connect(data_dir) as con:
        return con.execute("SELECT 1 FROM favorites WHERE question = ?",
                           (question.strip(),)).fetchone() is not None


def add_favorite(data_dir: Path, question: str, title: str | None = None) -> int:
    """Save a question; saving the same question again returns the existing favourite."""
    question = question.strip()
    if not question:
        raise ValueError("a favourite needs a question")
    with connect(data_dir) as con:
        con.execute("INSERT OR IGNORE INTO favorites (title, question, created_at) "
                    "VALUES (?, ?, ?)", ((title or "").strip() or None, question, _now()))
        return con.execute("SELECT id FROM favorites WHERE question = ?",
                           (question,)).fetchone()[0]


def favorite(data_dir: Path, favorite_id: int) -> dict:
    with connect(data_dir) as con:
        row = con.execute("SELECT * FROM favorites WHERE id = ?", (favorite_id,)).fetchone()
    if row is None:
        raise ValueError(f"no favourite {favorite_id}")
    return dict(row)


def rename_favorite(data_dir: Path, favorite_id: int, title: str) -> None:
    with connect(data_dir) as con:
        con.execute("UPDATE favorites SET title = ? WHERE id = ?",
                    (title.strip() or None, favorite_id))


def remove_favorite(data_dir: Path, favorite_id: int) -> None:
    """Remove a favourite. Its past answers stay in the history."""
    with connect(data_dir) as con:
        con.execute("DELETE FROM favorites WHERE id = ?", (favorite_id,))


def set_schedule(data_dir: Path, favorite_id: int, schedule: str | None) -> None:
    """When the scheduler asks a favourite (a code from schedule.SCHEDULES), or None for never.

    Anything still waiting from the old schedule is dropped; the new one starts at its
    next occurrence, which is today if the scheduler hasn't run yet.
    """
    favorite(data_dir, favorite_id)  # raises if there's no such favourite
    with connect(data_dir) as con:
        con.execute("UPDATE favorites SET schedule = ?, done_on = due_on WHERE id = ?",
                    (schedule, favorite_id))


def mark_due(data_dir: Path, favorite_id: int, day: str) -> None:
    with connect(data_dir) as con:
        con.execute("UPDATE favorites SET due_on = ? WHERE id = ?", (day, favorite_id))


def mark_answered(data_dir: Path, favorite_id: int, close: str) -> None:
    with connect(data_dir) as con:
        con.execute("UPDATE favorites SET done_on = due_on, answered_close = ? WHERE id = ?",
                    (close, favorite_id))
