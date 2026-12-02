"""Every condition looked at, the findings kept, and how each has done since.

Try enough conditions and one will look strong by chance. Two things guard
against being fooled by that:

- Looks are counted. Each condition studied, from the page, the command line or
  Ask, is noted here. A finding records how many different conditions were looked
  at since the finding before it: the search it is the best of.
- A finding is judged on what came after. It keeps the condition exactly as it
  was, the result as it stood, and the last close its discoverer had seen. "Since
  found" studies the same condition on month ends after that close only: months
  that could not have shaped it.

Unlike the Track record, the months since are worked out from the lake each time,
not stored: what is fixed is the condition and the date, which is what keeps the
later months honest. Kept in <data dir>/findings.db.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..research.runs import code_version
from . import study
from .measures import Panel

SCHEMA = """
CREATE TABLE IF NOT EXISTS looks (
    id        INTEGER PRIMARY KEY,
    key       TEXT NOT NULL,     -- the same for every way of asking the same thing
    condition TEXT NOT NULL,
    among     TEXT NOT NULL,
    entered   INTEGER NOT NULL,
    horizon   INTEGER NOT NULL,
    source    TEXT NOT NULL,     -- web, cli, ask or scan
    looked_at TEXT NOT NULL,
    through   TEXT NOT NULL,     -- the last close in the data
    months    INTEGER,
    gap       REAL,
    t         REAL
);
CREATE INDEX IF NOT EXISTS looks_key ON looks (key);
CREATE TABLE IF NOT EXISTS findings (
    id           INTEGER PRIMARY KEY,
    name         TEXT NOT NULL UNIQUE,
    note         TEXT NOT NULL,
    condition    TEXT NOT NULL,
    among        TEXT NOT NULL,
    entered      INTEGER NOT NULL,
    horizon      INTEGER NOT NULL,
    found_at     TEXT NOT NULL,
    seen_through TEXT NOT NULL,   -- the last close in the data when it was found
    looks        INTEGER NOT NULL,  -- different conditions looked at since the finding before
    look_id      INTEGER NOT NULL,  -- the latest look when it was found: later ones count anew
    result       TEXT NOT NULL,   -- JSON: the study as it stood
    code_version TEXT,
    active       INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS relations (
    key          TEXT PRIMARY KEY,  -- what leads what, or which input pays where
    kind         TEXT NOT NULL,     -- leads or where
    what         TEXT NOT NULL,     -- in words
    found_at     TEXT NOT NULL,     -- the first scan it passed
    seen_through TEXT NOT NULL,     -- the last close in the data then
    tried        INTEGER NOT NULL,  -- pairs that scan tried
    by_chance    REAL,              -- pairs a scrambled scan passed, on average
    t_first      REAL,
    t_second     REAL,
    last_scan    TEXT NOT NULL,     -- the latest scan that tried it
    passing      INTEGER NOT NULL,  -- whether it passed then
    scans        INTEGER NOT NULL DEFAULT 1,  -- scans since it was found
    passed       INTEGER NOT NULL DEFAULT 1   -- of which it passed
);
"""


def path(data_dir: Path) -> Path:
    return data_dir / "findings.db"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect(data_dir: Path):
    data_dir.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path(data_dir), timeout=30)
    con.row_factory = sqlite3.Row
    try:
        con.executescript(SCHEMA)
        with con:
            yield con
    finally:
        con.close()


# ---------------------------------------------------------------- looks


def note_look(data_dir: Path, result: study.Result, source: str) -> int:
    """Count a study that was run. Returns how many different conditions have been
    looked at since the last finding, this one included."""
    spec, s = result.spec, result.summary
    if spec.since or spec.until:  # a part of the history is the same look as the whole
        return looks_since_last(data_dir, spec.key())
    with connect(data_dir) as con:
        con.execute(
            "INSERT INTO looks (key, condition, among, entered, horizon, source, looked_at, "
            "through, months, gap, t) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (spec.key(), spec.condition.strip(), spec.among.strip(), int(spec.entered),
             spec.horizon, source, _now(), s["through"], s["months"], s["gap"], s["t"]))
    return looks_since_last(data_dir)


def looks_since_last(data_dir: Path, including: str | None = None) -> int:
    """Different conditions looked at since the latest finding was recorded."""
    if not path(data_dir).exists():
        return 1 if including else 0
    with connect(data_dir) as con:
        last = con.execute("SELECT COALESCE(max(look_id), 0) FROM findings").fetchone()[0]
        keys = {r[0] for r in con.execute("SELECT DISTINCT key FROM looks WHERE id > ?", (last,))}
    if including:
        keys.add(including)
    return len(keys)


def looks(data_dir: Path, limit: int = 50) -> pd.DataFrame:
    """The latest conditions looked at, newest first."""
    columns = ["looked_at", "source", "condition", "among", "entered", "horizon", "months",
               "gap", "t"]
    if not path(data_dir).exists():
        return pd.DataFrame(columns=columns)
    with connect(data_dir) as con:
        rows = con.execute(f"SELECT {', '.join(columns)} FROM looks ORDER BY id DESC LIMIT ?",
                           (limit,)).fetchall()
    return pd.DataFrame([dict(r) for r in rows], columns=columns)


# ---------------------------------------------------------------- findings


def save(data_dir: Path, name: str, note: str, result: study.Result) -> int:
    """Keep a study as a finding, with the number of looks it is the best of."""
    name = name.strip()
    if not name:
        raise ValueError("a finding needs a name")
    spec = result.spec
    if spec.since or spec.until:
        raise ValueError("a finding is recorded from a study of the whole history, not a "
                         "part of it")
    if not result.summary["months"]:
        raise ValueError("there is nothing to record: no month had enough stocks to compare")
    count = looks_since_last(data_dir, spec.key())
    with connect(data_dir) as con:
        if con.execute("SELECT 1 FROM findings WHERE name = ?", (name,)).fetchone():
            raise ValueError(f"there is already a finding called {name!r}")
        latest = con.execute("SELECT COALESCE(max(id), 0) FROM looks").fetchone()[0]
        return con.execute(
            "INSERT INTO findings (name, note, condition, among, entered, horizon, found_at, "
            "seen_through, looks, look_id, result, code_version) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (name, note.strip(), spec.condition.strip(), spec.among.strip(), int(spec.entered),
             spec.horizon, _now(), result.summary["through"], count, latest,
             json.dumps(result.record()), code_version())).lastrowid


def findings(data_dir: Path, active_only: bool = False) -> list[dict]:
    if not path(data_dir).exists():
        return []
    with connect(data_dir) as con:
        rows = con.execute("SELECT * FROM findings "
                           + ("WHERE active = 1 " if active_only else "")
                           + "ORDER BY id").fetchall()
    return [{**dict(r), "entered": bool(r["entered"]), "result": json.loads(r["result"])}
            for r in rows]


def finding(data_dir: Path, name: str) -> dict:
    for f in findings(data_dir):
        if f["name"] == name:
            return f
    known = ", ".join(f["name"] for f in findings(data_dir)) or "none recorded yet"
    raise ValueError(f"no finding called {name!r}; findings: {known}")


def drop(data_dir: Path, name: str) -> None:
    """Retire a finding: it stays in the record, marked as dropped, so that giving up
    on what stopped working is on the record too."""
    finding(data_dir, name)
    with connect(data_dir) as con:
        con.execute("UPDATE findings SET active = 0 WHERE name = ?", (name,))


def spec_of(found: dict, since: str | None = None, horizon: int | None = None) -> study.Spec:
    return study.Spec(found["condition"], found["among"], found["entered"],
                      horizon or found["horizon"], since=since)


def since_found(panel: Panel, found: dict, horizon: int | None = None) -> study.Result | None:
    """The finding's condition on month ends after the close it was found at: None while
    there are none yet."""
    seen = pd.Timestamp(found["seen_through"])
    later = panel.dates[panel.dates > seen]
    if len(later) == 0:
        return None
    return study.run(panel, spec_of(found, since=str(later[0].date()), horizon=horizon))


def summary(panel: Panel, data_dir: Path) -> pd.DataFrame:
    """One row per finding: as it stood when found, and on the months since."""
    rows = []
    for f in findings(data_dir):
        was = f["result"]["summary"]
        row = {"finding": f["name"], "found": f["found_at"][:10], "horizon": f["horizon"],
               "looks": f["looks"], "months": was["months"], "gap": was["gap"], "t": was["t"],
               "best_of_p": study.best_of(was.get("p"), f["looks"]),
               "months_since": 0, "gap_since": None, "t_since": None,
               "months_since_1m": 0, "gap_since_1m": None,
               "meeting_now": None, "active": bool(f["active"]), "note": f["note"]}
        try:
            after = since_found(panel, f)
            quick = since_found(panel, f, horizon=1) if after is not None else None
        except ValueError:  # a measure it uses is no longer in the panel
            after = quick = None
        if after is not None:
            s = after.summary
            row.update(months_since=s["months"], gap_since=s["gap"], t_since=s["t"],
                       meeting_now=s["meeting_now"])
        if quick is not None:
            row.update(months_since_1m=quick.summary["months"], gap_since_1m=quick.summary["gap"])
        rows.append(row)
    columns = ["finding", "found", "horizon", "looks", "months", "gap", "t", "best_of_p",
               "months_since", "gap_since", "t_since", "months_since_1m", "gap_since_1m",
               "meeting_now", "active", "note"]
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------- what the scan found


def note_relations(data_dir: Path, kind: str, table: pd.DataFrame, part: dict,
                   through: str) -> int:
    """Keep the relations a scan passed, and mark how the ones found before fared this
    time: a relation that goes on passing as months are added is worth more than one
    that passed once. Returns how many are new."""
    if table.empty:
        return 0
    label = "key" if "key" in table else None
    now, new = _now(), 0
    with connect(data_dir) as con:
        for r in table.to_dict("records"):
            key = r[label] if label else f"{r['input']} | {r['split_on']}"
            what = r.get("what") or f"{r['leads']} before {r['follows']}"
            held = con.execute("SELECT 1 FROM relations WHERE key = ?", (key,)).fetchone()
            if held:
                con.execute(
                    "UPDATE relations SET last_scan = ?, passing = ?, scans = scans + 1, "
                    "passed = passed + ? WHERE key = ? AND last_scan < ?",
                    (now, int(r["passes"]), int(r["passes"]), key, now[:10]))
            elif r["passes"]:
                con.execute(
                    "INSERT INTO relations (key, kind, what, found_at, seen_through, tried, "
                    "by_chance, t_first, t_second, last_scan, passing) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
                    (key, kind, what, now, through, part["tried"], part["by_chance"],
                     float(r["t_first"]), float(r["t_second"]), now))
                new += 1
    return new


def relations(data_dir: Path) -> pd.DataFrame:
    """Every relation a scan has found, the first found first."""
    columns = ["kind", "what", "found_at", "seen_through", "tried", "by_chance", "t_first",
               "t_second", "last_scan", "passing", "scans", "passed", "key"]
    if not path(data_dir).exists():
        return pd.DataFrame(columns=columns)
    with connect(data_dir) as con:
        rows = con.execute(f"SELECT {', '.join(columns)} FROM relations "
                           "ORDER BY found_at, key").fetchall()
    out = pd.DataFrame([dict(r) for r in rows], columns=columns)
    out["passing"] = out["passing"].astype(bool)
    return out
