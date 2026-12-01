"""The portfolio database: one SQLite file next to the lake.

Holdings are anchored by snapshots: what an account held at a close, with its
cash where known. A broker sync records one every day; without one they are
entered by hand or from a CSV. Trades (synced, or imported from Webull orders
exports) move holdings on from the latest snapshot. A newer snapshot always
wins, which is how drift (transfers, missed trades) gets corrected.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCHEMA_VERSION = 2
# Changes to bring an older database up to SCHEMA_VERSION, keyed by the version
# they create. SCHEMA itself always describes the latest version.
MIGRATIONS = {
    2: ["ALTER TABLE snapshots ADD COLUMN cash REAL"],
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS accounts (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL UNIQUE,
    broker     TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS snapshots (
    id         INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    as_of      TEXT NOT NULL,   -- holdings at the close of this date
    created_at TEXT NOT NULL,
    note       TEXT,
    cash       REAL,            -- USD; NULL if unknown
    UNIQUE (account_id, as_of)
);
CREATE TABLE IF NOT EXISTS snapshot_positions (
    snapshot_id INTEGER NOT NULL REFERENCES snapshots(id) ON DELETE CASCADE,
    symbol      TEXT NOT NULL,
    quantity    REAL NOT NULL,
    cost_basis  REAL,           -- average cost per share, USD; NULL if unknown
    PRIMARY KEY (snapshot_id, symbol)
);
CREATE TABLE IF NOT EXISTS trades (
    id          INTEGER PRIMARY KEY,
    account_id  INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    executed_at TEXT NOT NULL,  -- local exchange time, ISO format
    trade_date  TEXT NOT NULL,
    symbol      TEXT NOT NULL,
    side        TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    quantity    REAL NOT NULL CHECK (quantity > 0),
    price       REAL NOT NULL CHECK (price >= 0),
    fees        REAL NOT NULL DEFAULT 0,
    source      TEXT NOT NULL,
    source_key  TEXT NOT NULL,  -- identifies the row in its source; re-imports skip it
    imported_at TEXT NOT NULL,
    UNIQUE (account_id, source_key)
);
CREATE INDEX IF NOT EXISTS trades_by_date ON trades (account_id, trade_date);
CREATE TABLE IF NOT EXISTS plans (
    id          INTEGER PRIMARY KEY,
    account_id  INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    created_at  TEXT NOT NULL,
    strategy    TEXT NOT NULL,
    params      TEXT NOT NULL,  -- JSON
    signal_date TEXT NOT NULL,
    capital     REAL NOT NULL,
    note        TEXT
);
CREATE TABLE IF NOT EXISTS plan_orders (
    plan_id  INTEGER NOT NULL REFERENCES plans(id) ON DELETE CASCADE,
    symbol   TEXT NOT NULL,
    side     TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    quantity REAL NOT NULL,
    price    REAL NOT NULL,     -- the close the plan was priced at
    PRIMARY KEY (plan_id, symbol)
);
CREATE TABLE IF NOT EXISTS watchlists (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS watchlist_items (
    watchlist_id INTEGER NOT NULL REFERENCES watchlists(id) ON DELETE CASCADE,
    symbol       TEXT NOT NULL,
    added_at     TEXT NOT NULL,
    PRIMARY KEY (watchlist_id, symbol)
);
CREATE TABLE IF NOT EXISTS broker_links (
    account_id     INTEGER NOT NULL UNIQUE REFERENCES accounts(id) ON DELETE CASCADE,
    broker         TEXT NOT NULL,
    external_id    TEXT NOT NULL,  -- the broker's id for the account
    last_synced_at TEXT,
    PRIMARY KEY (broker, external_id)
);
CREATE TABLE IF NOT EXISTS broker_status (
    broker     TEXT PRIMARY KEY,
    checked_at TEXT NOT NULL,
    ok         INTEGER NOT NULL,
    message    TEXT
);
"""


def path(data_dir: Path) -> Path:
    return data_dir / "portfolio.db"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _iso(value) -> str:
    return pd.Timestamp(value).date().isoformat()


@contextmanager
def connect(data_dir: Path):
    """A connection in a transaction: committed on success, rolled back on error."""
    data_dir.mkdir(parents=True, exist_ok=True)
    file = path(data_dir)
    if os.name == "posix":
        # Holdings are personal: owner-only, like .env. SQLite gives its -wal and
        # -shm files the same permissions as the database.
        if not file.exists():
            os.close(os.open(file, os.O_CREAT | os.O_WRONLY, 0o600))
        elif file.stat().st_mode & 0o077:
            file.chmod(0o600)
    con = sqlite3.connect(file, timeout=30)
    try:
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("PRAGMA journal_mode = WAL")  # the web app and the CLI may overlap
        version = con.execute("PRAGMA user_version").fetchone()[0]
        if version < SCHEMA_VERSION:
            if version > 0:  # an existing database: upgrade the tables it has
                for step in range(version + 1, SCHEMA_VERSION + 1):
                    for statement in MIGRATIONS.get(step, []):
                        con.execute(statement)
            con.executescript(SCHEMA)  # creates any tables that are missing
            con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        with con:
            yield con
    finally:
        con.close()


def _frame(con, sql: str, params=()) -> pd.DataFrame:
    return pd.read_sql_query(sql, con, params=params)


def _changed(con) -> None:
    """Count a change, so cached views of the portfolio know to refresh."""
    con.execute("INSERT INTO meta (key, value) VALUES ('revision', 1) "
                "ON CONFLICT (key) DO UPDATE SET value = value + 1")


def revision(data_dir: Path) -> int:
    with connect(data_dir) as con:
        row = con.execute("SELECT value FROM meta WHERE key = 'revision'").fetchone()
    return row[0] if row else 0


# ---------------------------------------------------------------- accounts


def accounts(data_dir: Path) -> pd.DataFrame:
    with connect(data_dir) as con:
        return _frame(con, "SELECT id, name, broker, created_at FROM accounts ORDER BY name")


def create_account(data_dir: Path, name: str, broker: str = "webull") -> int:
    name = name.strip()
    if not name:
        raise ValueError("an account needs a name")
    with connect(data_dir) as con:
        try:
            cur = con.execute(
                "INSERT INTO accounts (name, broker, created_at) VALUES (?, ?, ?)",
                (name, broker, _now()),
            )
        except sqlite3.IntegrityError:
            raise ValueError(f"there is already an account called {name!r}") from None
        _changed(con)
        return cur.lastrowid


def account_id(data_dir: Path, name: str) -> int:
    with connect(data_dir) as con:
        row = con.execute("SELECT id FROM accounts WHERE name = ?", (name,)).fetchone()
    if row is None:
        raise ValueError(f"no account called {name!r}")
    return row[0]


# ---------------------------------------------------------------- snapshots


def save_snapshot(data_dir: Path, account: int, as_of, positions: pd.DataFrame,
                  note: str | None = None, cash: float | None = None) -> int:
    """Replace the account's snapshot for `as_of` with these positions.

    `positions` has columns symbol, quantity and optionally cost_basis.
    """
    rows = positions.copy()
    rows["symbol"] = rows["symbol"].astype(str).str.strip().str.upper()
    rows = rows[rows["symbol"] != ""]
    if rows["symbol"].duplicated().any():
        dupes = ", ".join(sorted(rows.loc[rows["symbol"].duplicated(), "symbol"].unique()))
        raise ValueError(f"symbols listed twice: {dupes}")
    if "cost_basis" not in rows:
        rows["cost_basis"] = None
    with connect(data_dir) as con:
        con.execute("DELETE FROM snapshots WHERE account_id = ? AND as_of = ?",
                    (account, _iso(as_of)))
        snapshot = con.execute(
            "INSERT INTO snapshots (account_id, as_of, created_at, note, cash) "
            "VALUES (?, ?, ?, ?, ?)",
            (account, _iso(as_of), _now(), note, None if cash is None else float(cash)),
        ).lastrowid
        con.executemany(
            "INSERT INTO snapshot_positions (snapshot_id, symbol, quantity, cost_basis) "
            "VALUES (?, ?, ?, ?)",
            [
                (snapshot, r.symbol, float(r.quantity),
                 None if pd.isna(r.cost_basis) else float(r.cost_basis))
                for r in rows.itertuples()
            ],
        )
        _changed(con)
        return snapshot


def snapshots(data_dir: Path, account: int) -> pd.DataFrame:
    """One row per snapshot: id, as_of, note, cash, positions (a count)."""
    with connect(data_dir) as con:
        return _frame(
            con,
            "SELECT s.id, s.as_of, s.note, s.cash, count(p.symbol) AS positions FROM snapshots s "
            "LEFT JOIN snapshot_positions p ON p.snapshot_id = s.id "
            "WHERE s.account_id = ? GROUP BY s.id ORDER BY s.as_of",
            (account,),
        )


def snapshot_positions(data_dir: Path, account: int) -> pd.DataFrame:
    """Every snapshot's positions: as_of, symbol, quantity, cost_basis."""
    with connect(data_dir) as con:
        return _frame(
            con,
            "SELECT s.as_of, p.symbol, p.quantity, p.cost_basis FROM snapshots s "
            "JOIN snapshot_positions p ON p.snapshot_id = s.id "
            "WHERE s.account_id = ? ORDER BY s.as_of, p.symbol",
            (account,),
        )


# ---------------------------------------------------------------- trades


def add_trades(data_dir: Path, account: int, trades: pd.DataFrame, source: str) -> tuple[int, int]:
    """Insert trades, skipping any already imported. Returns (added, already there).

    `trades` has columns executed_at, symbol, side, quantity, price, fees, source_key.
    """
    added = 0
    with connect(data_dir) as con:
        for t in trades.itertuples():
            cur = con.execute(
                "INSERT OR IGNORE INTO trades (account_id, executed_at, trade_date, symbol, "
                "side, quantity, price, fees, source, source_key, imported_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (account, pd.Timestamp(t.executed_at).isoformat(), _iso(t.executed_at),
                 t.symbol, t.side, float(t.quantity), float(t.price), float(t.fees),
                 source, t.source_key, _now()),
            )
            added += cur.rowcount
        if added:
            _changed(con)
    return added, len(trades) - added


def upsert_trades(data_dir: Path, account: int, trades: pd.DataFrame,
                  source: str) -> tuple[int, int]:
    """Insert trades or update ones already recorded. Returns (added, updated).

    For broker syncs, where an order seen part-filled may fill further later.
    """
    added = updated = 0
    with connect(data_dir) as con:
        for t in trades.itertuples():
            row = (pd.Timestamp(t.executed_at).isoformat(), _iso(t.executed_at), t.symbol,
                   t.side, float(t.quantity), float(t.price), float(t.fees))
            existing = con.execute(
                "SELECT executed_at, trade_date, symbol, side, quantity, price, fees FROM trades "
                "WHERE account_id = ? AND source_key = ?", (account, t.source_key)).fetchone()
            if existing is None:
                con.execute(
                    "INSERT INTO trades (account_id, executed_at, trade_date, symbol, side, "
                    "quantity, price, fees, source, source_key, imported_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (account, *row, source, t.source_key, _now()))
                added += 1
            elif tuple(existing) != row:
                con.execute(
                    "UPDATE trades SET executed_at = ?, trade_date = ?, symbol = ?, side = ?, "
                    "quantity = ?, price = ?, fees = ?, imported_at = ? "
                    "WHERE account_id = ? AND source_key = ?",
                    (*row, _now(), account, t.source_key))
                updated += 1
        if added or updated:
            _changed(con)
    return added, updated


def trades(data_dir: Path, account: int) -> pd.DataFrame:
    with connect(data_dir) as con:
        frame = _frame(
            con,
            "SELECT id, executed_at, trade_date, symbol, side, quantity, price, fees, source "
            "FROM trades WHERE account_id = ? ORDER BY executed_at, id",
            (account,),
        )
    frame["executed_at"] = pd.to_datetime(frame["executed_at"])
    frame["trade_date"] = pd.to_datetime(frame["trade_date"])
    return frame


# ---------------------------------------------------------------- broker links


def linked_account(data_dir: Path, broker: str, external_id: str) -> int | None:
    with connect(data_dir) as con:
        row = con.execute("SELECT account_id FROM broker_links WHERE broker = ? AND external_id = ?",
                          (broker, external_id)).fetchone()
    return row[0] if row else None


def link_account(data_dir: Path, account: int, broker: str, external_id: str) -> None:
    with connect(data_dir) as con:
        con.execute("INSERT INTO broker_links (account_id, broker, external_id) VALUES (?, ?, ?)",
                    (account, broker, external_id))
        _changed(con)


def broker_links(data_dir: Path) -> pd.DataFrame:
    """Accounts kept in step by a broker sync: account_id, name, broker, last_synced_at."""
    with connect(data_dir) as con:
        return _frame(
            con,
            "SELECT l.account_id, a.name, l.broker, l.last_synced_at FROM broker_links l "
            "JOIN accounts a ON a.id = l.account_id ORDER BY a.name",
        )


def mark_synced(data_dir: Path, account: int) -> None:
    with connect(data_dir) as con:
        con.execute("UPDATE broker_links SET last_synced_at = ? WHERE account_id = ?",
                    (_now(), account))


def set_broker_status(data_dir: Path, broker: str, ok: bool, message: str | None = None) -> None:
    with connect(data_dir) as con:
        con.execute(
            "INSERT INTO broker_status (broker, checked_at, ok, message) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (broker) DO UPDATE SET checked_at = excluded.checked_at, "
            "ok = excluded.ok, message = excluded.message",
            (broker, _now(), int(ok), message))


def broker_status(data_dir: Path, broker: str) -> dict | None:
    """The outcome of the last sync attempt: checked_at, ok, message."""
    with connect(data_dir) as con:
        row = con.execute("SELECT checked_at, ok, message FROM broker_status WHERE broker = ?",
                          (broker,)).fetchone()
    return {"checked_at": row[0], "ok": bool(row[1]), "message": row[2]} if row else None


# ---------------------------------------------------------------- plans


def save_plan(data_dir: Path, account: int, strategy: str, params: dict, signal_date,
              capital: float, orders: pd.DataFrame, note: str | None = None) -> int:
    """Record a trade list as a plan. `orders` has symbol, side, quantity, price."""
    with connect(data_dir) as con:
        plan = con.execute(
            "INSERT INTO plans (account_id, created_at, strategy, params, signal_date, capital, "
            "note) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (account, _now(), strategy, json.dumps(params), _iso(signal_date), float(capital),
             note),
        ).lastrowid
        con.executemany(
            "INSERT INTO plan_orders (plan_id, symbol, side, quantity, price) VALUES (?, ?, ?, ?, ?)",
            [(plan, o.symbol, o.side, float(o.quantity), float(o.price))
             for o in orders.itertuples()],
        )
        _changed(con)
        return plan


def plans(data_dir: Path, account: int) -> pd.DataFrame:
    with connect(data_dir) as con:
        return _frame(
            con,
            "SELECT id, created_at, strategy, params, signal_date, capital, note FROM plans "
            "WHERE account_id = ? ORDER BY created_at DESC",
            (account,),
        )


def plan_orders(data_dir: Path, plan: int) -> pd.DataFrame:
    with connect(data_dir) as con:
        return _frame(con, "SELECT symbol, side, quantity, price FROM plan_orders "
                           "WHERE plan_id = ? ORDER BY side DESC, symbol", (plan,))


def set_plan_note(data_dir: Path, plan: int, note: str) -> None:
    with connect(data_dir) as con:
        con.execute("UPDATE plans SET note = ? WHERE id = ?", (note, plan))
        _changed(con)


# ---------------------------------------------------------------- watchlists


def watchlists(data_dir: Path) -> pd.DataFrame:
    with connect(data_dir) as con:
        return _frame(con, "SELECT id, name FROM watchlists ORDER BY name")


def create_watchlist(data_dir: Path, name: str) -> int:
    name = name.strip()
    if not name:
        raise ValueError("a watchlist needs a name")
    with connect(data_dir) as con:
        try:
            return con.execute("INSERT INTO watchlists (name) VALUES (?)", (name,)).lastrowid
        except sqlite3.IntegrityError:
            raise ValueError(f"there is already a watchlist called {name!r}") from None


def watchlist_symbols(data_dir: Path, watchlist: int) -> list[str]:
    with connect(data_dir) as con:
        rows = con.execute("SELECT symbol FROM watchlist_items WHERE watchlist_id = ? "
                           "ORDER BY symbol", (watchlist,)).fetchall()
    return [r[0] for r in rows]


def add_to_watchlist(data_dir: Path, watchlist: int, symbols: list[str]) -> None:
    with connect(data_dir) as con:
        con.executemany(
            "INSERT OR IGNORE INTO watchlist_items (watchlist_id, symbol, added_at) VALUES (?, ?, ?)",
            [(watchlist, s.strip().upper(), _now()) for s in symbols if s.strip()],
        )


def remove_from_watchlist(data_dir: Path, watchlist: int, symbols: list[str]) -> None:
    with connect(data_dir) as con:
        con.executemany("DELETE FROM watchlist_items WHERE watchlist_id = ? AND symbol = ?",
                        [(watchlist, s) for s in symbols])
