"""Forward tracking: what each strategy picked at each month end, recorded at the time,
and how those picks have done since.

A backtest can end up fitted, knowingly or not, to the history it was tested on. A
pick recorded before its returns exist can't be. Once a month-end close is final
(the next trading day's close is in, and with it the price the backtester trades
at), the scheduler ranks every tracked strategy as of that close and records its
weights. They are never recomputed: later code, models or data can't change them.
Performance replays the recorded weights through the backtester's own simulation:
bought at the close after the signal, drifting with prices, costs on every trade,
a delisted holding kept as cash.

A month is recorded only within RECORD_WINDOW trading days of its trade date; any
later and its returns would already be known. A missed month means the track
didn't rebalance that month.

Stored in <data dir>/track.db.
"""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..portfolio.holdings import Adjuster
from . import backtest, construction, strategies
from .data import BENCHMARK, RISK_FREE, Dataset, as_dates, rebalance_dates, to_returns
from .runs import code_version

RECORD_WINDOW = 3  # trading days after the trade date that a month can still be recorded
DEFAULT_TRACKS = (
    ("stock-factors", "stock-factors", {}),
    ("etf-rotation", "etf-rotation", {}),
    ("ml-stocks xgb_avg", "ml-stocks", {"model": "xgb_avg"}),
    ("ml-stocks xgb", "ml-stocks", {"model": "xgb"}),
    ("ml-stocks ridge", "ml-stocks", {"model": "ridge"}),
)
SCHEMA = """
CREATE TABLE IF NOT EXISTS tracks (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL UNIQUE,
    strategy   TEXT NOT NULL,
    params     TEXT NOT NULL,  -- JSON: every parameter, so a later default can't change it
    created_at TEXT NOT NULL,
    active     INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS entries (
    track_id     INTEGER NOT NULL REFERENCES tracks (id),
    signal_date  TEXT NOT NULL,
    trade_date   TEXT NOT NULL,
    recorded_at  TEXT NOT NULL,
    days_late    INTEGER NOT NULL,  -- closes after the trade date already in when recorded
    code_version TEXT,
    model        TEXT,  -- for model-ranked strategies, when the model was trained
    PRIMARY KEY (track_id, signal_date)
);
CREATE TABLE IF NOT EXISTS picks (
    track_id    INTEGER NOT NULL,
    signal_date TEXT NOT NULL,
    ticker      TEXT NOT NULL,
    weight      REAL NOT NULL,
    PRIMARY KEY (track_id, signal_date, ticker)
);
CREATE TABLE IF NOT EXISTS ranks (
    track_id    INTEGER NOT NULL,
    signal_date TEXT NOT NULL,
    ticker      TEXT NOT NULL,
    rank        INTEGER NOT NULL,
    score       REAL,
    PRIMARY KEY (track_id, signal_date, ticker)
);
"""


def path(data_dir: Path) -> Path:
    return data_dir / "track.db"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _day(value) -> str:
    return str(pd.Timestamp(value).date())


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


# ---------------------------------------------------------------- tracks


def add(data_dir: Path, name: str, strategy: str, params: dict | None = None) -> int:
    """Start tracking a strategy with these parameters (the rest at their defaults)."""
    name = name.strip()
    if not name:
        raise ValueError("a track needs a name")
    made = strategies.from_params(strategy, params or {})
    with connect(data_dir) as con:
        if con.execute("SELECT 1 FROM tracks WHERE name = ?", (name,)).fetchone():
            raise ValueError(f"there is already a track called {name!r}")
        return con.execute(
            "INSERT INTO tracks (name, strategy, params, created_at) VALUES (?, ?, ?, ?)",
            (name, strategy, json.dumps(strategies.params_dict(made)), _now())).lastrowid


def ensure_defaults(data_dir: Path) -> None:
    """Track each strategy at its defaults, ml-stocks under each model, the first time."""
    with connect(data_dir) as con:
        if con.execute("SELECT count(*) FROM tracks").fetchone()[0]:
            return
    for name, strategy, params in DEFAULT_TRACKS:
        add(data_dir, name, strategy, params)


def tracks(data_dir: Path, active_only: bool = False) -> list[dict]:
    if not path(data_dir).exists():
        return []
    with connect(data_dir) as con:
        rows = con.execute(
            "SELECT t.*, count(e.signal_date) AS months, min(e.trade_date) AS since, "
            "max(e.signal_date) AS last_signal FROM tracks t "
            "LEFT JOIN entries e ON e.track_id = t.id "
            + ("WHERE t.active = 1 " if active_only else "")
            + "GROUP BY t.id ORDER BY t.id").fetchall()
    return [{**dict(r), "params": json.loads(r["params"])} for r in rows]


def track(data_dir: Path, name: str) -> dict:
    for t in tracks(data_dir):
        if t["name"] == name:
            return t
    raise ValueError(f"no track called {name!r}")


def stop(data_dir: Path, name: str) -> None:
    """Stop recording new months. The record so far stays."""
    tid = track(data_dir, name)["id"]
    with connect(data_dir) as con:
        con.execute("UPDATE tracks SET active = 0 WHERE id = ?", (tid,))


def entries(data_dir: Path, track_id: int) -> pd.DataFrame:
    with connect(data_dir) as con:
        rows = con.execute(
            "SELECT e.*, (SELECT count(*) FROM picks p WHERE p.track_id = e.track_id "
            "AND p.signal_date = e.signal_date) AS positions FROM entries e "
            "WHERE e.track_id = ? ORDER BY e.signal_date", (track_id,)).fetchall()
    frame = pd.DataFrame([dict(r) for r in rows], columns=[
        "track_id", "signal_date", "trade_date", "recorded_at", "days_late", "code_version",
        "model", "positions"])
    for column in ("signal_date", "trade_date"):
        frame[column] = as_dates(frame[column])
    return frame


def picks(data_dir: Path, track_id: int, signal_date=None) -> pd.DataFrame:
    """Recorded weights: every month's, or one month's."""
    sql = "SELECT signal_date, ticker, weight FROM picks WHERE track_id = ?"
    args: tuple = (track_id,)
    if signal_date is not None:
        sql, args = sql + " AND signal_date = ?", (track_id, _day(signal_date))
    with connect(data_dir) as con:
        frame = pd.DataFrame([dict(r) for r in con.execute(sql + " ORDER BY signal_date, ticker",
                                                             args)],
                             columns=["signal_date", "ticker", "weight"])
    frame["signal_date"] = as_dates(frame["signal_date"])
    return frame


def ranks(data_dir: Path, track_id: int) -> pd.DataFrame:
    with connect(data_dir) as con:
        frame = pd.DataFrame([dict(r) for r in con.execute(
            "SELECT signal_date, ticker, rank, score FROM ranks WHERE track_id = ?",
            (track_id,))], columns=["signal_date", "ticker", "rank", "score"])
    frame["signal_date"] = as_dates(frame["signal_date"])
    return frame


# ---------------------------------------------------------------- recording


def month_end(calendar: pd.DatetimeIndex) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """The latest final month-end close and its trade date: the month-end whose
    next trading day's close is in. None before the first one."""
    signals = rebalance_dates(calendar, "monthly")
    final = [s for s in signals if calendar.get_loc(s) + backtest.TRADE_LAG < len(calendar)]
    if not final:
        return None
    return final[-1], calendar[calendar.get_loc(final[-1]) + backtest.TRADE_LAG]


@dataclass
class Outcome:
    track: str
    status: str  # recorded, already (recorded before), late (outside the window), failed
    detail: str = ""


def record_due(data: Dataset, data_dir: Path, window: int = RECORD_WINDOW) -> list[Outcome]:
    """Record the latest month end for every active track that hasn't got it yet."""
    found = month_end(data.calendar)
    if found is None:
        return []
    signal, trade_date = found
    late = len(data.calendar) - 1 - data.calendar.get_loc(trade_date)
    outcomes = []
    for t in tracks(data_dir, active_only=True):
        if t["last_signal"] and t["last_signal"] >= _day(signal):
            outcomes.append(Outcome(t["name"], "already", _day(signal)))
            continue
        if late > window:
            outcomes.append(Outcome(t["name"], "late", (
                f"{_day(signal)}'s trade date was {late} closes ago; past the {window}-day "
                "window, so this month isn't recorded")))
            continue
        try:
            outcomes.append(_record(data, data_dir, t, signal, trade_date, late))
        except ValueError as exc:
            outcomes.append(Outcome(t["name"], "failed", str(exc)))
    return outcomes


def _record(data, data_dir, t, signal, trade_date, late) -> Outcome:
    strategy = strategies.from_params(t["strategy"], t["params"])
    table = strategy.rank(data, [signal]).get(signal)
    if table is None or table.empty:
        return Outcome(t["name"], "failed", f"nothing eligible on {_day(signal)}")
    previous = pd.Index([])
    if t["last_signal"]:  # held since the last month, on today's tickers
        adjuster = Adjuster(data.corporate_actions())
        held = picks(data_dir, t["id"], t["last_signal"])["ticker"]
        previous = pd.Index([adjuster.resolve(s, t["last_signal"])[0] for s in held])
    weights = construction.target_weights(strategy, data, signal, table, previous)
    if weights.empty:
        return Outcome(t["name"], "failed", f"nothing to hold on {_day(signal)}")
    model = strategy.cache_key(data) if hasattr(strategy, "cache_key") else None
    day = _day(signal)
    scores = table["score"] if "score" in table else pd.Series(float("nan"), index=table.index)
    with connect(data_dir) as con:
        con.execute(
            "INSERT INTO entries (track_id, signal_date, trade_date, recorded_at, days_late, "
            "code_version, model) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (t["id"], day, _day(trade_date), _now(), late, code_version(), model or None))
        con.executemany("INSERT INTO picks VALUES (?, ?, ?, ?)",
                        [(t["id"], day, s, float(w)) for s, w in weights.items()])
        con.executemany(
            "INSERT INTO ranks VALUES (?, ?, ?, ?, ?)",
            [(t["id"], day, s, int(r), None if pd.isna(sc) else float(sc))
             for s, r, sc in zip(table.index, table["rank"], scores.reindex(table.index))])
    return Outcome(t["name"], "recorded", f"{day}: {len(weights)} positions")


def run(settings) -> list[Outcome]:
    """The scheduler's step: make sure the default tracks exist, then record."""
    import logging

    log = logging.getLogger(__name__)
    ensure_defaults(settings.data_dir)
    outcomes = record_due(Dataset(settings.lake), settings.data_dir)
    for o in outcomes:
        if o.status == "recorded":
            log.info("track %s recorded %s", o.track, o.detail)
        elif o.status in ("late", "failed"):
            log.warning("track %s: %s", o.track, o.detail)
    return outcomes


# ---------------------------------------------------------------- performance


@dataclass
class Record:
    track: dict
    entries: pd.DataFrame
    daily: pd.DataFrame | None  # strategy, benchmark, risk_free: from the first trade date
    stats: dict
    holdings: pd.DataFrame  # the latest month's recorded weights, on today's tickers
    forward_ic: pd.DataFrame  # per completed month: rank correlation of score with return


def performance(data: Dataset, data_dir: Path, name: str) -> Record:
    t = track(data_dir, name)
    rows = entries(data_dir, t["id"])
    empty = Record(t, rows, None, {"months": 0}, pd.DataFrame(columns=["ticker", "weight"]),
                   pd.DataFrame(columns=["signal_date", "ic", "stocks"]))
    if rows.empty:
        return empty
    adjuster = Adjuster(data.corporate_actions())
    recorded = picks(data_dir, t["id"])
    recorded["symbol"] = [adjuster.resolve(s, d)[0]
                          for s, d in zip(recorded["ticker"], recorded["signal_date"])]
    calendar, stop_at = data.calendar, data.calendar[-1]
    schedule = []
    for e in rows.itertuples():
        if e.trade_date > stop_at:
            continue
        w = recorded[recorded["signal_date"] == e.signal_date].groupby("symbol")["weight"].sum()
        schedule.append((e.trade_date, w))
    if not schedule:
        return empty
    symbols = sorted(set(recorded["symbol"]))
    returns = to_returns(data.prices(symbols, "closeadj"))
    cost = strategies.from_params(t["strategy"], t["params"]).params.cost_bps
    port, trades = backtest.simulate(returns, schedule, cost, stop_at)
    funds = to_returns(data.fund_prices([BENCHMARK, RISK_FREE]))
    daily = pd.DataFrame({"strategy": port,
                          "benchmark": funds[BENCHMARK].reindex(port.index).fillna(0.0),
                          "risk_free": funds[RISK_FREE].reindex(port.index).fillna(0.0)})
    daily.iloc[0, daily.columns.get_indexer(["benchmark", "risk_free"])] = 0.0  # bought at close

    growth = (1 + daily).prod()
    equity = (1 + daily["strategy"]).cumprod()
    monthly = (1 + daily[["strategy", "benchmark"]]).resample("ME").prod() - 1
    stats = {
        "months": len(schedule),
        "since": _day(schedule[0][0]),
        "days": len(daily) - 1,
        "total_return": growth["strategy"] - 1,
        "spy_total_return": growth["benchmark"] - 1,
        "excess_return": growth["strategy"] - growth["benchmark"],
        "max_drawdown": float((equity / equity.cummax() - 1).min()),
        "months_beating_spy": float((monthly["strategy"] > monthly["benchmark"]).mean())
        if len(daily) > 21 else None,
        "costs": float(trades["cost"].sum()),
    }
    if (daily.index[-1] - daily.index[0]).days >= 365:  # annualised figures mean little before
        m = backtest.metrics(daily["strategy"], daily["risk_free"], daily["benchmark"])
        stats.update({"cagr": m["CAGR"], "sharpe": m["Sharpe ratio"], "beta": m["Beta to SPY"]})

    latest = recorded[recorded["signal_date"] == rows["signal_date"].iloc[-1]]
    holdings = latest.groupby("symbol", as_index=False)["weight"].sum() \
        .rename(columns={"symbol": "ticker"}).sort_values("weight", ascending=False)
    return Record(t, rows, daily, stats, holdings,
                  _forward_ic(data, data_dir, t, rows, adjuster, returns))


def _forward_ic(data, data_dir, t, rows, adjuster, returns) -> pd.DataFrame:
    """For each month with a later one recorded: how well the whole ranking's scores
    ordered the returns over the month that followed, as in the backtester."""
    ranked = ranks(data_dir, t["id"]).dropna(subset=["score"])
    out = []
    for e, following in zip(rows.itertuples(), rows.iloc[1:].itertuples()):
        r = ranked[ranked["signal_date"] == e.signal_date]
        if len(r) < 10 or following.trade_date > data.calendar[-1]:
            continue
        symbols = [adjuster.resolve(s, e.signal_date)[0] for s in r["ticker"]]
        prices = data.prices(symbols, "closeadj")
        growth = (1 + to_returns(prices)).cumprod()
        forward = growth.loc[following.trade_date] / growth.loc[e.trade_date] - 1
        scores = pd.Series(r["score"].to_numpy(), index=symbols)
        scores = scores[~scores.index.duplicated()]
        ic = scores.rank().corr(forward.reindex(scores.index).rank())
        out.append({"signal_date": e.signal_date, "ic": ic, "stocks": len(scores)})
    return pd.DataFrame(out, columns=["signal_date", "ic", "stocks"])


def summary(data: Dataset, data_dir: Path) -> pd.DataFrame:
    """One row per track: its record so far."""
    rows = []
    for t in tracks(data_dir):
        rec = performance(data, data_dir, t["name"])
        s = rec.stats
        ic = rec.forward_ic["ic"].dropna()
        rows.append({
            "track": t["name"], "strategy": t["strategy"], "active": bool(t["active"]),
            "since": s.get("since"), "months": s["months"],
            "total_return": s.get("total_return"), "spy": s.get("spy_total_return"),
            "excess": s.get("excess_return"), "max_drawdown": s.get("max_drawdown"),
            "forward_ic": ic.mean() if len(ic) else math.nan, "ic_months": len(ic),
            "last_recorded": t["last_signal"],
        })
    return pd.DataFrame(rows)


def month_closed(calendar: pd.DatetimeIndex, today: pd.Timestamp) -> pd.Timestamp | None:
    """The month-end close a monthly rebalance trades on, once its month is over.

    On the first trading day of a month, before that day's close is in, the latest
    close is last month's final one: today being in a later month says so, as long
    as the data is current (the latest close within the last few days).
    """
    last = calendar[-1]
    if today.to_period("M") > last.to_period("M") and (today - last).days <= 4:
        return last
    found = month_end(calendar)
    return found[0] if found else None

