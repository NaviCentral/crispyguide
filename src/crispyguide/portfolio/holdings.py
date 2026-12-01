"""Holdings and performance, valued from the lake.

Records are kept as entered: the symbol and share count at the time. Before
use they are brought to today's basis, following ticker changes (FB became
META) and multiplying by any splits since, so they line up with the lake's
split-adjusted prices.

Holdings on a date are the latest snapshot on or before it plus the trades
after that snapshot. Cost is tracked by the average cost method.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..research.data import BENCHMARK, STALE_PRICE_DAYS, Dataset, as_dates, to_returns
from . import db


class Adjuster:
    """Maps a symbol and share count recorded on a date to today's ticker and shares."""

    def __init__(self, actions: pd.DataFrame):
        self.changes: dict[str, list[tuple[pd.Timestamp, str]]] = {}
        self.splits: dict[str, list[tuple[pd.Timestamp, float]]] = {}
        for row in actions.itertuples():
            if row.action == "tickerchangefrom" and isinstance(row.contraticker, str):
                self.changes.setdefault(row.contraticker, []).append((row.date, row.ticker))
            elif row.action == "split" and row.value and row.value > 0:
                self.splits.setdefault(row.ticker, []).append((row.date, float(row.value)))

    def resolve(self, symbol: str, recorded) -> tuple[str, float]:
        """(today's symbol, shares today per share recorded).

        Each ticker in the chain only counts while it belonged to this company:
        tickers get reused (META was an ETF's ticker until FB took it in 2022).
        """
        current, start, factor = symbol, pd.Timestamp(recorded), 1.0
        for _ in range(20):  # a ticker can change more than once
            later = [(d, new) for d, new in self.changes.get(current, []) if d > start]
            end = min(later)[0] if later else None
            for d, value in self.splits.get(current, []):
                if d > start and (end is None or d <= end):
                    factor *= value
            if not later:
                break
            start, current = min(later)
        return current, factor


@dataclass
class Holdings:
    as_of: pd.Timestamp
    since: pd.Timestamp | None  # the snapshot holdings are built from, if any
    table: pd.DataFrame  # one row per open position
    realized: float  # profit on positions closed or reduced since the snapshot
    fees: float
    trades_applied: int
    unpriced: list[str] = field(default_factory=list)
    # Cash from the snapshot, moved by the trades since; None if the snapshot had none.
    cash: float | None = None

    @property
    def value(self) -> float:
        return float(self.table["value"].sum())


def _records(data: Dataset, data_dir: Path, account: int):
    """An account's snapshots and trades, on today's tickers and share basis.

    Returns (snapshots: as_of and cash, one row each; their positions; trades).
    Snapshots come from their own table: one with no positions (all cash, or
    everything sold) still counts.
    """
    adjuster = Adjuster(data.corporate_actions())
    meta = db.snapshots(data_dir, account)[["as_of", "cash"]]
    meta["as_of"] = as_dates(meta["as_of"])
    snaps = db.snapshot_positions(data_dir, account)
    trades = db.trades(data_dir, account)
    snaps["as_of"] = as_dates(snaps["as_of"])
    for frame, when, price in ((snaps, "as_of", "cost_basis"), (trades, "trade_date", "price")):
        resolved = [adjuster.resolve(s, d) for s, d in zip(frame["symbol"], frame[when])]
        factor = pd.Series([f for _, f in resolved], index=frame.index, dtype=float)
        frame["symbol"] = [s for s, _ in resolved]
        frame["quantity"] = frame["quantity"] * factor
        frame[price] = frame[price] / factor
    if not trades.empty:
        trades["signed"] = np.where(trades["side"] == "buy", 1.0, -1.0) * trades["quantity"]
    return meta, snaps, trades


def _fill(book: dict[str, list[float]], symbol: str, signed: float, price: float) -> float:
    """Apply a fill to a [quantity, average cost] book entry; return realised profit."""
    quantity, average = book.get(symbol, [0.0, float("nan")])
    realized = 0.0
    if quantity == 0 or (quantity > 0) == (signed > 0):
        new = quantity + signed
        if math.isnan(average):
            average = price if quantity == 0 else float("nan")
        else:
            average = (quantity * average + signed * price) / new
        quantity = new
    else:
        closed = min(abs(signed), abs(quantity))
        if not math.isnan(average):
            realized = closed * (price - average) * (1 if quantity > 0 else -1)
        remaining = quantity + signed
        if remaining != 0 and (remaining > 0) != (quantity > 0):
            average = price  # flipped from long to short or back
        quantity = remaining
    if abs(quantity) < 1e-9:
        book.pop(symbol, None)
    else:
        book[symbol] = [quantity, average]
    return realized


def holdings(data: Dataset, data_dir: Path, account: int, as_of=None) -> Holdings:
    as_of = data.calendar[-1] if as_of is None else pd.Timestamp(as_of)
    meta, snaps, trades = _records(data, data_dir, account)
    eligible = meta[meta["as_of"] <= as_of]
    since = eligible["as_of"].max() if not eligible.empty else None
    book: dict[str, list[float]] = {}
    if since is not None:
        for row in snaps[snaps["as_of"] == since].itertuples():
            if row.quantity:
                book[row.symbol] = [row.quantity, row.cost_basis
                                    if pd.notna(row.cost_basis) else float("nan")]
    applied = trades[trades["trade_date"] <= as_of]
    if since is not None:
        applied = applied[applied["trade_date"] > since]
    realized = 0.0
    for t in applied.itertuples():
        realized += _fill(book, t.symbol, t.signed, t.price) - t.fees
    cash = None
    if since is not None:
        base_cash = eligible.loc[eligible["as_of"] == since, "cash"]
        if len(base_cash) and pd.notna(base_cash.iloc[0]):
            spent = (applied["signed"] * applied["price"]).sum() + applied["fees"].sum() \
                if len(applied) else 0.0
            cash = float(base_cash.iloc[0] - spent)

    table = pd.DataFrame(
        [(s, q, c) for s, (q, c) in book.items()], columns=["symbol", "quantity", "avg_cost"]
    )
    prices = data.prices(table["symbol"], "close").loc[:as_of].ffill(limit=STALE_PRICE_DAYS)
    last = prices.iloc[-1] if len(prices) else pd.Series(dtype=float)
    info = data.describe(table["symbol"])
    table["name"] = table["symbol"].map(info["name"])
    table["kind"] = table["symbol"].map(info["kind"]).fillna("unknown")
    table["sector"] = table["symbol"].map(info["sector"])
    table.loc[table["kind"] == "fund", "sector"] = "Funds"
    table["price"] = table["symbol"].map(last)
    table["value"] = table["quantity"] * table["price"]
    total = table["value"].sum()
    table["weight"] = table["value"] / total if total else float("nan")
    table["unrealized"] = table["value"] - table["quantity"] * table["avg_cost"]
    table["unrealized_pct"] = table["unrealized"] / (table["quantity"] * table["avg_cost"]).abs()
    table = table.sort_values("value", ascending=False, ignore_index=True)
    return Holdings(
        as_of=as_of,
        since=since,
        table=table,
        realized=realized,
        fees=float(applied["fees"].sum()) if len(applied) else 0.0,
        trades_applied=len(applied),
        unpriced=table.loc[table["price"].isna(), "symbol"].tolist(),
        cash=cash,
    )


def daily_quantities(data: Dataset, data_dir: Path, account: int) -> pd.DataFrame:
    """Shares held at each close (today's basis): dates x symbols, from the first record."""
    meta, snaps, trades = _records(data, data_dir, account)
    starts = [d for d in (meta["as_of"].min(), trades["trade_date"].min()) if pd.notna(d)]
    if not starts:
        return pd.DataFrame()
    calendar = data.calendar[data.calendar >= min(starts)]
    by_snapshot = {d: g for d, g in snaps.groupby("as_of")}
    by_day = {d: g for d, g in trades.groupby("trade_date")} if not trades.empty else {}
    book: dict[str, float] = {}
    rows = []
    # Records dated on non-trading days count at the next close.
    pending_snaps = sorted(meta["as_of"])
    pending_trades = sorted(by_day)
    for day in calendar:
        while pending_snaps and pending_snaps[0] <= day:
            snapshot_date = pending_snaps.pop(0)
            positions = by_snapshot.get(snapshot_date)  # None: the snapshot held no positions
            book = {} if positions is None else {
                r.symbol: r.quantity for r in positions.itertuples()}
            # Trades on or before a snapshot's date are already in it.
            while pending_trades and pending_trades[0] <= snapshot_date:
                pending_trades.pop(0)
        while pending_trades and pending_trades[0] <= day:
            for t in by_day[pending_trades.pop(0)].itertuples():
                book[t.symbol] = book.get(t.symbol, 0.0) + t.signed
        rows.append(dict(book))
    return pd.DataFrame(rows, index=calendar).fillna(0.0)


def performance(data: Dataset, data_dir: Path, account: int) -> pd.DataFrame:
    """Daily return of what the account held, against SPY.

    Each day's return is the previous close's holdings times that day's total
    returns (dividends included). Deposits, withdrawals and snapshots change
    the holdings but not the returns. Trades count from the close of their day,
    so intraday gains or losses on the day of a trade are left out.
    """
    quantities = daily_quantities(data, data_dir, account)
    if quantities.empty:
        return pd.DataFrame(columns=["portfolio", "benchmark", "value"])
    symbols = list(quantities.columns)
    close = data.prices(symbols, "close").reindex(quantities.index).ffill(limit=STALE_PRICE_DAYS)
    returns = to_returns(data.prices(symbols, "closeadj")).reindex(quantities.index)
    values = (quantities * close).fillna(0.0)
    held = values.shift(1)
    total = held.sum(axis=1)
    portfolio = (held * returns).sum(axis=1) / total.where(total > 0)
    out = pd.DataFrame({"portfolio": portfolio, "value": values.sum(axis=1)})
    out = out[(values != 0).any(axis=1).cummax()]  # from the first day anything was held
    if out.empty:
        return pd.DataFrame(columns=["portfolio", "benchmark", "value"])
    out["portfolio"] = out["portfolio"].fillna(0.0)
    out.iloc[0, out.columns.get_loc("portfolio")] = 0.0
    bench = to_returns(data.fund_prices([BENCHMARK]))[BENCHMARK]
    out["benchmark"] = bench.reindex(out.index).fillna(0.0)
    out.iloc[0, out.columns.get_loc("benchmark")] = 0.0
    out.index.name = "date"
    return out[["portfolio", "benchmark", "value"]]
