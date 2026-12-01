"""Trade lists from a strategy and the account's real holdings, and plan reviews.

A strategy only manages what it could hold (its price universe). Anything else
in the account, say an index fund next to the stock strategy, is left alone and
listed separately. The hold buffer applies to the account's actual positions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..research import construction
from ..research.data import STALE_PRICE_DAYS, Dataset
from ..research.strategies import params_dict
from . import db
from .holdings import Holdings

REVIEW_WINDOW_DAYS = 31  # trades this long after a plan count towards it


@dataclass
class TradeList:
    strategy: str
    params: dict
    signal_date: pd.Timestamp
    capital: float  # managed holdings plus cash
    orders: pd.DataFrame  # symbol, name, side, quantity, price, value, current, target
    unmanaged: pd.DataFrame  # holdings outside the strategy's universe
    estimated_cost: float
    cash_after: float


def trade_list(strategy, data: Dataset, holdings: Holdings, cash: float,
               min_order: float = 0.0) -> TradeList:
    """Orders that move the account's managed holdings to the strategy's targets.

    Targets are whole shares at the latest close. Orders smaller than `min_order`
    dollars are dropped when they only resize a position that stays open.
    """
    date = data.calendar[-1]
    table = strategy.rank(data, [date]).get(date)
    if table is None or table.empty:
        raise ValueError(f"{strategy.title} has nothing eligible on {date.date()}")

    held = holdings.table.set_index("symbol")
    universe = set(strategy.prices(data).columns)
    if hasattr(strategy, "extra_symbols"):  # T-bills and, for a blend, its funds
        universe |= set(strategy.extra_symbols())
    managed = held[held.index.isin(universe)]
    unmanaged = held[~held.index.isin(universe)].reset_index()
    weights = construction.target_weights(strategy, data, date, table,
                                          managed.index[managed["quantity"] > 0])

    capital = float(managed["value"].fillna(0).sum()) + cash
    if capital <= 0:
        raise ValueError("nothing to invest: no managed holdings and no cash")
    # Every column below is matched to its symbol by label, never by position:
    # the price lookup and the strategy's weights come back in different orders.
    symbols = pd.Index(sorted(set(weights.index) | set(managed.index)), name="symbol")
    prices = data.prices(symbols, "close").ffill(limit=STALE_PRICE_DAYS).loc[date]
    prices = prices.reindex(symbols)
    unpriced = prices[prices.isna()].index.tolist()
    if unpriced:
        raise ValueError(f"no recent price for {', '.join(unpriced)}")

    target_weight = weights.reindex(symbols, fill_value=0.0)
    target = (target_weight * capital / prices).apply(math.floor)
    current = managed["quantity"].reindex(symbols, fill_value=0.0)
    change = target - current
    orders = pd.DataFrame({
        "side": change.map(lambda c: "buy" if c > 0 else "sell"),
        "quantity": change.abs(),
        "price": prices,
        "current": current,
        "target": target,
        "target_weight": target_weight,
    }).reset_index()
    orders["value"] = orders["quantity"] * orders["price"]
    resize_only = (orders["current"] > 0) & (orders["target"] > 0)
    orders = orders[(orders["quantity"] > 1e-9) & ~(resize_only & (orders["value"] < min_order))]
    info = data.describe(orders["symbol"])
    orders.insert(1, "name", orders["symbol"].map(info["name"]))
    orders = orders.sort_values(["side", "value"], ascending=[False, False], ignore_index=True)

    estimated_cost = float(orders["value"].sum() * strategy.params.cost_bps / 1e4)
    after = current.copy()
    for o in orders.itertuples():
        after[o.symbol] += o.quantity if o.side == "buy" else -o.quantity
    cash_after = capital - float((after * prices).sum()) - estimated_cost
    return TradeList(strategy.name, params_dict(strategy), date, capital, orders, unmanaged,
                     estimated_cost, cash_after)


def market_day(when) -> pd.Timestamp:
    """The New York calendar date of a stored UTC timestamp."""
    ts = pd.Timestamp(when)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("America/New_York").tz_localize(None)
    return ts.normalize()


def review(data_dir: Path, account: int, plan: pd.Series, next_plan_at=None) -> pd.DataFrame:
    """What was traded against a saved plan, up to the next plan or a month on.

    Slippage is the average fill against the close the plan was priced at,
    positive when it cost money (bought higher or sold lower).
    """
    orders = db.plan_orders(data_dir, int(plan["id"]))
    start = market_day(plan["created_at"])
    end = start + pd.Timedelta(days=REVIEW_WINDOW_DAYS)
    if next_plan_at is not None:
        end = min(end, market_day(next_plan_at))
    trades = db.trades(data_dir, account)
    trades = trades[(trades["trade_date"] >= start) & (trades["trade_date"] < end)]
    trades = trades.assign(notional=trades["quantity"] * trades["price"])
    done = trades.groupby(["symbol", "side"]).agg(traded=("quantity", "sum"),
                                                  notional=("notional", "sum")).reset_index()
    done["avg_price"] = done["notional"] / done["traded"]
    merged = orders.rename(columns={"quantity": "planned", "price": "plan_price"}).merge(
        done.drop(columns="notional"), on=["symbol", "side"], how="outer")
    merged["traded"] = merged["traded"].fillna(0.0)

    def status(row) -> str:
        if pd.isna(row["planned"]):
            return "not in plan"
        if row["traded"] >= 0.95 * row["planned"]:
            return "done"
        return "partly done" if row["traded"] > 0 else "not done"

    merged["status"] = merged.apply(status, axis=1)
    direction = merged["side"].map({"buy": 1.0, "sell": -1.0})
    merged["slippage"] = direction * (merged["avg_price"] / merged["plan_price"] - 1)
    return merged[["symbol", "side", "planned", "traded", "plan_price", "avg_price",
                   "slippage", "status"]]
