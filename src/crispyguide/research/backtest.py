"""Backtester: turns a strategy's target weights into daily returns, net of costs.

Conventions:

- Signals use closing prices on the signal date. Trades fill at the close of the
  next trading day (TRADE_LAG), so nothing trades on a price it used to decide.
- Between rebalances the weights drift with prices.
- Costs are `cost_bps` of everything bought plus everything sold.
- A holding that delists is kept as cash at its last price until the next rebalance.
- The benchmark is SPY and the risk-free rate is BIL (1-3 month T-bills), both
  bought at the close of the first trade date. Before BIL existed (May 2007) its
  returns are modelled from the 3-month Treasury yield (Dataset.cash_returns).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import construction, flags, significance
from .data import BENCHMARK, RISK_FREE, Dataset, rebalance_dates, to_returns
from .strategies import params_dict

TRADE_LAG = 1
RESIZE_SHARE = 0.25  # a resize counts as a trade when it moves over a quarter of the position
TRADING_DAYS = 252
QUANTILES = 5
PERCENT_METRICS = {
    "Total return", "CAGR", "Volatility", "Max drawdown", "Months beating SPY",
    "Turnover per year", "Costs per year",
}


def format_metric(metric: str, value) -> str:
    if value is None or pd.isna(value):
        return ""
    return f"{value:.1%}" if metric in PERCENT_METRICS else f"{value:.2f}"


@dataclass
class Rebalance:
    signal_date: pd.Timestamp
    trade_date: pd.Timestamp
    weights: pd.Series
    table: pd.DataFrame


@dataclass
class BacktestResult:
    strategy: str
    title: str
    params: dict
    daily: pd.DataFrame  # daily returns: strategy, benchmark, risk_free
    rebalances: pd.DataFrame  # one row per rebalance
    holdings: pd.DataFrame  # one row per position per rebalance
    stats: pd.DataFrame  # metric x (strategy, benchmark)
    quantiles: pd.DataFrame | None = None  # per holding period: quintile returns, ICs
    quantile_summary: pd.DataFrame | None = None  # annualised return per quintile
    ic_summary: pd.DataFrame | None = None  # information coefficient per factor
    confidence: dict | None = None  # ranges for the headline numbers (significance.py)


def simulate(
    returns: pd.DataFrame,
    schedule: list[tuple[pd.Timestamp, pd.Series]],
    cost_bps: float,
    stop: pd.Timestamp,
    extra: pd.DataFrame | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Daily returns for a schedule of (trade date, target weights), from the
    first trade date to `stop`. Weights summing below 1 leave cash earning nothing.
    `extra` supplies returns for holdings outside `returns`' columns (T-bills or
    funds held by a stock strategy), so the big panel never has to be widened.
    """
    calendar = returns.index
    daily = pd.Series(0.0, index=calendar)
    held = pd.Series(dtype=float)
    rows = []
    for k, (trade_date, target) in enumerate(schedule):
        end = schedule[k + 1][0] if k + 1 < len(schedule) else stop
        tickers = held.index.union(target.index)
        before = held.reindex(tickers, fill_value=0.0)
        after = target.reindex(tickers, fill_value=0.0)
        change = (after - before).abs()
        traded = change.sum()
        cost = traded * cost_bps / 1e4
        # The day's return so far belongs to the old holdings; costs come off at the close.
        daily[trade_date] = (1 + daily[trade_date]) * (1 - cost) - 1
        rows.append(
            {
                "trade_date": trade_date,
                "positions": int((target > 0).sum()),
                "turnover": traded / 2,
                "cost": cost,
                # Orders a person would place: entries, exits, and resizes big enough
                # to bother with.
                "trades": int(((change > 1e-9)
                               & (change > RESIZE_SHARE * np.maximum(before, after))).sum()),
            }
        )
        period = returns.loc[(calendar > trade_date) & (calendar <= end)]
        period = period.reindex(columns=target.index, fill_value=0.0)
        if extra is not None:
            for symbol in target.index:
                if symbol in extra.columns and symbol not in returns.columns:
                    period[symbol] = extra[symbol].reindex(period.index).fillna(0.0).to_numpy()
        if period.empty:
            held = target
            continue
        values = (1 + period).cumprod().mul(target, axis=1)
        total = values.sum(axis=1) + (1 - target.sum())
        daily.loc[total.index] = (total / total.shift(1, fill_value=1.0) - 1).to_numpy()
        held = values.iloc[-1] / total.iloc[-1]
    return daily.loc[schedule[0][0] : stop], pd.DataFrame(rows)


def metrics(r: pd.Series, rf: pd.Series, bench: pd.Series) -> dict[str, float]:
    """Return, risk and beta of daily returns `r`, against risk-free and benchmark returns."""
    years = (r.index[-1] - r.index[0]).days / 365.25
    equity = (1 + r).cumprod()
    excess = r - rf
    return {
        "Total return": equity.iloc[-1] - 1,
        "CAGR": equity.iloc[-1] ** (1 / years) - 1 if years > 0 else math.nan,
        "Volatility": r.std() * math.sqrt(TRADING_DAYS),
        "Sharpe ratio": (
            excess.mean() / excess.std() * math.sqrt(TRADING_DAYS) if excess.std() > 0 else math.nan
        ),
        "Max drawdown": (equity / equity.cummax() - 1).min(),
        "Beta to SPY": r.cov(bench) / bench.var() if bench.var() > 0 else math.nan,
    }


def summarize(daily: pd.DataFrame, rebalances: pd.DataFrame) -> pd.DataFrame:
    r, bench, rf = daily["strategy"], daily["benchmark"], daily["risk_free"]
    years = (r.index[-1] - r.index[0]).days / 365.25
    strategy = metrics(r, rf, bench)
    benchmark = metrics(bench, rf, bench)
    monthly = (1 + daily[["strategy", "benchmark"]]).resample("ME").prod() - 1
    strategy["Months beating SPY"] = (monthly["strategy"] > monthly["benchmark"]).mean()
    # The first rebalance buys from cash; count turnover from the second on.
    strategy["Turnover per year"] = (
        rebalances["turnover"].iloc[1:].sum() / years if years > 0 else math.nan
    )
    strategy["Costs per year"] = rebalances["cost"].sum() / years if years > 0 else math.nan
    strategy["Average positions"] = rebalances["positions"].mean()
    if "trades" in rebalances and len(rebalances) > 1:
        strategy["Trades per rebalance"] = rebalances["trades"].iloc[1:].mean()
    return pd.DataFrame({"strategy": strategy, "benchmark": benchmark})


def quantile_analysis(
    rebalances: list[Rebalance],
    returns: pd.DataFrame,
    factor_columns: tuple[str, ...],
    stop: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    """How the whole ranked universe did in each holding period, gross of costs.

    Quintile 5 is the best-ranked fifth. The information coefficient (IC) is the
    rank correlation between a factor and the next period's return.
    """
    growth = (1 + returns).cumprod()
    rows = []
    for k, rb in enumerate(rebalances):
        end = rebalances[k + 1].trade_date if k + 1 < len(rebalances) else stop
        if end <= rb.trade_date or len(rb.table) < QUANTILES * 2:
            continue
        tickers = rb.table.index
        forward = growth.loc[end].reindex(tickers) / growth.loc[rb.trade_date].reindex(tickers) - 1
        bucket = pd.qcut(
            rb.table["score"].rank(method="first"), QUANTILES, labels=range(1, QUANTILES + 1)
        )
        means = forward.groupby(bucket, observed=True).mean()
        row = {"signal_date": rb.signal_date, "start": rb.trade_date, "end": end}
        row.update({f"Q{q}": means.get(q, np.nan) for q in range(1, QUANTILES + 1)})
        row.update({f"IC {c}": rb.table[c].rank().corr(forward.rank()) for c in factor_columns})
        rows.append(row)
    if not rows:
        return None
    periods = pd.DataFrame(rows)
    years = (periods["end"].iloc[-1] - periods["start"].iloc[0]).days / 365.25
    annual = {
        f"Q{q}": (1 + periods[f"Q{q}"].fillna(0)).prod() ** (1 / years) - 1
        for q in range(1, QUANTILES + 1)
    }
    annual[f"Q{QUANTILES} - Q1"] = annual[f"Q{QUANTILES}"] - annual["Q1"]
    quantile_summary = pd.DataFrame({"annualised return": annual})
    ic = {}
    for c in factor_columns:
        values = periods[f"IC {c}"].dropna()
        sd = values.std()
        ic[c] = {
            "mean IC": values.mean(),
            "t-stat": values.mean() / sd * math.sqrt(len(values)) if sd > 0 else math.nan,
            "periods positive": (values > 0).mean(),
        }
    return periods, quantile_summary, pd.DataFrame(ic).T


MIN_DAYS_FOR_CONFIDENCE = 126  # under half a year, ranges say nothing useful


def signal_dates(strategy, data: Dataset, start=None, end=None):
    """The signal dates a backtest of this strategy uses, and the last day it simulates."""
    calendar = data.calendar
    stop = calendar[-1] if end is None else calendar[calendar <= pd.Timestamp(end)][-1]
    signals = rebalance_dates(calendar, strategy.params.rebalance)
    position = calendar.get_indexer(signals)
    usable = (position >= strategy.warmup) & (position + TRADE_LAG < len(calendar))
    signals, position = signals[usable], position[usable]
    keep = calendar[position + TRADE_LAG] <= stop
    if start is not None:
        keep &= signals >= pd.Timestamp(start)
    signals = signals[keep]
    if len(signals) == 0:
        raise ValueError(
            f"no rebalance dates in the range asked for. The data runs {calendar[0].date()} "
            f"to {calendar[-1].date()}, and {strategy.title} needs {strategy.warmup} trading "
            "days of history before its first signal"
        )
    return signals, stop


def run(strategy, data: Dataset, start=None, end=None, analyse: bool = True) -> BacktestResult:
    """Backtest a strategy. With `analyse` off (sweeps), the quintile analysis and the
    confidence ranges are skipped: just the returns and their statistics."""
    calendar = data.calendar
    signals, stop = signal_dates(strategy, data, start, end)

    tables = strategy.rank(data, signals)
    returns = (strategy.returns(data) if hasattr(strategy, "returns")
               else to_returns(strategy.prices(data)))
    extra = (to_returns(data.fund_prices(strategy.extra_symbols()))
             if hasattr(strategy, "extra_symbols") else None)
    rebalances: list[Rebalance] = []
    previous = pd.Index([])
    for date in signals:
        table = tables.get(date)
        if table is None or table.empty:
            continue
        weights = construction.target_weights(strategy, data, date, table, previous, returns,
                                              extra)
        if weights.empty:
            continue
        trade_date = calendar[calendar.get_loc(date) + TRADE_LAG]
        rebalances.append(Rebalance(date, trade_date, weights, table))
        previous = weights.index
    if not rebalances:
        raise ValueError("the strategy found nothing to hold in this period")

    port, trades = simulate(
        returns, [(r.trade_date, r.weights) for r in rebalances], strategy.params.cost_bps, stop,
        extra,
    )
    funds = to_returns(data.fund_prices([BENCHMARK, RISK_FREE]))
    daily = pd.DataFrame(
        {
            "strategy": port,
            "benchmark": funds[BENCHMARK].reindex(port.index).fillna(0.0),
            "risk_free": funds[RISK_FREE].reindex(port.index).fillna(0.0),
        }
    )
    # Everything is bought at the first trade date's close: no return that day.
    daily.iloc[0, daily.columns.get_indexer(["benchmark", "risk_free"])] = 0.0
    daily.index.name = "date"

    trades.insert(0, "signal_date", [r.signal_date for r in rebalances])
    holdings = pd.concat(
        [
            r.table.reindex(r.weights.index)[
                [c for c in strategy.display_columns if c in r.table.columns]
            ].assign(weight=r.weights, signal_date=r.signal_date, trade_date=r.trade_date)
            for r in rebalances
        ]
    )
    holdings = holdings.rename_axis("ticker").reset_index()
    if "name" in holdings:  # the cash fund isn't in the ranked table
        missing = holdings["name"].isna()
        if missing.any():
            names = data.names(holdings.loc[missing, "ticker"], "funds")
            holdings.loc[missing, "name"] = holdings.loc[missing, "ticker"].map(names)

    result = BacktestResult(
        strategy=strategy.name,
        title=strategy.title,
        params=params_dict(strategy),
        daily=daily,
        rebalances=trades,
        holdings=holdings,
        stats=summarize(daily, trades),
    )
    if not analyse:
        return result
    if strategy.factor_columns:
        analysis = quantile_analysis(rebalances, returns, strategy.factor_columns, stop)
        if analysis is not None:
            result.quantiles, result.quantile_summary, result.ic_summary = analysis
    if len(daily) >= MIN_DAYS_FOR_CONFIDENCE:
        result.confidence = significance.bootstrap(daily).as_dict()
        factors = significance.factor_alpha(daily, data.factor_returns())
        if factors:
            result.confidence["factors"] = factors
    return result


def screen(strategy, data: Dataset) -> tuple[pd.Timestamp, pd.DataFrame, pd.Series]:
    """Rank the universe on the latest date in the lake: what to trade next.

    Returns the date, the ranked table and the target weights for a fresh portfolio.
    """
    date = data.calendar[-1]
    table = strategy.rank(data, [date]).get(date)
    if table is None or table.empty:
        raise ValueError(f"nothing eligible on {date.date()}")
    if "warnings" in strategy.display_columns:
        # What each stock disclosed in the past year that has warned of trouble.
        warned = flags.latest(data, date)
        if len(warned):
            table = table.assign(warnings=warned.reindex(table.index).fillna("").to_numpy())
    return date, table, construction.target_weights(strategy, data, date, table, pd.Index([]))
