"""Risk view of current holdings, from the last year of daily total returns."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..research.data import BENCHMARK, Dataset, to_returns
from ..research.strategies import StockFactorParams, StockFactors
from .holdings import Holdings

LOOKBACK = 252  # trading days of returns
MIN_HISTORY = 126  # a holding needs this many to get a beta or a correlation
TRADING_DAYS = 252


@dataclass
class Risk:
    sectors: pd.Series  # weight by sector
    largest_five: float  # combined weight of the five largest positions
    beta: float  # to SPY
    volatility: float  # annualised, from current weights and the past year's covariances
    coverage: float  # share of the portfolio with enough history for beta and volatility
    betas: pd.Series
    pairs: pd.DataFrame  # most correlated pairs of holdings
    factors: pd.DataFrame  # each held stock's factor percentiles
    tilts: pd.Series  # value-weighted average percentile; 0.5 is neutral
    factor_coverage: float  # share of stock holdings with factor scores
    bets: dict | None = None  # how many separate bets the holdings amount to (links.bets)


def risk(data: Dataset, holdings: Holdings) -> Risk:
    table = holdings.table[holdings.table["value"].fillna(0) != 0].set_index("symbol")
    weights = table["weight"]
    sectors = weights.groupby(table["sector"].fillna("Unknown")).sum().sort_values(ascending=False)
    largest = weights.abs().nlargest(5).sum()

    prices = data.prices(weights.index, "closeadj").loc[: holdings.as_of].iloc[-LOOKBACK - 1:]
    returns = to_returns(prices).iloc[1:]
    enough = prices.iloc[1:].notna().sum() >= MIN_HISTORY
    covered = [s for s in weights.index if enough.get(s, False)]
    spy = to_returns(data.fund_prices([BENCHMARK]))[BENCHMARK].reindex(returns.index)

    betas = pd.Series({s: returns[s].cov(spy) / spy.var() for s in covered}, dtype=float)
    coverage = float(weights[covered].sum()) if covered else 0.0
    if covered and coverage > 0:
        w = weights[covered] / coverage
        beta = float((w * betas[covered]).sum())
        cov = returns[covered].cov().to_numpy()
        volatility = math.sqrt(float(w.to_numpy() @ cov @ w.to_numpy()) * TRADING_DAYS)
    else:
        beta = volatility = float("nan")

    pairs = pd.DataFrame(columns=["a", "b", "correlation"])
    if len(covered) >= 2:
        corr = returns[covered].corr()
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
        pairs = (upper.sort_values(ascending=False).head(10)
                 .rename_axis(["a", "b"]).rename("correlation").reset_index())

    factors, tilts, factor_coverage = _factor_tilts(data, holdings, table)
    from ..observatory import links

    bets = links.bets(data, weights[covered], holdings.as_of) if len(covered) >= 2 else None
    return Risk(sectors, float(largest), beta, volatility, coverage, betas, pairs, factors,
                tilts, factor_coverage, bets)


def _factor_tilts(data: Dataset, holdings: Holdings, table: pd.DataFrame):
    """Where held stocks sit in the stock-factors ranking, all sectors included."""
    stocks = table[table["kind"] == "stock"]
    empty = (pd.DataFrame(), pd.Series(dtype=float), 0.0)
    if stocks.empty or holdings.as_of not in data.calendar:
        return empty
    ranker = StockFactors(StockFactorParams(exclude_sectors=()))
    ranked = ranker.rank(data, [holdings.as_of]).get(holdings.as_of)
    if ranked is None:
        return empty
    columns = ["momentum_rank", "value_rank", "quality_rank", "score", "rank"]
    factors = stocks[["name", "weight"]].join(ranked[columns], how="left")
    scored = factors.dropna(subset=["score"])
    if scored.empty:
        return factors, pd.Series(dtype=float), 0.0
    w = scored["weight"] / scored["weight"].sum()
    tilts = pd.Series({
        "Momentum": (w * scored["momentum_rank"]).sum(),
        "Value": (w * scored["value_rank"]).sum(),
        "Quality": (w * scored["quality_rank"]).sum(),
        "Composite score": (w * scored["score"]).sum(),
    })
    coverage = float(scored["weight"].sum() / stocks["weight"].sum())
    return factors, tilts, coverage
