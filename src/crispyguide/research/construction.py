"""Portfolio construction: from a strategy's picks to the weights actually held.

A strategy's select() says what to hold, in equal parts. target_weights() then
applies the strategy's construction settings. The backtester, the screener,
trade lists and forward tracking all call it, so they always agree:

- weighting = inverse_vol sizes each position in proportion to 1 / its
  volatility, so each carries similar risk;
- max_weight caps any one position; what it gives up goes to the others, or to
  T-bills once every position is at the cap;
- vol_target scales the whole portfolio down when its recent volatility is above
  the target and holds the rest in T-bills. It never borrows to scale up.

Volatility is measured over the VOL_WINDOW trading days up to the signal date,
so nothing here looks ahead. T-bills (RISK_FREE) in a strategy's picks are cash:
they pass through untouched and absorb whatever the limits leave over.
"""

from __future__ import annotations

import math

import pandas as pd

from .data import RISK_FREE, Dataset, to_returns

VOL_WINDOW = 63
TRADING_DAYS = 252


def cap(weights: pd.Series, limit: float) -> pd.Series:
    """Weights with none above `limit`: the excess is shared among those still under
    it, in proportion; once all are at the limit the rest is left unallocated."""
    w = weights.astype(float).copy()
    for _ in range(len(w)):
        over = w > limit + 1e-12
        if not over.any():
            break
        excess = float((w[over] - limit).sum())
        w[over] = limit
        room = w < limit - 1e-12
        if not room.any() or w[room].sum() <= 0:
            break
        w[room] += excess * w[room] / w[room].sum()
    return w


def construct(weights: pd.Series, history: pd.DataFrame, weighting: str = "equal",
              max_weight: float = 1.0, vol_target: float = 0.0) -> pd.Series:
    """Size and limit target weights. `history` holds recent daily returns, a column
    for each holding. The result sums to what `weights` did, cash included."""
    total = float(weights.sum())
    risky = weights.drop(RISK_FREE, errors="ignore")
    risky = risky[risky > 0].astype(float)
    if risky.empty:
        return weights
    recent = history.reindex(columns=risky.index)
    if weighting == "inverse_vol":
        vol = recent.std()
        vol = vol.where(vol > 0)
        vol = vol.fillna(vol.median())  # too little history: treat it as typical
        if vol.notna().all():
            inverse = 1.0 / vol
            risky = inverse / inverse.sum() * risky.sum()
    if max_weight < 1:
        risky = cap(risky, max_weight)
    if vol_target > 0:
        mix = risky / risky.sum()
        daily = recent.fillna(0.0).mul(mix, axis=1).sum(axis=1)
        expected = float(daily.std()) * math.sqrt(TRADING_DAYS) * float(risky.sum())
        if expected > vol_target:
            risky = risky * (vol_target / expected)
    out = risky.copy()
    cash = total - float(risky.sum())
    if cash > 1e-9:
        out[RISK_FREE] = cash
    return out


def needed(params) -> bool:
    return (getattr(params, "weighting", "equal") != "equal"
            or getattr(params, "max_weight", 1.0) < 1
            or getattr(params, "vol_target", 0.0) > 0)


def history(data: Dataset, date, symbols, returns: pd.DataFrame | None = None,
            extra: pd.DataFrame | None = None) -> pd.DataFrame:
    """Daily returns of `symbols` over the window ending on `date`. From the panels a
    backtest already holds when given (`returns`, and `extra` for symbols outside
    it); otherwise looked up."""
    i = data.calendar.get_loc(pd.Timestamp(date))
    window = slice(max(0, i - VOL_WINDOW + 1), i + 1)
    if returns is None:
        return to_returns(data.prices(symbols)).iloc[window]
    inside = [s for s in symbols if s in returns.columns]
    parts = [returns.iloc[window].reindex(columns=inside)]
    if extra is not None:
        outside = [s for s in symbols if s in extra.columns and s not in returns.columns]
        if outside:
            parts.append(extra.iloc[window].reindex(columns=outside))
    return pd.concat(parts, axis=1)


def target_weights(strategy, data: Dataset, date, table: pd.DataFrame, previous: pd.Index,
                   returns: pd.DataFrame | None = None,
                   extra: pd.DataFrame | None = None) -> pd.Series:
    """What the strategy would hold on `date`: its picks, sized and limited as its
    parameters say."""
    weights = strategy.select(table, previous)
    p = strategy.params
    if weights.empty or not needed(p):
        return weights
    recent = history(data, date, list(weights.index), returns, extra)
    return construct(weights, recent, p.weighting, p.max_weight, p.vol_target)
