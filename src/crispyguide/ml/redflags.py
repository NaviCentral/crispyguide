"""Did stocks with a red flag go on to lag?

Calendar-time portfolios, as for the filings study: at each month end, among the
stocks the models rank, those with a flag in force (research/flags.py) are
compared with the average ranked stock over the next month. Where a model is
trained, they are also compared with the stocks it scored alike (the same fifth
of its out-of-sample ranking that month): what a flag says beyond the model.

A month counts for a flag only when at least MIN_FLAGGED stocks carry it, so a
single stock's month can't stand in for the group's.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..research import flags
from ..research.data import Dataset, rebalance_dates
from . import features, predict

MIN_FLAGGED = 5
FIFTHS = 5
GROUPS = {  # rows beyond the single flags: any of WARNINGS, and two or more of them
    "any warning": 1, "two or more warnings": 2,
}


def _t(values: pd.Series) -> float:
    values = values.dropna()
    if len(values) < 3 or not values.std() > 0:
        return math.nan
    return float(values.mean() / values.std() * math.sqrt(len(values)))


def frame(data: Dataset, model: str | None = "xgb") -> pd.DataFrame:
    """One row per ranked stock and month end since flags are on record: its next
    month's return, market value, each flag, and (with a trained model) the fifth
    of that model's ranking it fell in."""
    first = flags.coverage(data)
    if first is None:
        raise ValueError("the lake has no events table, so no red flags to study")
    calendar = data.calendar
    signals = [d for d in rebalance_dates(calendar, "monthly")
               if calendar.get_loc(d) >= features.WARMUP and d >= first]
    ranked = features.build(data, signals)[["date", "ticker", "marketcap"]]
    returns, _ = features.forward_returns(data, signals)
    out = ranked.merge(returns, on=["date", "ticker"], how="inner")
    marks = flags.table(data, signals)
    marks["ticker"] = marks["ticker"].astype(out["ticker"].dtype)
    out = out.merge(marks, on=["date", "ticker"], how="left")
    out[list(flags.COLUMNS)] = out[list(flags.COLUMNS)].eq(True)
    out["warnings"] = out["warnings"].fillna(0).astype(int)
    for name, least in GROUPS.items():
        out[name] = out["warnings"] >= least
    out["fifth"] = np.nan
    if model:
        try:
            stored = pd.read_parquet(predict.model_folder(data, model) / "predictions.parquet",
                                     columns=["date", "ticker", "prediction"])
        except (FileNotFoundError, OSError):
            stored = None
        if stored is not None and len(stored):
            stored["date"] = pd.to_datetime(stored["date"]).dt.as_unit("ns")
            stored["ticker"] = stored["ticker"].astype(out["ticker"].dtype)
            out = out.merge(stored, on=["date", "ticker"], how="left")
            score = out.groupby("date")["prediction"].rank(pct=True)
            out["fifth"] = np.ceil(score * FIFTHS).clip(1, FIFTHS)
            out = out.drop(columns="prediction")
    return out


def study(data: Dataset, model: str | None = "xgb", min_mcap: float | None = None,
          max_mcap: float | None = None, stocks: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per flag, then per group of warnings: stocks flagged a month, their
    share of the ranked stocks, their next-month return less the average ranked
    stock's (a year, with its t-statistic), and the same against stocks in the
    same fifth of the model's ranking. `min_mcap` and `max_mcap` (USD millions)
    keep to companies of that size, compared with each other. `stocks` is a
    frame() already built."""
    stocks = frame(data, model) if stocks is None else stocks
    if min_mcap is not None:
        stocks = stocks[stocks["marketcap"] >= min_mcap]
    if max_mcap is not None:
        stocks = stocks[stocks["marketcap"] < max_mcap]
    by_date = stocks.groupby("date")
    plain = stocks["forward_return"] - by_date["forward_return"].transform("mean")
    scored = stocks["fifth"].notna()
    alike = (stocks["forward_return"]
             - stocks.groupby(["date", "fifth"])["forward_return"].transform("mean"))
    rows = []
    for name in (*flags.COLUMNS, *GROUPS):
        on = stocks[name]
        counts = stocks.loc[on].groupby("date").size().reindex(by_date.size().index,
                                                                fill_value=0)
        enough = counts.index[counts >= MIN_FLAGGED]
        gap = plain[on].groupby(stocks.loc[on, "date"]).mean().reindex(enough)
        after = alike[on & scored].groupby(stocks.loc[on & scored, "date"]).mean()
        after = after.reindex(enough).dropna()
        rows.append({
            "flag": flags.LABELS.get(name, name), "warning": name in flags.WARNINGS
            or name in GROUPS,
            "stocks a month": float(counts.mean()),
            "share": float((counts / by_date.size()).mean()),
            "excess a year": float(gap.mean() * 12), "t": _t(gap), "months": len(gap),
            "against stocks scored alike": float(after.mean() * 12) if len(after) else math.nan,
            "t alike": _t(after),
        })
    out = pd.DataFrame(rows)
    out.attrs.update({"from": stocks["date"].min(), "to": stocks["date"].max(),
                      "stocks": float(by_date.size().mean()), "model": model})
    return out
