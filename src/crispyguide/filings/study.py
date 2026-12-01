"""Did the companies whose reports changed most go on to do worse?

Calendar-time portfolios, as for insider buying: at each month end every company
is placed by its latest annual report, if that was filed in the past year and
before the month end, so nothing is used before it was public. Companies are
split into fifths by how similar the report was to the previous year's, and each
fifth's next-month return is compared with the average of all of them.

The research this follows found the least similar fifth (the biggest changers)
doing worst. "similar minus changed" is the gap between the two end fifths.
"""

from __future__ import annotations

import math

import pandas as pd

from ..ml import features
from ..research.data import Dataset, rebalance_dates
from .changes import HIGHER_IS_CHANGE

FRESH_DAYS = 365  # a report counts until the next one is due
FIFTHS = 5


def placed(changes: pd.DataFrame, date: pd.Timestamp, measure: str) -> pd.Series:
    """Each company's latest measurement public by `date` and not stale: ticker -> value."""
    seen = changes[(changes["filed"] < date)
                   & (changes["filed"] >= date - pd.Timedelta(days=FRESH_DAYS))]
    seen = seen.dropna(subset=[measure]).sort_values("filed")
    return seen.groupby("ticker")[measure].last()


def study(data: Dataset, changes: pd.DataFrame, measure: str = "risk_cosine") -> pd.DataFrame:
    """One row per fifth (1 = changed most) and one for the gap between the ends:
    companies a month, next-month return less the average a year, and its t-statistic."""
    first = changes["filed"].min()
    signals = [d for d in rebalance_dates(data.calendar, "monthly") if d > first]
    returns, _ = features.forward_returns(data, signals)
    returns = returns.set_index(["date", "ticker"])["forward_return"]
    rows = []
    for date in signals:
        values = placed(changes, date, measure)
        if date not in returns.index.get_level_values(0) or len(values) < FIFTHS * 4:
            continue
        ahead = returns.loc[date].reindex(values.index).dropna()
        values = values.reindex(ahead.index)
        if len(values) < FIFTHS * 4:
            continue
        # Fifth 1 is always the most changed: the least similar, or the most new text.
        order = -values if measure in HIGHER_IS_CHANGE else values
        fifth = pd.qcut(order.rank(method="first"), FIFTHS, labels=False) + 1
        excess = ahead - ahead.mean()
        mean = excess.groupby(fifth).mean()
        rows.append({"date": date, "companies": len(values),
                     **{f"q{k}": mean.get(k, math.nan) for k in range(1, FIFTHS + 1)},
                     "gap": mean.get(FIFTHS, math.nan) - mean.get(1, math.nan)})
    monthly = pd.DataFrame(rows)
    if monthly.empty:
        raise ValueError(f"not enough reports with {measure} to study")

    def line(label, column, share=1.0):
        r = monthly[column].dropna()
        return {"group": label, "companies a month": round(monthly["companies"].mean() * share),
                "excess a year": r.mean() * 12,
                "t": r.mean() / r.std() * math.sqrt(len(r)) if r.std() > 0 else math.nan,
                "months": len(r)}

    names = {1: "1 (changed most)", FIFTHS: f"{FIFTHS} (changed least)"}
    out = [line(names.get(k, str(k)), f"q{k}", 1 / FIFTHS) for k in range(1, FIFTHS + 1)]
    out.append(line("similar minus changed", "gap", 2 / FIFTHS))
    table = pd.DataFrame(out)
    table.attrs["from"], table.attrs["to"] = monthly["date"].min(), monthly["date"].max()
    return table
