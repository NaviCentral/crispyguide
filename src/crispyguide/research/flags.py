"""Red flags: things a company disclosed in the past year that have warned of trouble.

Four come from 8-K filings (the `events` table), by the item the company filed
under, and one from its annual report:

- auditor_change: it changed its auditor (item 4.01);
- restatement: it said earlier accounts can no longer be relied on (item 4.02);
- listing_notice: its exchange told it that it no longer met a listing rule, or it
  moved or lost its listing (item 3.01);
- private_sale: it sold shares, or securities that turn into shares, privately
  rather than in a registered offering (item 3.02);
- risk_rewrite: its latest annual report's risk factors were among the fifth with
  the most new passages (see filings/embed.py).

Tested in December 2026 on the stocks the models rank, 2005 to 2026: each was
followed by returns below the average stock's, and a stock with two or more
lagged by about 6% a year, 5% against stocks the model scored alike (README,
Red flags). Three more 8-K items were tested with them and are kept as columns
but are not warnings: nothing followed a material impairment (item 2.06) or a
debt coming due early (item 2.04), and companies announcing exit or
restructuring costs (item 2.05) went on to do better than average.

A warning is a reason to read the filing, not a sell signal: most flagged
stocks do fine.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Dataset, as_dates

# The vendor's code for each 8-K item watched, and the column it becomes.
WARNING_EVENTS = {"41": "auditor_change", "42": "restatement", "31": "listing_notice",
                  "32": "private_sale"}
OTHER_EVENTS = {"25": "exit_costs", "26": "impairment", "24": "debt_accelerated"}
EVENTS = {**WARNING_EVENTS, **OTHER_EVENTS}
REWRITE = "risk_rewrite"
WARNINGS = (*WARNING_EVENTS.values(), REWRITE)  # what counts towards a stock's warnings
COLUMNS = (*WARNINGS, *OTHER_EVENTS.values())
LABELS = {
    "auditor_change": "auditor changed", "restatement": "accounts restated",
    "listing_notice": "listing notice", "private_sale": "shares sold privately",
    REWRITE: "risk factors rewritten", "exit_costs": "exit costs",
    "impairment": "impairment", "debt_accelerated": "debt came due early",
}
EVENTS_SINCE = "2004-08-23"  # the day the SEC's current 8-K items came into force
WINDOW_DAYS = 365  # an event counts for a year
REWRITE_SHARE = 0.2  # the share of reports, by new risk passages, that count as rewritten
REWRITE_MEASURE = "risk_new_share"


def _events(data: Dataset) -> pd.DataFrame:
    """Every 8-K with a watched item since the current items began: ticker, date, flag,
    oldest first. `first` in attrs is the day the events on record begin."""

    def load():
        if "events" not in data.version:
            out = pd.DataFrame(columns=["ticker", "date", "flag"])
            out.attrs["first"] = None
            return out
        raw = data.query(
            "SELECT ticker, date, unnest(string_split(eventcodes, '|')) AS code FROM events "
            "WHERE date >= CAST($since AS DATE)", {"since": EVENTS_SINCE})
        first = data.query("SELECT min(date) AS first FROM events")["first"].iloc[0]
        raw = raw[raw["code"].isin(EVENTS)]
        out = pd.DataFrame({"ticker": raw["ticker"].astype(object).to_numpy(),
                            "date": as_dates(raw["date"]),
                            "flag": raw["code"].map(EVENTS).to_numpy()})
        out = out.sort_values(["date", "ticker"]).reset_index(drop=True)
        out.attrs["first"] = None if pd.isna(first) else max(pd.Timestamp(first),
                                                               pd.Timestamp(EVENTS_SINCE))
        return out

    return data._cached("flag_events", load)


def coverage(data: Dataset) -> pd.Timestamp | None:
    """The first day with a year of 8-K items on record behind it, or None without
    the events table. Before it, no flag means nothing."""
    first = _events(data).attrs["first"]
    return None if first is None else first + pd.Timedelta(days=WINDOW_DAYS)


def table(data: Dataset, dates) -> pd.DataFrame:
    """The flags in force at each date: date, ticker, a true/false column for each
    of COLUMNS, and `warnings`, how many of WARNINGS apply. Only stocks with at
    least one flag have a row, and dates before coverage() have none.

    An event counts from the day after its filing (one filed on the date may have
    come after the close) for a year. The rewrite flag is set on the latest annual
    report, while it is under a year old, when its share of new risk passages is
    in the top fifth of the reports then in force.
    """
    columns = ["date", "ticker", *COLUMNS, "warnings"]
    dates = sorted({pd.Timestamp(d) for d in dates})
    events, first = _events(data), coverage(data)
    days = events["date"].to_numpy()
    reports = data.filing_changes(dates) if dates else pd.DataFrame()
    reports = dict(iter(reports.groupby("date"))) if len(reports) else {}
    frames = []
    for date in dates:
        if first is None or date < first:
            continue
        low = days.searchsorted(np.datetime64(date - pd.Timedelta(days=WINDOW_DAYS)), "left")
        high = days.searchsorted(np.datetime64(date), "left")
        window = events.iloc[low:high]
        flagged = (window.assign(on=True).pivot_table(
            index="ticker", columns="flag", values="on", aggfunc="any")
            if len(window) else pd.DataFrame())
        report = reports.get(date)
        if report is not None:
            new = report.set_index("ticker")[REWRITE_MEASURE].dropna()
            if len(new) >= 1 / REWRITE_SHARE:
                heavy = new[new >= new.quantile(1 - REWRITE_SHARE)]
                flagged = flagged.reindex(flagged.index.union(heavy.index))
                flagged[REWRITE] = flagged.index.isin(heavy.index)
        if flagged.empty:
            continue
        flagged = flagged.reindex(columns=list(COLUMNS)).eq(True)  # missing: not flagged
        flagged["warnings"] = flagged[list(WARNINGS)].sum(axis=1)
        frames.append(flagged.rename_axis("ticker").reset_index().assign(date=date))
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)[columns]


def describe(row) -> str:
    """One stock's warnings in words, e.g. "auditor changed, risk factors rewritten"."""
    return ", ".join(LABELS[name] for name in WARNINGS if row.get(name))


def latest(data: Dataset, date=None) -> pd.Series:
    """Each warned stock's warnings in words at the date (default the latest close):
    ticker -> text. Empty when nothing is on record."""
    date = data.calendar[-1] if date is None else pd.Timestamp(date)
    flagged = table(data, [date])
    flagged = flagged[flagged["warnings"] > 0]
    if flagged.empty:
        return pd.Series(dtype=object, name="warnings")
    text = flagged.apply(describe, axis=1)
    return pd.Series(text.to_numpy(), index=flagged["ticker"].to_numpy(), name="warnings")
