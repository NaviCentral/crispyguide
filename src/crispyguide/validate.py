"""Data health checks, run after every ingestion and shown in the web UI."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from . import store
from .store import quote

MAX_STALE_DAYS = 5  # covers a long holiday weekend
FACTORS_STALE_DAYS = 120  # French's files run a month or two behind; beyond this, look
SHORT_STALE_DAYS = 40  # a settlement date is published within four weeks of the one before
RATES_RANGE = (0.0, 25.0)  # percent a year: outside it, a yield is a mistake


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    level: str  # "fail" blocks trust in the data; "warn" is worth a look
    detail: str


def run(lake: Path) -> list[Check]:
    tables = store.read_manifest(lake)["tables"]
    if not tables:
        return [Check("lake", False, "fail", "no tables loaded yet")]
    con = store.connect(lake)
    checks: list[Check] = []
    try:
        for name, meta in sorted(tables.items()):
            key = ", ".join(quote(c) for c in meta["primary_key"])
            dupes = con.execute(
                f"SELECT count(*) FROM "
                f"(SELECT 1 FROM {quote(name)} GROUP BY {key} HAVING count(*) > 1)"
            ).fetchone()[0]
            checks.append(
                Check(f"{name}: unique primary key", dupes == 0, "fail", f"{dupes:,} duplicated keys")
            )

        for name in ("stocks", "funds"):
            if name not in tables:
                continue
            latest, bad = con.execute(
                f"SELECT max(date), count(*) FILTER (WHERE close <= 0) FROM {quote(name)}"
            ).fetchone()
            age = (date.today() - latest).days if latest else None
            checks.append(
                Check(
                    f"{name}: fresh",
                    age is not None and age <= MAX_STALE_DAYS,
                    "fail",
                    f"latest price date {latest}" + (f", {age} days old" if age is not None else ""),
                )
            )
            checks.append(
                Check(f"{name}: positive closes", bad == 0, "fail", f"{bad:,} rows with close <= 0")
            )

        if "rates" in tables:
            latest, days, missing, low, high = con.execute(
                "SELECT max(date), count(*), "
                "count(*) FILTER (WHERE yield_3m IS NULL OR yield_10y IS NULL), "
                "min(least(yield_3m, yield_10y)), max(greatest(yield_3m, yield_10y)) FROM rates"
            ).fetchone()
            age = (date.today() - latest).days if latest else None
            checks.append(
                Check(
                    "rates: fresh",
                    age is not None and age <= MAX_STALE_DAYS,
                    "warn",
                    f"latest Treasury yields {latest}" + (f", {age} days old" if age is not None
                                                          else ""),
                )
            )
            # The Treasury skipped the 3-month on a few days in December 2008; more
            # than a handful missing means a file was misread.
            sane = (missing <= 0.01 * days and low is not None
                    and RATES_RANGE[0] <= low and high <= RATES_RANGE[1])
            checks.append(
                Check("rates: plausible yields", sane, "fail",
                      f"3-month and 10-year yields run {low} to {high} percent; "
                      f"{missing:,} of {days:,} days lack one")
            )

        if "short_interest" in tables:
            latest = con.execute("SELECT max(settlement) FROM short_interest").fetchone()[0]
            age = (date.today() - latest).days if latest else None
            checks.append(
                Check(
                    "short_interest: fresh",
                    age is not None and age <= SHORT_STALE_DAYS,
                    "warn",
                    f"latest short interest is for {latest}"
                    + (f", {age} days ago" if age is not None else ""),
                )
            )

        if "factor_returns" in tables:
            latest = con.execute("SELECT max(date) FROM factor_returns").fetchone()[0]
            age = (date.today() - latest).days if latest else None
            checks.append(
                Check(
                    "factor_returns: fresh",
                    age is not None and age <= FACTORS_STALE_DAYS,
                    "warn",
                    f"factor returns end {latest}" + (f", {age} days ago" if age is not None
                                                      else "")
                    + " (French's files run a month or two behind)",
                )
            )

        if "macro" in tables:
            # The daily market series should arrive every day; releases come when they come.
            latest, series = con.execute(
                "SELECT max(date) FILTER (WHERE date_estimated AND known_until IS NULL), "
                "count(DISTINCT series) FROM macro"
            ).fetchone()
            age = (date.today() - latest).days if latest else None
            checks.append(
                Check(
                    "macro: fresh",
                    age is not None and age <= MAX_STALE_DAYS,
                    "warn",
                    f"{series} series from FRED, latest market figure {latest}"
                    + (f", {age} days old" if age is not None else ""),
                )
            )
            overlap = con.execute(
                "SELECT count(*) FROM macro a JOIN macro b ON a.series = b.series "
                "AND a.date = b.date AND a.known_from < b.known_from "
                "AND (a.known_until IS NULL OR a.known_until >= b.known_from)"
            ).fetchone()[0]
            checks.append(
                Check("macro: one value at a time", overlap == 0, "fail",
                      f"{overlap:,} figures with two published values on the same day")
            )

        if "tickers" in tables:
            delisted = con.execute("SELECT count(*) FROM tickers WHERE isdelisted = 'Y'").fetchone()[0]
            checks.append(
                Check(
                    "tickers: delisted companies present",
                    delisted > 0,
                    "warn",
                    f"{delisted:,} delisted tickers (zero would mean survivorship bias)",
                )
            )
            if "stocks" in tables:
                orphans = con.execute(
                    "SELECT count(DISTINCT ticker) FROM stocks "
                    "WHERE ticker NOT IN (SELECT ticker FROM tickers)"
                ).fetchone()[0]
                checks.append(
                    Check(
                        "stocks: tickers have metadata",
                        orphans == 0,
                        "warn",
                        f"{orphans:,} priced tickers missing from the tickers table",
                    )
                )
    finally:
        con.close()
    return checks
