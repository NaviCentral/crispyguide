"""Treasury yields, from the U.S. Treasury: the `rates` table.

Every trading day at about 3:30 pm Eastern the Treasury publishes its "par yield
curve": what a Treasury security of each maturity, from one month to thirty
years, yielded at that day's closing bid prices. One row a day since 1990, in
percent a year.

The Treasury publishes a list of its files with a checksum for each (the
manifest). The history comes as one long archive plus a file per recent year, so
a refresh downloads the list, then only the files that changed: on most days the
current year's, about 20 KB.

The Treasury is the original publisher, needs no account or key, and its figures
are U.S. government work in the public domain, so the yields that cash returns
and backtests depend on come from here. Series the Treasury doesn't publish
(volatility, credit spreads, the economic releases) come from FRED: see fred.py.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import re
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from . import store
from .config import Settings
from .sharadar import TableSchema

log = logging.getLogger(__name__)

SITE = "https://home.treasury.gov"
MANIFEST = "/api/rates/manifest.json"
# par-yield-curve-rates-1990-2023.csv (an archive) or par-yield-curve-rates-2026.csv (a year)
_FILE = re.compile(r"/par-yield-curve-rates-(\d{4})(?:-(\d{4}))?\.csv$")
_MATURITY = re.compile(r"^(\d+(?:\.\d+)?)\s*(mo|month|months|yr|year|years)$")
# Column for each maturity the Treasury has published, by (number, unit).
COLUMNS = {
    ("1", "m"): "yield_1m", ("1.5", "m"): "yield_6w", ("2", "m"): "yield_2m",
    ("3", "m"): "yield_3m", ("4", "m"): "yield_4m", ("6", "m"): "yield_6m",
    ("1", "y"): "yield_1y", ("2", "y"): "yield_2y", ("3", "y"): "yield_3y",
    ("5", "y"): "yield_5y", ("7", "y"): "yield_7y", ("10", "y"): "yield_10y",
    ("20", "y"): "yield_20y", ("30", "y"): "yield_30y",
}
YIELDS = tuple(COLUMNS.values())
REQUIRED = ("yield_3m", "yield_2y", "yield_10y")  # published every day since 1990
SCHEMA = TableSchema("rates", {"date": "DATE", **{c: "DOUBLE" for c in YIELDS}}, ("date",))
FIRST_YEAR = 1990
PLAUSIBLE = (0.0, 25.0)  # percent a year; the Treasury floors its curve at zero
TIMEOUT = 60


class RatesError(RuntimeError):
    pass


def _get(session, path: str) -> bytes:
    try:
        response = session.get(SITE + path, timeout=TIMEOUT,
                               headers={"User-Agent": "crispyguide (personal research)"})
    except requests.RequestException as exc:
        raise RatesError(f"couldn't reach the Treasury for {path}: {type(exc).__name__}") from None
    if response.status_code != 200:
        raise RatesError(f"the Treasury answered {response.status_code} for {path}")
    return response.content


def choose(artifacts: list[dict]) -> list[dict]:
    """The yield-curve files that together cover every year once: the Treasury
    lists overlapping archives (1990-1999 and 1990-2023), so from each starting
    year take the file reaching furthest."""
    spans = []
    for artifact in artifacts:
        found = _FILE.search(str(artifact.get("path", "")))
        if found:
            first = int(found.group(1))
            spans.append((first, int(found.group(2) or first), artifact))
    chosen, year = [], FIRST_YEAR
    while True:
        starting = [s for s in spans if s[0] == year]
        if not starting:
            break
        first, last, artifact = max(starting, key=lambda s: s[1])
        chosen.append(artifact)
        year = last + 1
    later = sorted(s[0] for s in spans if s[0] > year)
    if not chosen or later:
        raise RatesError("the Treasury's list of yield-curve files has a gap"
                         + (f" before {later[0]}" if later else ": none found")
                         + "; its site may have been reorganised (see rates.py)")
    return chosen


def parse(csv: bytes) -> pd.DataFrame:
    """One of the Treasury's yield-curve files as date plus a column per maturity."""
    frame = pd.read_csv(io.BytesIO(csv), dtype=str, keep_default_na=False)
    renamed, skipped = {}, []
    for column in frame.columns:
        label = column.strip().strip('"').lower()
        if label == "date":
            renamed[column] = "date"
            continue
        found = _MATURITY.match(label)
        name = COLUMNS.get((found.group(1), found.group(2)[0])) if found else None
        if name is None:
            skipped.append(column)  # a maturity added since this was written
        else:
            renamed[column] = name
    if "date" not in renamed.values():
        raise RatesError("a Treasury yield-curve file has no date column")
    if skipped:
        log.warning("rates: columns not loaded: %s", ", ".join(skipped))
    frame = frame[list(renamed)].rename(columns=renamed)
    frame["date"] = pd.to_datetime(frame["date"], format="%m/%d/%Y")
    for column in frame.columns.drop("date"):
        frame[column] = pd.to_numeric(frame[column].replace({"": None, "N/A": None}))
    return frame


def combine(files: list[bytes]) -> pd.DataFrame:
    """All the files as one table, oldest day first, checked for sense."""
    table = pd.concat([parse(f) for f in files], ignore_index=True)
    table = table.reindex(columns=["date", *YIELDS])
    table = table.dropna(subset=list(YIELDS), how="all").sort_values("date")
    if table["date"].duplicated().any():
        raise RatesError("the Treasury's files give the same day twice")
    table = table.reset_index(drop=True)
    missing = [c for c in REQUIRED if table[c].isna().mean() > 0.01]
    if missing:
        raise RatesError(f"yields that should be there every day are mostly missing: {missing}")
    values = table[list(YIELDS)]
    low, high = PLAUSIBLE
    if (values.min().min() < low) or (values.max().max() > high):
        raise RatesError(f"a yield outside {low:g} to {high:g} percent: not loading the file")
    return table


def refresh(settings: Settings, session=None) -> bool:
    """Bring the rates table up to date. Returns whether anything changed."""
    session = session or requests.Session()
    try:
        listing = json.loads(_get(session, MANIFEST))
        artifacts = choose(listing["artifacts"])
    except (ValueError, KeyError, TypeError):
        raise RatesError("couldn't read the Treasury's list of files; its site may have "
                         "been reorganised (see rates.py)") from None
    digest = hashlib.sha256("".join(sorted(a["sha256"] for a in artifacts)).encode()).hexdigest()
    version = f"{listing.get('effective_date')}:{digest[:12]}"
    current = store.read_manifest(settings.lake)["tables"].get("rates", {})
    if current.get("version") == version:
        log.info("rates: up to date (%s)", listing.get("effective_date"))
        return False

    kept = settings.raw / "rates"
    kept.mkdir(parents=True, exist_ok=True)
    files = []
    for artifact in artifacts:
        name = artifact["path"].rsplit("/", 1)[-1]
        file = kept / name
        body = file.read_bytes() if file.exists() else None
        if body is None or hashlib.sha256(body).hexdigest() != artifact["sha256"]:
            body = _get(session, artifact["path"])
            if hashlib.sha256(body).hexdigest() != artifact["sha256"]:
                # The list and the file are published together; a mismatch means we
                # caught them mid-update. The next run will get a matching pair.
                raise RatesError(f"{name} doesn't match the checksum the Treasury lists for it")
            tmp = file.with_suffix(".tmp")
            tmp.write_bytes(body)
            store.replace_file(tmp, file)
        files.append(body)
    table = combine(files)
    latest = table["date"].iloc[-1].date()
    had = _latest(settings.lake) if current else None
    if had is not None and latest < had:
        raise RatesError(f"the Treasury's files end {latest}, before what is already held "
                         f"({had}): keeping what is held")
    write(settings.lake, table, version=version, source="treasury")
    log.info("rates: loaded %s days, %s to %s", f"{len(table):,}",
             table["date"].iloc[0].date(), latest)
    return True


def write(lake: Path, table: pd.DataFrame, *, version: str, source: str) -> None:
    lake.mkdir(parents=True, exist_ok=True)
    out = table.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.date  # DuckDB reads these as DATE
    tmp = lake / "rates.parquet.tmp"
    out.to_parquet(tmp, index=False, compression="zstd")
    store.replace_file(tmp, lake / "rates.parquet")
    store.record_table(lake, SCHEMA, rows=len(out), version=version, source=source)


def _latest(lake: Path) -> date | None:
    file = lake / "rates.parquet"
    if not file.exists():
        return None
    return pd.Timestamp(pd.read_parquet(file, columns=["date"])["date"].max()).date()


def latest(lake: Path, days: int = 1) -> pd.DataFrame:
    """The last `days` rows of the table, newest last."""
    file = lake / "rates.parquet"
    if not file.exists():
        raise RatesError("no rates loaded yet: run `cg rates --update`")
    return pd.read_parquet(file).tail(days).reset_index(drop=True)


def describe(row: pd.Series) -> str:
    """One day's curve in a sentence or two, for the command line and the assistant."""
    def at(column):
        value = row.get(column)
        return None if value is None or (isinstance(value, float) and math.isnan(value)) else value

    parts = [f"{label} {at(column):.2f}%" for label, column in
             (("3-month", "yield_3m"), ("2-year", "yield_2y"), ("10-year", "yield_10y"),
              ("30-year", "yield_30y")) if at(column) is not None]
    text = f"Treasury yields on {pd.Timestamp(row['date']).date()}: " + ", ".join(parts) + "."
    if at("yield_10y") is not None and at("yield_3m") is not None:
        gap = at("yield_10y") - at("yield_3m")
        shape = "inverted" if gap < 0 else "upward sloping"
        text += (f" The 10-year yields {abs(gap):.2f} points "
                 f"{'less' if gap < 0 else 'more'} than the 3-month: the curve is {shape}.")
    return text
