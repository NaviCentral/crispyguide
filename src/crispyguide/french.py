"""The standard factor returns, from Kenneth French's data library: `factor_returns`.

Six portfolios that academic research uses to explain stock returns, as daily
returns since July 1963:

- mkt_rf: the US stock market less T-bills;
- smb: small companies less big ones (size);
- hml: high book-to-market less low (value);
- rmw: robust profitability less weak;
- cma: conservative investment less aggressive (companies that grow their assets
  slowly, less those that grow them fast);
- mom: the past year's winners less its losers (momentum);

and rf, the T-bill return. They answer one question here: is a strategy's return
more than its lean towards these well-known tilts (significance.factor_alpha)?
What only repackages them can be had more cheaply from an index fund.

French rebuilds the files about once a month, a month or two behind, so the
table usually ends six to ten weeks ago. The two files are small (250 KB
together) and the site needs no account or key; it is asked once a week at most.
The figures are copyright Eugene F. Fama and Kenneth R. French: kept here for
personal research, not passed on.
"""

from __future__ import annotations

import hashlib
import io
import logging
import math
import re
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from . import store
from .config import Settings
from .sharadar import TableSchema

log = logging.getLogger(__name__)

SITE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
# Each file, and the name here of each of its columns. Values are percent a day.
FILES = {
    "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip": {
        "Mkt-RF": "mkt_rf", "SMB": "smb", "HML": "hml", "RMW": "rmw", "CMA": "cma", "RF": "rf"},
    "F-F_Momentum_Factor_daily_CSV.zip": {"Mom": "mom"},
}
FACTORS = {  # in the order they are reported
    "mkt_rf": "market", "smb": "size", "hml": "value", "rmw": "profitability",
    "cma": "investment", "mom": "momentum",
}
COLUMNS = (*FACTORS, "rf")
SCHEMA = TableSchema("factor_returns", {"date": "DATE", **{c: "DOUBLE" for c in COLUMNS}},
                     ("date",))
CHECK_EVERY_DAYS = 7  # the files change about once a month
MISSING = -99.0  # French writes a missing value as -99.99 or -999
MIN_DAYS = 10_000  # fewer than this means a file was misread
LARGEST_MOVE = 0.25  # no factor has moved a quarter in a day: beyond it, the units changed
TIMEOUT = 60
_DAY = re.compile(r"\d{8}")


class FrenchError(RuntimeError):
    pass


def _get(session, name: str) -> bytes:
    try:
        response = session.get(SITE + name, timeout=TIMEOUT,
                               headers={"User-Agent": "crispyguide (personal research)"})
    except requests.RequestException as exc:
        raise FrenchError(f"couldn't reach French's data library for {name}: "
                          f"{type(exc).__name__}") from None
    if response.status_code != 200:
        raise FrenchError(f"French's data library answered {response.status_code} for {name}")
    return response.content


def parse(body: bytes, columns: dict[str, str]) -> pd.DataFrame:
    """One of French's zipped files as a table: date, then the named columns as
    decimal returns. A file is a few lines of description, a header row, one row
    a day (YYYYMMDD, then percent), and a copyright line."""
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            inside = [n for n in archive.namelist() if n.lower().endswith(".csv")]
            text = archive.read(inside[0]).decode("latin-1")
    except (zipfile.BadZipFile, IndexError):
        raise FrenchError("a file from French's data library isn't a zip with a CSV in it") \
            from None
    header, rows = None, []
    for line in text.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if header is None:
            if len(cells) > 1 and not cells[0] and all(cells[1:]):
                header = cells[1:]
            continue
        if _DAY.fullmatch(cells[0]) and len(cells) == len(header) + 1:
            rows.append(cells)
        elif rows:
            break  # the daily rows have ended
    known = {name.lower(): ours for name, ours in columns.items()}
    if header is None or not rows or {h.lower() for h in header} != set(known):
        raise FrenchError(f"a file from French's data library has columns {header}, not "
                          f"{list(columns)}: its layout may have changed (see french.py)")
    table = pd.DataFrame(rows, columns=["date", *(known[h.lower()] for h in header)])
    table["date"] = pd.to_datetime(table["date"], format="%Y%m%d")
    values = table.drop(columns="date").astype(float)
    table[values.columns] = values.where(values > MISSING) / 100
    return table


def combine(bodies: dict[str, bytes]) -> pd.DataFrame:
    """The files joined on the days they all have, oldest first."""
    table = None
    for name, columns in FILES.items():
        part = parse(bodies[name], columns)
        table = part if table is None else table.merge(part, on="date", how="inner")
    table = table.dropna().sort_values("date").reset_index(drop=True)[["date", *COLUMNS]]
    if len(table) < MIN_DAYS:
        raise FrenchError(f"French's files gave {len(table):,} days; at least {MIN_DAYS:,} "
                          "were expected")
    largest = table[list(FACTORS)].abs().max().max()
    if largest > LARGEST_MOVE:
        raise FrenchError(f"a factor moved {largest:.0%} in a day in French's files: the "
                          "units may have changed (see french.py)")
    return table


def _checked_file(settings: Settings) -> Path:
    return settings.raw / "french" / "checked"


def refresh(settings: Settings, session=None, force: bool = False) -> bool:
    """Bring the table up to date. Returns whether anything changed. Unless
    forced, the site is asked at most once a week."""
    current = store.read_manifest(settings.lake)["tables"].get(SCHEMA.table, {})
    marker = _checked_file(settings)
    now = datetime.now(timezone.utc)
    if current and not force and marker.exists():
        try:
            since = now - datetime.fromisoformat(marker.read_text().strip())
        except ValueError:
            since = None
        if since is not None and since < timedelta(days=CHECK_EVERY_DAYS):
            log.info("factor_returns: checked %s days ago, not asking again yet", since.days)
            return False

    session = session or requests.Session()
    bodies = {name: _get(session, name) for name in FILES}
    digest = hashlib.sha256(b"".join(bodies[name] for name in FILES)).hexdigest()[:16]
    table = combine(bodies)
    latest = table["date"].iloc[-1].date()
    version = f"{latest}:{digest}"
    marker.parent.mkdir(parents=True, exist_ok=True)
    if current.get("version") == version:
        marker.write_text(now.isoformat(timespec="seconds"))
        log.info("factor_returns: up to date (through %s)", latest)
        return False
    had = span(settings.lake)
    if had is not None and latest < had[1]:
        raise FrenchError(f"French's files end {latest}, before what is already held "
                          f"({had[1]}): keeping what is held")
    for name, body in bodies.items():
        tmp = marker.parent / (name + ".tmp")
        tmp.write_bytes(body)
        store.replace_file(tmp, marker.parent / name)
    write(settings.lake, table, version=version)
    marker.write_text(now.isoformat(timespec="seconds"))
    log.info("factor_returns: loaded %s days, %s to %s", f"{len(table):,}",
             table["date"].iloc[0].date(), latest)
    return True


def write(lake: Path, table: pd.DataFrame, *, version: str, source: str = "french") -> None:
    lake.mkdir(parents=True, exist_ok=True)
    out = table.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.date  # DuckDB reads these as DATE
    tmp = lake / f"{SCHEMA.table}.parquet.tmp"
    out.to_parquet(tmp, index=False, compression="zstd")
    store.replace_file(tmp, lake / f"{SCHEMA.table}.parquet")
    store.record_table(lake, SCHEMA, rows=len(out), version=version, source=source)


def span(lake: Path):
    """(first day, last day) of the table, or None without one."""
    file = lake / f"{SCHEMA.table}.parquet"
    if not file.exists():
        return None
    dates = pd.read_parquet(file, columns=["date"])["date"]
    return pd.Timestamp(dates.min()).date(), pd.Timestamp(dates.max()).date()


def summary(lake: Path, since: str = "1999-01-01") -> pd.DataFrame:
    """Each factor's return a year: over the latest twelve months held, and since
    `since` (the start of the backtests), with that period's t-statistic."""
    file = lake / f"{SCHEMA.table}.parquet"
    if not file.exists():
        raise FrenchError("no factor returns loaded yet: run `cg factors --update`")
    table = pd.read_parquet(file)
    table["date"] = pd.to_datetime(table["date"])
    table = table.set_index("date")
    year = table.iloc[-252:]
    long = table[table.index >= since]
    rows = []
    for column, name in FACTORS.items():
        r = long[column]
        rows.append({"factor": column, "what": name,
                     "latest year": float((1 + year[column]).prod() - 1),
                     "a year since": float(r.mean() * 252),
                     "t": float(r.mean() / r.std() * math.sqrt(len(r))) if r.std() > 0
                     else math.nan})
    out = pd.DataFrame(rows)
    out.attrs.update(first=table.index[0].date(), last=table.index[-1].date(), days=len(table),
                     since=long.index[0].date() if len(long) else None)
    return out
