"""Short interest, from FINRA: the `short_interest` table.

Twice a month every broker reports how many shares of each security its
customers and its own accounts are short, as of a settlement date: the 15th
and the last business day of the month, or the business day before. FINRA
adds the reports up and publishes one figure per security on the seventh
business day after the settlement date. Heavily shorted stocks have tended to
do worse than the rest, so it is a warning worth having.

One file per settlement date, about 2 MB, free and without an account, from
29 December 2017. A file names each security by the symbol it traded under
on that date, and has no other identifier: the research code matches symbols
to the vendor's tickers through its record of ticker changes (data.py).

Rows: settlement, symbol, market (NYSE, NNM, ARCA, OTC ...), short_interest
(shares short on the settlement date), avg_daily_volume (shares a day over
the cycle) and days_to_cover (the first over the second; missing when
nothing traded).
"""

from __future__ import annotations

import calendar
import csv
import gzip
import io
import logging
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from . import store
from .config import Settings
from .sharadar import TableSchema

log = logging.getLogger(__name__)

SITE = "https://cdn.finra.org/equity/otcmarket/biweekly/"
FIRST = date(2017, 12, 29)  # the earliest settlement date FINRA still serves
SCHEMA = TableSchema(
    "short_interest",
    {"settlement": "DATE", "symbol": "VARCHAR", "market": "VARCHAR",
     "short_interest": "BIGINT", "avg_daily_volume": "BIGINT", "days_to_cover": "DOUBLE"},
    ("settlement", "symbol"))
COLUMNS = {  # FINRA's column -> ours
    "settlementDate": "settlement", "symbolCode": "symbol", "marketClassCode": "market",
    "currentShortPositionQuantity": "short_interest",
    "averageDailyVolumeQuantity": "avg_daily_volume", "daysToCoverQuantity": "days_to_cover",
}
PUBLISHED_AFTER = 7  # business days from the settlement date to publication
LOOK_BACK = 4  # days before the 15th or the month end a settlement date can fall
NO_COVER = 999.0  # FINRA writes 999.99 days to cover when nothing traded
MIN_ROWS = 5_000  # a file with fewer securities was cut short
PAUSE = 0.3  # seconds between requests
TIMEOUT = 120


class FinraError(RuntimeError):
    pass


def name(settlement: date) -> str:
    return f"shrt{settlement:%Y%m%d}.csv"


def cycles(since: date, until: date) -> list[list[date]]:
    """For each settlement cycle from `since` to `until`, the days it can fall on,
    likeliest first: the 15th or the month's last day if a weekday, else the
    weekdays just before (a holiday moves it back too)."""
    out = []
    year, month = since.year, since.month
    while date(year, month, 1) <= until:
        for anchor in (date(year, month, 15),
                       date(year, month, calendar.monthrange(year, month)[1])):
            days = [anchor - timedelta(days=back) for back in range(LOOK_BACK + 1)]
            days = [d for d in days if d.weekday() < 5]
            if days and since <= days[0] <= until:
                out.append(days)
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return out


def _get(session, settlement: date) -> bytes | None:
    """The file for a settlement date, or None when FINRA has none for that day."""
    try:
        response = session.get(SITE + name(settlement), timeout=TIMEOUT,
                               headers={"User-Agent": "crispyguide (personal research)"})
    except requests.RequestException as exc:
        raise FinraError(f"couldn't reach FINRA for {name(settlement)}: "
                         f"{type(exc).__name__}") from None
    if response.status_code in (403, 404):  # how its file store says "no such file"
        return None
    if response.status_code != 200:
        raise FinraError(f"FINRA answered {response.status_code} for {name(settlement)}")
    return response.content


def parse(body: bytes, settlement: date) -> pd.DataFrame:
    """One settlement date's file as rows of SCHEMA. Fields are separated by "|".
    Newer files quote every field; older ones quote none, and a quote mark there
    is part of a name."""
    quoted = body.lstrip()[:1] == b'"'
    try:
        raw = pd.read_csv(io.BytesIO(body), sep="|", dtype=str, keep_default_na=False,
                          encoding="latin-1", on_bad_lines="skip",
                          quoting=csv.QUOTE_MINIMAL if quoted else csv.QUOTE_NONE)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        raise FinraError(f"{name(settlement)} isn't the table FINRA usually publishes") from None
    missing = [c for c in COLUMNS if c not in raw.columns]
    if missing:
        raise FinraError(f"{name(settlement)} lacks the columns {missing}: FINRA's layout "
                         "may have changed (see finra.py)")
    table = raw[list(COLUMNS)].rename(columns=COLUMNS)
    table["settlement"] = pd.to_datetime(table["settlement"], errors="coerce").dt.date
    if len(table) < MIN_ROWS or set(table["settlement"]) != {settlement}:
        raise FinraError(f"{name(settlement)} has {len(table):,} rows dated "
                         f"{sorted(map(str, set(table['settlement'])))[:3]}: not one whole "
                         "settlement date")
    for column in ("short_interest", "avg_daily_volume"):
        table[column] = pd.to_numeric(table[column], errors="coerce").astype("Int64")
    cover = pd.to_numeric(table["days_to_cover"], errors="coerce")
    table["days_to_cover"] = cover.where(cover < NO_COVER)
    table = table[(table["symbol"] != "") & table["short_interest"].notna()]
    return table.drop_duplicates(["settlement", "symbol"]).reset_index(drop=True)


def held(lake: Path) -> pd.DataFrame | None:
    file = lake / f"{SCHEMA.table}.parquet"
    return pd.read_parquet(file) if file.exists() else None


def refresh(settings: Settings, session=None, today: date | None = None,
            pause: float = PAUSE) -> bool:
    """Fetch the settlement dates not yet held. Returns whether anything changed.

    The first run loads every date since FIRST (about 220 files); later runs ask
    only for cycles after the latest one held, and only once FINRA is due to have
    published them.
    """
    today = today or date.today()
    have = held(settings.lake)
    latest = None if have is None or have.empty else max(have["settlement"])
    since = FIRST if latest is None else latest + timedelta(days=1)
    # Seven business days is at least nine calendar days.
    due = [days for days in cycles(since, today - timedelta(days=PUBLISHED_AFTER + 2))]
    if not due:
        log.info("short_interest: up to date (settlement %s)", latest)
        return False
    session = session or requests.Session()
    kept = settings.raw / "finra"
    kept.mkdir(parents=True, exist_ok=True)
    tables, missed = [], []
    for days in due:
        for settlement in days:
            file = kept / (name(settlement) + ".gz")
            body = gzip.decompress(file.read_bytes()) if file.exists() else None
            if body is None:
                body = _get(session, settlement)
                if pause:
                    time.sleep(pause)
                if body is None:
                    continue
                tmp = file.with_suffix(".tmp")
                tmp.write_bytes(gzip.compress(body, compresslevel=6))
                store.replace_file(tmp, file)
            tables.append(parse(body, settlement))
            break
        else:
            missed.append(days[0])
    # The newest cycle may simply not be out yet; an older gap is worth a line.
    for day in missed[:-1] if missed and missed[-1] == due[-1][0] else missed:
        log.warning("short_interest: FINRA has no file for the cycle of %s", day)
    if not tables:
        log.info("short_interest: nothing new yet (settlement %s held)", latest)
        return False
    new = pd.concat(tables, ignore_index=True)
    table = new if have is None else pd.concat([have, new], ignore_index=True)
    table = table.drop_duplicates(["settlement", "symbol"], keep="last")
    table = table.sort_values(["settlement", "symbol"]).reset_index(drop=True)
    write(settings.lake, table)
    log.info("short_interest: loaded %s settlement dates, now %s to %s",
             new["settlement"].nunique(), min(table["settlement"]), max(table["settlement"]))
    return True


def write(lake: Path, table: pd.DataFrame, *, source: str = "finra") -> None:
    lake.mkdir(parents=True, exist_ok=True)
    out = table[list(SCHEMA.columns)].copy()
    out["settlement"] = pd.to_datetime(out["settlement"]).dt.date  # DuckDB reads these as DATE
    tmp = lake / f"{SCHEMA.table}.parquet.tmp"
    out.to_parquet(tmp, index=False, compression="zstd")
    store.replace_file(tmp, lake / f"{SCHEMA.table}.parquet")
    store.record_table(lake, SCHEMA, rows=len(out), version=str(max(out["settlement"])),
                       source=source)


def summary(lake: Path, symbols=()) -> tuple[dict, pd.DataFrame]:
    """What is held (first and last settlement date, how many dates, securities on
    the last), and the last two figures for each symbol asked for."""
    table = held(lake)
    if table is None or table.empty:
        raise FinraError("no short interest loaded yet: run `cg short --update`")
    dates = sorted(set(table["settlement"]))
    last = table[table["settlement"] == dates[-1]]
    info = {"first": dates[0], "last": dates[-1], "dates": len(dates), "securities": len(last)}
    wanted = [s.upper().replace(".", "") for s in symbols]
    recent = table[table["settlement"].isin(dates[-2:]) & table["symbol"].isin(wanted)]
    return info, recent.sort_values(["symbol", "settlement"]).reset_index(drop=True)
