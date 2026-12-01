"""Economic and market series from FRED, the St. Louis Fed's data service: the
`macro` table.

FRED adds what the Treasury's yield curve (rates.py) doesn't cover: volatility,
credit spreads, the policy rate, and the economic releases (jobs, prices,
output). It needs a free API key in FRED_API_KEY; without one this source is
skipped. This product uses the FRED® API but is not endorsed or certified by the
Federal Reserve Bank of St. Louis; FRED's terms of use apply to what it serves.

The table is built so that nothing can be read before it was public:

    series, date, value, known_from, known_until, date_estimated

`date` is the period a figure describes; `known_from` to `known_until` is when
that value was the published one (`known_until` is empty for the current value).
The economic releases are revised, sometimes for years, and FRED keeps every
version with the dates it stood: all of them are stored, so the series can be
read as it was on any day. A backtest that used today's revised unemployment
rate for 2008 would know more than anyone did at the time.

`date_estimated` marks rows whose `known_from` is assumed, not on record: market
series (taken as known the next business day, which is when this system can
first have them), and observations older than FRED's record of a release's
versions (given the release's usual delay).

The key travels in the request's address (FRED offers no other way), so no
address or library error text is ever logged or put in an error message here.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

from . import store
from .config import Settings
from .sharadar import TableSchema

log = logging.getLogger(__name__)

API = "https://api.stlouisfed.org/fred/series/observations"
START = "1990-01-01"  # as far back as the Treasury yields go
EVER = ("1776-07-04", "9999-12-31")  # FRED's own "all of time": every version of a figure
PAGE = 100_000  # the most rows FRED returns at once
TIMEOUT = 120
MIN_ROWS = 100  # fewer than this for a series means something went wrong
NOTICE = ("This product uses the FRED® API but is not endorsed or certified by the Federal "
          "Reserve Bank of St. Louis.")


@dataclass(frozen=True)
class Series:
    id: str
    name: str
    unit: str
    revised: bool = False  # an economic release, kept with every version published
    delay: int = 1  # days from `date` to publication, where FRED has no record of it


SERIES = (
    Series("VIXCLS", "VIX: the S&P 500's expected volatility", "percent a year"),
    Series("BAA10Y", "Baa corporate bond yield over the 10-year Treasury (Moody's)",
           "percentage points"),
    Series("BAMLH0A0HYM2", "High-yield bond spread over Treasuries (ICE BofA; FRED keeps "
           "3 years)", "percentage points"),
    Series("BAMLC0A0CM", "Investment-grade bond spread over Treasuries (ICE BofA; FRED "
           "keeps 3 years)", "percentage points"),
    Series("DFF", "Federal funds rate", "percent a year"),
    Series("T10YIE", "Inflation expected over the next 10 years (from Treasury prices)",
           "percent a year"),
    Series("ICSA", "New claims for unemployment benefit, week ending on the date", "claims",
           revised=True, delay=5),
    Series("UNRATE", "Unemployment rate, month beginning on the date", "percent",
           revised=True, delay=35),
    Series("PAYEMS", "Jobs on nonfarm payrolls, month beginning on the date", "thousands",
           revised=True, delay=35),
    Series("CPIAUCSL", "Consumer price index, month beginning on the date", "index",
           revised=True, delay=45),
    Series("CPILFESL", "Consumer price index excluding food and energy", "index",
           revised=True, delay=45),
    Series("INDPRO", "Industrial production, month beginning on the date", "index",
           revised=True, delay=45),
)
BY_ID = {s.id: s for s in SERIES}
COLUMNS = ["series", "date", "value", "known_from", "known_until", "date_estimated"]
SCHEMA = TableSchema(
    "macro",
    {"series": "VARCHAR", "date": "DATE", "value": "DOUBLE", "known_from": "DATE",
     "known_until": "DATE", "date_estimated": "BOOLEAN"},
    ("series", "date", "known_from"),
)


class FredError(RuntimeError):
    pass


class Fred:
    def __init__(self, key: str, session=None, pause: float = 0.6):
        self._key = key
        self._session = session or requests.Session()
        self._pause = pause  # FRED allows 120 requests a minute; this stays under it

    def observations(self, series: str, versions: bool = False) -> list[dict]:
        """A series' observations since START: as they stand today, or with
        `versions` every value each one has had and the dates it stood."""
        params = {"series_id": series, "file_type": "json", "observation_start": START,
                  "limit": PAGE}
        if versions:
            params["realtime_start"], params["realtime_end"] = EVER
        rows, offset = [], 0
        while True:
            body = self._get({**params, "offset": offset})
            got = body.get("observations")
            if not isinstance(got, list):
                raise FredError(f"{series}: FRED's answer has no observations")
            rows.extend(got)
            offset += len(got)
            if not got or offset >= int(body.get("count", 0)):
                return rows

    def _get(self, params: dict) -> dict:
        # Nothing from `requests` is passed on: its messages and the response's
        # address both contain the key.
        time.sleep(self._pause)
        try:
            response = self._session.get(API, params={**params, "api_key": self._key},
                                         timeout=TIMEOUT)
        except requests.RequestException as exc:
            raise FredError(f"{params['series_id']}: couldn't reach FRED "
                            f"({type(exc).__name__})") from None
        try:
            body = response.json()
        except ValueError:
            body = {}
        if response.status_code != 200 or not isinstance(body, dict):
            said = str(body.get("error_message", "")) if isinstance(body, dict) else ""
            raise FredError(f"{params['series_id']}: FRED answered {response.status_code}"
                            + (f": {said.replace(self._key, '<key>')[:200]}" if said else ""))
        return body


def _values(observations: list[dict]) -> pd.DataFrame:
    """The observations with a number for a value (FRED writes "." for none)."""
    frame = pd.DataFrame(observations, columns=["date", "value", "realtime_start",
                                                "realtime_end"])
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["value"]).reset_index(drop=True)
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d")
    return frame


def market_rows(series: Series, observations: list[dict]) -> pd.DataFrame:
    """A series that is never revised: one row per day, known the next business day."""
    frame = _values(observations)
    frame["known_from"] = frame["date"] + pd.offsets.BDay(1)
    frame["known_until"] = pd.NaT
    frame["date_estimated"] = True
    frame.insert(0, "series", series.id)
    return frame[COLUMNS]


def release_rows(series: Series, observations: list[dict]) -> pd.DataFrame:
    """An economic release: every version of every figure, with the dates it stood."""
    frame = _values(observations)
    current = frame["realtime_end"] == EVER[1]
    frame["known_from"] = pd.to_datetime(frame["realtime_start"], format="%Y-%m-%d")
    frame["known_until"] = pd.to_datetime(frame["realtime_end"].where(~current),
                                          format="%Y-%m-%d")
    frame["date_estimated"] = False
    if frame.empty:
        frame.insert(0, "series", series.id)
        return frame[COLUMNS]
    # FRED's record of versions starts on some day; every older observation shows
    # that day as its first publication. Those get the release's usual delay.
    record_starts = frame["known_from"].min()
    first = frame.groupby("date")["known_from"].transform("min")
    waited = (first - frame["date"]).dt.days
    on_record = first != record_starts
    usual = int(waited[on_record].median()) if on_record.any() else series.delay
    too_old = ~on_record & (waited > usual + max(usual, 10))
    assumed = too_old & (frame["known_from"] == first)
    frame.loc[assumed, "known_from"] = frame.loc[assumed, "date"] + pd.Timedelta(days=usual)
    frame.loc[assumed, "date_estimated"] = True
    frame.insert(0, "series", series.id)
    return frame[COLUMNS]


def fetch(client: Fred, series: Series) -> pd.DataFrame:
    observations = client.observations(series.id, versions=series.revised)
    rows = (release_rows if series.revised else market_rows)(series, observations)
    if len(rows) < MIN_ROWS:
        raise FredError(f"{series.id}: only {len(rows)} usable rows came back")
    return rows


def held(lake: Path) -> pd.DataFrame:
    """The macro table as it is in the lake (empty if it isn't there yet)."""
    file = lake / "macro.parquet"
    if not file.exists():
        return pd.DataFrame(columns=COLUMNS)
    frame = pd.read_parquet(file)
    for column in ("date", "known_from", "known_until"):
        frame[column] = pd.to_datetime(frame[column])
    return frame


def refresh(settings: Settings, session=None, pause: float = 0.6) -> bool:
    """Reload every series from FRED. A series that fails keeps the rows already
    held, and the failure is raised once the rest is saved. Returns whether the
    table changed."""
    if not settings.fred_key:
        raise FredError("FRED_API_KEY is not set: put it in .env")
    client = Fred(settings.fred_key, session, pause)
    before = held(settings.lake)
    parts, failed = [], []
    for series in SERIES:
        old = before[before["series"] == series.id]
        try:
            new = fetch(client, series)
            if len(old) and new["date"].max() < old["date"].max():
                raise FredError(f"{series.id}: FRED's data ends {new['date'].max().date()}, "
                                f"before what is held ({old['date'].max().date()})")
            parts.append(new)
        except FredError as exc:
            log.warning("macro: %s", exc)
            failed.append(series.id)
            parts.append(old)
    table = pd.concat(parts, ignore_index=True)
    if table.empty:
        raise FredError("nothing could be fetched from FRED: " + ", ".join(failed))
    table = table.sort_values(["series", "date", "known_from"]).reset_index(drop=True)
    table["value"] = table["value"].astype(float)
    table["date_estimated"] = table["date_estimated"].astype(bool)
    digest = hashlib.sha256(
        pd.util.hash_pandas_object(table, index=False).to_numpy().tobytes()).hexdigest()
    version = f"{table['known_from'].max().date()}:{digest[:12]}"
    current = store.read_manifest(settings.lake)["tables"].get("macro", {})
    changed = current.get("version") != version
    if changed:
        write(settings.lake, table, version=version)
        log.info("macro: loaded %s rows for %d series, latest %s", f"{len(table):,}",
                 table["series"].nunique(), table["date"].max().date())
    else:
        log.info("macro: up to date")
    if failed:
        raise FredError("couldn't refresh " + ", ".join(failed) + "; kept what was held")
    return changed


def write(lake: Path, table: pd.DataFrame, *, version: str, source: str = "fred") -> None:
    lake.mkdir(parents=True, exist_ok=True)
    out = table[COLUMNS].copy()
    for column in ("date", "known_from"):
        out[column] = pd.to_datetime(out[column]).dt.date  # DuckDB reads these as DATE
    until = pd.to_datetime(out["known_until"])
    out["known_until"] = [None if pd.isna(d) else d.date() for d in until]
    tmp = lake / "macro.parquet.tmp"
    out.to_parquet(tmp, index=False, compression="zstd")
    store.replace_file(tmp, lake / "macro.parquet")
    store.record_table(lake, SCHEMA, rows=len(out), version=version, source=source)


def summary(lake: Path) -> pd.DataFrame:
    """Each series as it stands: its latest figure, the period that is for, when
    it came out, and the figure for a year earlier."""
    table = held(lake)
    if table.empty:
        raise FredError("no macro data loaded yet: set FRED_API_KEY and run `cg macro --update`")
    now = table[table["known_until"].isna()]
    rows = []
    for series in SERIES:
        s = now[now["series"] == series.id].sort_values("date")
        if s.empty:
            continue
        last = s.iloc[-1]
        earlier = s[s["date"] <= last["date"] - pd.DateOffset(years=1)]
        rows.append({"series": series.id, "what": series.name, "unit": series.unit,
                     "latest": last["value"], "for": last["date"].date(),
                     "published": last["known_from"].date(),
                     "a year before": earlier["value"].iloc[-1] if len(earlier) else float("nan"),
                     "since": s["date"].iloc[0].date()})
    return pd.DataFrame(rows)
