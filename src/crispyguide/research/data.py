"""Point-in-time access to the lake.

Everything here answers "what was known at the close on date D":

- Prices are adjusted closes (`closeadj`, which includes dividends and spinoffs),
  so returns computed from them are total returns.
- Delisted companies stay in the data. Their prices simply stop.
- Fundamentals are the as-reported trailing twelve months (dimension ART) and are
  matched on filing date, so a quarter only counts once it was public.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Iterable, Sequence
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from .. import store

# Ordinary US-listed common stock. Secondary share classes (GOOG next to GOOGL)
# are left out so a strategy can't hold the same company twice.
STOCK_CATEGORIES = ("Domestic Common Stock", "Domestic Common Stock Primary Class")
BENCHMARK = "SPY"
RISK_FREE = "BIL"  # 1-3 month T-bill ETF: the cash proxy and the risk-free rate
# Before that fund existed (May 2007), T-bills are modelled from the 3-month
# Treasury yield less the fund's fee. Since 2007 the model has run 0.14% a year
# above the fund, which is that fee: see Dataset.cash_returns.
CASH_YIELD = "yield_3m"
CASH_FEE = 0.0014  # a year
RATES_STALE_DAYS = 5  # a yield older than this many days counts as missing
STALE_PRICE_DAYS = 5  # a price older than this many trading days counts as missing
FUNDAMENTALS_MAX_AGE_DAYS = 400  # ignore the latest filing when it is older than this
ADV_WINDOW = 63  # trading days in the average dollar volume
INSIDER_WINDOW_DAYS = 182  # calendar days of filings counted as "the past 6 months"
INSIDER_RECENT_DAYS = 91  # and as "the past 3 months"
# What makes an insider purchase a decision to buy in the market, rather than an
# allocation (see insider_activity):
INSIDER_DEAL_BUYERS = 4  # this many insiders, same day and price: an offering
INSIDER_PRICE_BAND = (0.8, 1.25)  # of that day's close; outside it, not a market trade
INSIDER_SEASONING_DAYS = 365  # after listing, while IPO allocations are still being filed
FILING_FRESH_DAYS = 365  # an annual report counts until the next one is due
# Results announcements: 8-K filings under "Results of Operations and Financial
# Condition" (the vendor's event code 22), which is where earnings are released.
EARNINGS_EVENT = "22"
EARNINGS_WINDOW = (1, 1)  # trading days before and after the announcement day
EARNINGS_FRESH_DAYS = 63  # trading days an announcement's reaction counts for
QUARTER_FRESH_DAYS = 135  # calendar days a quarterly filing counts as the latest
# What the rotation's economic filters read (Dataset.credit_stress, jobless_rise).
CREDIT_SPREAD = "BAA10Y"  # Moody's Baa corporate bond yield less the 10-year Treasury
SPREAD_AVERAGE = 21  # trading days a spread is averaged over: one day's jump doesn't count
SPREAD_YEAR = 252  # trading days its low is taken over
SPREAD_STALE_DAYS = 10  # a spread older than this many days counts as missing
JOBLESS_RATE = "UNRATE"
JOBLESS_AVERAGE = 3  # months the unemployment rate is averaged over, as in the Sahm rule
JOBLESS_YEAR = 12  # months before the latest that its low is taken over
# The latest month reported began longer ago than this: missing. A report is normally
# 5 to 9 weeks behind the start of its month; the 2025 shutdown left it 16 behind.
JOBLESS_STALE_DAYS = 125
# FINRA publishes a settlement date's short interest on the seventh business day
# after it, perhaps after the close: it counts as known from the eighth trading day.
SHORT_KNOWN_AFTER = 8
SHORT_STALE_DAYS = 45  # calendar days from the settlement date; older counts as missing
SHORT_CHANGE_CYCLES = 6  # the ratio is compared with the one six cycles (three months) before
FILING_MEASURES = ("risk_cosine", "risk_jaccard", "risk_semantic", "risk_new_share",
                   "risk_dropped_share", "risk_length_change", "sim_cosine", "mdna_cosine")


def as_dates(values) -> pd.DatetimeIndex:
    """Normalise dates from DuckDB, pandas or strings to one resolution."""
    return pd.DatetimeIndex(pd.to_datetime(values)).as_unit("ns")


def data_version(lake: Path) -> dict[str, str]:
    """The vendor version of every table, recorded with each backtest."""
    tables = store.read_manifest(lake)["tables"]
    return {name: meta["version"] for name, meta in sorted(tables.items())}


def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily returns from a wide price panel.

    A missing price gives a return of zero. After a delisting that means the
    position is held as cash at the last traded price; across a trading halt the
    whole move lands on the first day prices resume.
    """
    return (prices / prices.ffill().shift(1) - 1).fillna(0.0)


def rebalance_dates(calendar: pd.DatetimeIndex, frequency: str) -> pd.DatetimeIndex:
    """The last trading day of each month, quarter or week in the calendar."""
    periods = {"monthly": "M", "quarterly": "Q", "weekly": "W"}
    if frequency not in periods:
        raise ValueError(f"rebalance must be one of {', '.join(periods)}, not {frequency!r}")
    last = pd.Series(calendar, index=calendar).groupby(calendar.to_period(periods[frequency])).max()
    return as_dates(last.to_numpy())


SHARED_PANELS = ("stock_prices", "stock_prices_filled", "stock_returns")


def _dates_key(dates) -> str:
    text = ",".join(str(pd.Timestamp(d).date()) for d in dates)
    return hashlib.sha1(text.encode()).hexdigest()[:16]


class Dataset:
    """Read-only view of the lake for research. Loads lazily and caches what it loads.

    One instance can be shared between threads (the web app does this).

    With `memoize`, derived panels and snapshots are kept too: right for a process
    that runs many backtests (a sweep worker), wasteful for the long-lived web app.
    `shared` is a folder written by export_shared(): its panels are memory-mapped
    rather than loaded, so any number of worker processes share one copy.
    """

    def __init__(self, lake: Path, memoize: bool = False, shared: Path | None = None):
        self.lake = lake
        self.version = data_version(lake)
        self.memoize = memoize
        self.shared = shared
        self._lock = threading.RLock()  # reentrant: one cached panel can be built from another
        self._cache: dict[object, pd.DataFrame] = {}
        self.calendar = self._load_calendar()
        if shared is not None:
            self._map_shared(shared)

    def query(self, sql: str, params: dict | None = None) -> pd.DataFrame:
        with closing(store.connect(self.lake, sandbox=True)) as con:
            return con.execute(sql, params or {}).df()

    def _cached(self, key, load):
        with self._lock:
            if key not in self._cache:
                self._cache[key] = load()
            return self._cache[key]

    def _memo(self, key, load):
        """Kept only when memoize is on; otherwise built fresh for each caller."""
        if self.memoize or key in self._cache:
            return self._cached(key, load)
        return load()

    def export_shared(self, folder: Path, snapshot_dates=()) -> None:
        """Write the stock panels, and the snapshots for each list of dates, where
        other processes can map them: see `shared`."""
        folder.mkdir(parents=True, exist_ok=True)
        prices = self.stock_prices()
        panels = {"stock_prices": prices,
                  "stock_prices_filled": prices.ffill(limit=STALE_PRICE_DAYS),
                  "stock_returns": to_returns(prices)}
        for key, frame in panels.items():
            np.save(folder / f"{key}.npy", frame.to_numpy())
        (folder / "columns.json").write_text(json.dumps(list(prices.columns)), encoding="utf-8")
        for dates in snapshot_dates:
            key = _dates_key(dates)
            self._query_snapshot(dates).to_parquet(folder / f"snapshot-{key}.parquet",
                                                   index=False)
            if "insiders" in self.version:
                self._query_insiders(dates).to_parquet(folder / f"insiders-{key}.parquet",
                                                       index=False)

    def _map_shared(self, folder: Path) -> None:
        columns = json.loads((folder / "columns.json").read_text(encoding="utf-8"))
        for key in SHARED_PANELS:
            values = np.load(folder / f"{key}.npy", mmap_mode="r")
            if values.shape != (len(self.calendar), len(columns)):
                raise ValueError(f"shared panel {key} doesn't match this lake")
            self._cache[key] = pd.DataFrame(values, index=self.calendar,
                                            columns=pd.Index(columns, dtype=object), copy=False)

    def _load_calendar(self) -> pd.DatetimeIndex:
        if "funds" not in self.version:
            raise ValueError("the lake has no funds table, which the calendar and benchmark need")
        dates = self.query(
            "SELECT DISTINCT date FROM funds WHERE ticker = $t ORDER BY date", {"t": BENCHMARK}
        )
        if dates.empty:
            raise ValueError(f"no {BENCHMARK} prices in the lake; it sets the trading calendar")
        return as_dates(dates["date"])

    def _wide(self, sql: str, params: dict, column: str = "closeadj") -> pd.DataFrame:
        """Rows of (ticker, date, column) from `sql` as a dates x tickers panel on the calendar.

        With full history that's tens of millions of rows. A pandas pivot of them
        needs about ten times the panel's memory, so DuckDB numbers the tickers and
        hands over plain arrays, which fill the panel directly.
        """
        with closing(store.connect(self.lake, sandbox=True)) as con:
            tickers = [r[0] for r in con.execute(
                f"SELECT DISTINCT ticker FROM ({sql}) ORDER BY ticker", params).fetchall()]
            got = con.execute(
                f"""
                WITH src AS ({sql}),
                codes AS (SELECT ticker, CAST(row_number() OVER (ORDER BY ticker) - 1 AS INTEGER)
                          AS code FROM (SELECT DISTINCT ticker FROM src))
                SELECT codes.code, src.date, CAST(src.{column} AS DOUBLE) AS value
                FROM src JOIN codes USING (ticker)
                """, params).fetchnumpy()
        values = np.ma.filled(got["value"], np.nan)
        rows = self.calendar.get_indexer(as_dates(got["date"]))
        keep = rows >= 0  # dates off the SPY calendar are dropped, as before
        wide = np.full((len(self.calendar), len(tickers)), np.nan)
        wide[rows[keep], np.asarray(got["code"])[keep]] = values[keep]
        return pd.DataFrame(wide, index=self.calendar, columns=pd.Index(tickers, dtype=object))

    def stock_prices(self) -> pd.DataFrame:
        """Adjusted closes for every candidate stock, live or delisted: dates x tickers."""
        return self._cached(
            "stock_prices",
            lambda: self._wide(
                """
                SELECT s.ticker, s.date, s.closeadj FROM stocks s
                JOIN tickers t ON t.ticker = s.ticker AND t."table" = 'stocks'
                WHERE list_contains($categories, t.category)
                  AND coalesce(t.exchange, '') <> 'OTC'
                """,
                {"categories": list(STOCK_CATEGORIES)},
            ),
        )

    def stock_prices_filled(self) -> pd.DataFrame:
        """stock_prices with short gaps carried forward: a price older than
        STALE_PRICE_DAYS counts as missing. Filling only looks backwards."""
        return self._memo("stock_prices_filled",
                          lambda: self.stock_prices().ffill(limit=STALE_PRICE_DAYS))

    def stock_returns(self) -> pd.DataFrame:
        """Daily returns of stock_prices (see to_returns)."""
        return self._memo("stock_returns", lambda: to_returns(self.stock_prices()))

    def fund_prices(self, tickers: Iterable[str]) -> pd.DataFrame:
        """Adjusted closes for funds: dates x tickers. The T-bill fund's history is
        carried back before its launch from Treasury yields (see cash_returns)."""
        tickers = tuple(sorted(set(tickers)))

        def load():
            prices = self._wide(
                "SELECT ticker, date, closeadj FROM funds WHERE list_contains($tickers, ticker)",
                {"tickers": list(tickers)},
            )
            if RISK_FREE in prices.columns:
                prices[RISK_FREE] = self._with_cash_history(prices[RISK_FREE])
            return prices

        return self._cached(("fund_prices", tickers), load).reindex(columns=list(tickers))

    def rates(self) -> pd.DataFrame | None:
        """Treasury yields in percent a year (yield_3m ... yield_30y), on the trading
        calendar, or None when the lake has no rates table. Each day's curve is
        published before the stock market closes, so a row is what was known at that
        close; on a day the bond market was shut it is the last curve published."""
        if "rates" not in self.version:
            return None

        def load():
            raw = self.query("SELECT * FROM rates ORDER BY date")
            raw["date"] = as_dates(raw["date"])
            raw = raw.set_index("date")
            both = raw.reindex(raw.index.union(self.calendar)).ffill(limit=RATES_STALE_DAYS)
            return both.reindex(self.calendar)

        return self._cached("rates", load)

    def _symbol_history(self) -> pd.DataFrame:
        """The symbol each candidate stock traded under, and when: ticker, symbol,
        since and until (NaT for an open end; until is the first day of the next
        symbol). The vendor files a company's whole history under its latest
        ticker; FINRA names a security by its symbol at the time, without the dot
        of a share class (BRKB for BRK.B). A delisted company whose symbol was
        reused carries a number after it here (FB1): it is listed under the
        symbol without the number too."""

        def load():
            stocks = self.query(
                "SELECT ticker, max(isdelisted) = 'Y' AS delisted FROM tickers "
                'WHERE "table" = \'stocks\' AND list_contains($categories, category) '
                "GROUP BY ticker", {"categories": list(STOCK_CATEGORIES)})
            actions = self.corporate_actions()
            changes = actions[actions["action"] == "tickerchangefrom"].sort_values("date")
            changes = {ticker: rows for ticker, rows in changes.groupby("ticker")}

            def plain(symbol: str) -> str:
                return symbol.replace(".", "").replace("-", "")

            rows = []
            for ticker, delisted in zip(stocks["ticker"], stocks["delisted"]):
                since = pd.NaT
                renamed = changes.get(ticker)
                if renamed is not None:
                    for day, was in zip(renamed["date"], renamed["contraticker"]):
                        if isinstance(was, str) and was:
                            rows.append((ticker, plain(was), since, day))
                            since = day
                rows.append((ticker, plain(ticker), since, pd.NaT))
                unnumbered = re.sub(r"\d+$", "", plain(ticker))
                if delisted and unnumbered and unnumbered != plain(ticker):
                    rows.append((ticker, unnumbered, since, pd.NaT))
            return pd.DataFrame(rows, columns=["ticker", "symbol", "since", "until"])

        return self._cached("symbol_history", load)

    def _short_interest(self) -> pd.DataFrame:
        """Every stock's short interest on every settlement date held: settlement,
        ticker, ratio (shares short / shares outstanding that day) and
        days_to_cover. A symbol is matched to the stock that traded under it then."""

        def load():
            raw = self.query(
                "SELECT settlement, symbol, short_interest, days_to_cover FROM short_interest")
            raw["settlement"] = as_dates(raw["settlement"])
            raw["symbol"] = raw["symbol"].astype(object)
            names = self._symbol_history()
            names = names.assign(symbol=names["symbol"].astype(object))
            both = raw.merge(names, on="symbol")
            both = both[(both["since"].isna() | (both["settlement"] >= both["since"]))
                        & (both["until"].isna() | (both["settlement"] < both["until"]))]
            # Shares outstanding on the day, not restated for later splits. Only the
            # company trading under the symbol that day has a row, which also settles
            # which of two companies a reused symbol meant.
            shares = self.query(
                """
                SELECT d.date AS settlement, d.ticker, d.marketcap * 1e6 / s.closeunadj AS shares
                FROM daily d JOIN stocks s ON s.ticker = d.ticker AND s.date = d.date
                WHERE d.marketcap > 0 AND s.closeunadj > 0
                  AND d.date IN (SELECT DISTINCT settlement FROM short_interest)
                """)
            shares["settlement"] = as_dates(shares["settlement"])
            shares["ticker"] = shares["ticker"].astype(object)
            both["ticker"] = both["ticker"].astype(object)
            both = both.merge(shares, on=["settlement", "ticker"])
            both["ratio"] = (both["short_interest"].astype(float) / both["shares"]).clip(0, 1)
            both = both.sort_values(["settlement", "ticker", "short_interest"])
            both = both.drop_duplicates(["settlement", "ticker"], keep="last")
            return both[["settlement", "ticker", "ratio", "days_to_cover"]].reset_index(drop=True)

        return self._cached("short_interest", load)

    def short_interest_coverage(self) -> pd.Timestamp | None:
        """The first day a short interest figure counts as known, or None without any."""
        if "short_interest" not in self.version:
            return None
        table = self._short_interest()
        if table.empty:
            return None
        return self._short_known(table["settlement"].min())

    def _short_known(self, settlement: pd.Timestamp) -> pd.Timestamp | None:
        row = self.calendar.searchsorted(settlement, side="right") - 1 + SHORT_KNOWN_AFTER
        return self.calendar[row] if 0 <= row < len(self.calendar) else None

    def short_interest(self, dates: Sequence[pd.Timestamp]) -> pd.DataFrame:
        """Short interest as known at each date: date, ticker, settlement, ratio
        (shares short / shares outstanding on the settlement date), days_to_cover,
        and ratio_change (the ratio less the one SHORT_CHANGE_CYCLES cycles before;
        missing without it). The latest settlement date published by then (see
        SHORT_KNOWN_AFTER), unless that is over SHORT_STALE_DAYS old. Empty when
        the lake has no short_interest table (see finra.py)."""
        columns = ["date", "ticker", "settlement", "ratio", "days_to_cover", "ratio_change"]
        if "short_interest" not in self.version or not len(dates):
            return pd.DataFrame(columns=columns)
        table = self._short_interest()
        by_day = {day: rows.set_index("ticker") for day, rows in table.groupby("settlement")}
        days = sorted(by_day)
        known = [self._short_known(day) for day in days]
        frames = []
        for date in sorted({pd.Timestamp(d) for d in dates}):
            public = [i for i, k in enumerate(known) if k is not None and k <= date]
            if not public or (date - days[public[-1]]).days > SHORT_STALE_DAYS:
                continue
            i = public[-1]
            now = by_day[days[i]]
            before = by_day[days[i - SHORT_CHANGE_CYCLES]]["ratio"] \
                if i >= SHORT_CHANGE_CYCLES else None
            change = now["ratio"] - before.reindex(now.index) if before is not None else np.nan
            frames.append(now.assign(ratio_change=change, date=date).reset_index())
        if not frames:
            return pd.DataFrame(columns=columns)
        return pd.concat(frames, ignore_index=True)[columns]

    def factor_returns(self) -> pd.DataFrame | None:
        """Daily returns of the standard factors (mkt_rf, smb, hml, rmw, cma, mom)
        and of T-bills (rf), from Kenneth French's data library, by date. None when
        the lake has no factor_returns table. It ends a month or two ago."""
        if "factor_returns" not in self.version:
            return None

        def load():
            raw = self.query("SELECT * FROM factor_returns ORDER BY date")
            raw["date"] = as_dates(raw["date"])
            return raw.set_index("date")

        return self._cached("factor_returns", load)

    def _earnings_events(self) -> pd.DataFrame:
        """Every results announcement of a candidate stock: ticker, row (the trading
        day of the announcement, as an index into the calendar; the next trading day
        when it came on a day the market was shut), known (the row its reaction
        window ends) and reaction: the stock's return less the benchmark's from the
        close before the window to the close that ends it."""

        def load():
            columns = ["ticker", "row", "known", "reaction"]
            if "events" not in self.version:
                return pd.DataFrame(columns=columns)
            events = self.query(
                "SELECT ticker, date FROM events "
                "WHERE list_contains(string_split(eventcodes, '|'), $code) ORDER BY date, ticker",
                {"code": EARNINGS_EVENT})
            prices = self.stock_prices_filled()
            before, after = EARNINGS_WINDOW
            column = prices.columns.get_indexer(events["ticker"])
            row = self.calendar.searchsorted(as_dates(events["date"]))
            usable = (column >= 0) & (row - before - 1 >= 0) & (row + after < len(self.calendar))
            events, column, row = events[usable], column[usable], row[usable]
            values = prices.to_numpy()
            market = self.fund_prices([BENCHMARK])[BENCHMARK].ffill().to_numpy()
            start, end = row - before - 1, row + after
            reaction = (values[end, column] / values[start, column]
                        - market[end] / market[start])
            out = pd.DataFrame({"ticker": events["ticker"].to_numpy(), "row": row,
                                "known": end, "reaction": reaction})
            return out.dropna(subset=["reaction"]).sort_values(["known", "row"])[columns]

        return self._cached("earnings_events", load)

    def earnings_coverage(self) -> pd.Timestamp | None:
        """The first day with a results announcement on record, or None without any.
        Before it a missing reaction means the record hadn't begun."""
        events = self._earnings_events()
        return None if events.empty else self.calendar[int(events["row"].min())]

    def earnings_reactions(self, dates: Sequence[pd.Timestamp]) -> pd.DataFrame:
        """How each stock moved, against the market, around its latest results
        announcement: date, ticker, reaction, days (trading days since the
        announcement). Only announcements whose window had closed by the date and
        that came within the past EARNINGS_FRESH_DAYS; a stock with none has no row."""
        events = self._earnings_events()
        frames = []
        for date in dates:
            i = self.calendar.get_loc(pd.Timestamp(date))
            seen = events[(events["known"] <= i) & (events["row"] >= i - EARNINGS_FRESH_DAYS)]
            latest = seen.groupby("ticker", sort=False).last()
            frames.append(pd.DataFrame({
                "date": pd.Timestamp(date), "ticker": latest.index,
                "reaction": latest["reaction"].to_numpy(),
                "days": i - latest["row"].to_numpy()}))
        if not frames:
            return pd.DataFrame(columns=["date", "ticker", "reaction", "days"])
        return pd.concat(frames, ignore_index=True)

    def quarterly_earnings(self, dates: Sequence[pd.Timestamp]) -> pd.DataFrame:
        """Each stock's latest quarterly net income to common shareholders (USD, as
        first reported) filed by each date and within QUARTER_FRESH_DAYS, with the
        same quarter's a year earlier if that was public too: date, ticker, filed,
        earned, earned_prior."""
        if not len(dates):
            return pd.DataFrame(columns=["date", "ticker", "filed", "earned", "earned_prior"])
        return self._by_dates("quarterly", dates, self._query_quarterly)

    def _query_quarterly(self, dates) -> pd.DataFrame:
        frame = self.query(
            f"""
            WITH rd AS (SELECT CAST(unnest($dates) AS DATE) AS asof),
            latest AS (
                SELECT rd.asof, f.ticker, f.calendardate, f.date AS filed,
                       f.netinccmnusd AS earned
                FROM rd JOIN fundamentals f
                  ON f.dimension = 'ARQ' AND f.date <= rd.asof
                 AND f.date > rd.asof - INTERVAL {QUARTER_FRESH_DAYS} DAY
                QUALIFY row_number() OVER (
                    PARTITION BY rd.asof, f.ticker ORDER BY f.calendardate DESC, f.date DESC) = 1
            ),
            prior AS (
                SELECT latest.asof, latest.ticker, p.netinccmnusd AS earned_prior
                FROM latest JOIN fundamentals p
                  ON p.ticker = latest.ticker AND p.dimension = 'ARQ' AND p.date <= latest.asof
                 AND p.calendardate = CAST(latest.calendardate - INTERVAL 1 YEAR AS DATE)
                QUALIFY row_number() OVER (
                    PARTITION BY latest.asof, latest.ticker ORDER BY p.date DESC) = 1
            )
            SELECT latest.asof AS date, latest.ticker, latest.filed, latest.earned,
                   prior.earned_prior
            FROM latest LEFT JOIN prior
              ON prior.asof = latest.asof AND prior.ticker = latest.ticker
            ORDER BY latest.asof, latest.ticker
            """, {"dates": [pd.Timestamp(d).date() for d in dates]})
        for column in ("date", "filed"):
            frame[column] = as_dates(frame[column])
        return frame

    def share_counts(self, dates: Sequence[pd.Timestamp]) -> pd.DataFrame:
        """Each stock's shares outstanding on each date, in today's shares: market
        value over the split-adjusted price, so a split changes nothing and an
        issue or a buyback does. Columns: date, ticker, shares (millions)."""
        if not len(dates) or "daily" not in self.version:
            return pd.DataFrame(columns=["date", "ticker", "shares"])
        return self._by_dates("shares", dates, self._query_shares)

    def _query_shares(self, dates) -> pd.DataFrame:
        frame = self.query(
            """
            WITH days AS (SELECT CAST(unnest($dates) AS DATE) AS date)
            SELECT d.date, d.ticker, d.marketcap / s.close AS shares
            FROM days JOIN daily d ON d.date = days.date
            JOIN stocks s ON s.ticker = d.ticker AND s.date = d.date
            WHERE d.marketcap > 0 AND s.close > 0
            ORDER BY d.date, d.ticker
            """, {"dates": sorted({pd.Timestamp(d).date() for d in dates})})
        frame["date"] = as_dates(frame["date"])
        return frame

    def filing_changes(self, dates: Sequence[pd.Timestamp]) -> pd.DataFrame:
        """How each company's latest annual report differs from the one before, as
        known at each date: the report must have been filed before the date (one
        filed that day may have come after the close) and within the past year.
        Columns: date, ticker, filed and FILING_MEASURES. Empty when the lake has
        no filing_changes table (see filings/corpus.py)."""
        columns = ["date", "ticker", "filed", *FILING_MEASURES]
        if "filing_changes" not in self.version or not len(dates):
            return pd.DataFrame(columns=columns)
        return self._by_dates("filings", dates, self._query_filings)

    def _query_filings(self, dates) -> pd.DataFrame:
        frame = self.query(
            f"""
            WITH days AS (SELECT unnest($dates) AS date)
            SELECT days.date, f.ticker, f.filed, {", ".join("f." + m for m in FILING_MEASURES)}
            FROM days JOIN filing_changes f
              ON f.filed < days.date AND f.filed >= days.date - INTERVAL {FILING_FRESH_DAYS} DAY
            QUALIFY row_number() OVER (PARTITION BY days.date, f.ticker
                                       ORDER BY f.filed DESC, f.accession DESC) = 1
            ORDER BY days.date, f.ticker
            """, {"dates": [pd.Timestamp(d).date() for d in dates]})
        for column in ("date", "filed"):
            frame[column] = as_dates(frame[column])
        return frame

    def customer_links(self, dates: Sequence[pd.Timestamp]) -> pd.DataFrame:
        """The large customers each company's latest annual report names, as known at
        each date: the report is the latest of the company's measured in the past year
        and filed before the date (filings/customers.py). Columns: date, ticker,
        customer, share (percent of the company's revenue; missing where not given).
        A company whose latest report names none has no rows. Empty when the lake has
        no customer_links or filing_changes table."""
        columns = ["date", "ticker", "customer", "share"]
        if not {"customer_links", "filing_changes"} <= set(self.version) or not len(dates):
            return pd.DataFrame(columns=columns)
        return self._by_dates("customers", dates, self._query_customers)

    def _query_customers(self, dates) -> pd.DataFrame:
        frame = self.query(
            f"""
            WITH days AS (SELECT unnest($dates) AS date),
            latest AS (
                SELECT days.date, f.ticker, f.accession
                FROM days JOIN filing_changes f
                  ON f.filed < days.date AND f.filed >= days.date - INTERVAL {FILING_FRESH_DAYS} DAY
                QUALIFY row_number() OVER (PARTITION BY days.date, f.ticker
                                           ORDER BY f.filed DESC, f.accession DESC) = 1
            )
            SELECT latest.date, latest.ticker, c.customer, c.share
            FROM latest JOIN customer_links c ON c.accession = latest.accession
            ORDER BY latest.date, latest.ticker, c.customer
            """, {"dates": [pd.Timestamp(d).date() for d in dates]})
        frame["date"] = as_dates(frame["date"])
        return frame

    def _macro_rows(self, series: str) -> pd.DataFrame:
        if "macro" not in self.version:
            raise ValueError("the lake has no macro table: set FRED_API_KEY and run "
                             "`cg macro --update`")

        def load():
            rows = self.query(
                "SELECT date, value, known_from, known_until FROM macro WHERE series = $s "
                "ORDER BY known_from, date", {"s": series})
            for column in ("date", "known_from", "known_until"):
                rows[column] = as_dates(rows[column])
            return rows

        rows = self._cached(("macro", series), load)
        if rows.empty:
            raise ValueError(f"the macro table has no series {series!r}")
        return rows

    def macro_asof(self, series: str, when) -> pd.Series:
        """A FRED series as it stood at the close on `when`: each period's figure as
        then published, indexed by the period's date. Later revisions, and periods
        not yet reported, are absent, so anything computed from it (a change over a
        year, an average) is what could have been computed that day."""
        rows = self._macro_rows(series)
        when = pd.Timestamp(when)
        stood = rows[(rows["known_from"] <= when)
                     & (rows["known_until"].isna() | (rows["known_until"] >= when))]
        stood = stood.drop_duplicates("date", keep="last").sort_values("date")
        return stood.set_index("date")["value"]

    def macro(self, series: str, max_age_days: int = 100) -> pd.Series:
        """The headline figure of a FRED series at each close: the most recent
        period's value as last published by then, on the trading calendar. Missing
        before the first publication, and once nothing new has been published for
        `max_age_days`."""
        rows = self._macro_rows(series)
        # In order of publication, the rows about the newest period reported so far:
        # a first figure for a new period, or a revision of the newest one.
        newest = rows[rows["date"] >= rows["date"].cummax()]
        events = newest.groupby("known_from")["value"].last()
        when = pd.Series(events.index, index=events.index)
        both = events.index.union(self.calendar)
        value = events.reindex(both).ffill().reindex(self.calendar)
        published = when.reindex(both).ffill().reindex(self.calendar)
        age = (pd.Series(self.calendar, index=self.calendar) - published).dt.days
        return value.where(age <= max_age_days)

    def credit_stress(self) -> pd.Series:
        """How far corporate bonds' yield over Treasuries stands above its low of the
        past year, in percentage points, at each close: the Baa spread's average over
        the past month less the lowest such average of the past year. Spreads widen
        when lenders grow afraid of defaults. A day's spread is published the next
        morning, so a close has the spreads up to the day before. Missing until half
        a year of them is held."""

        def load():
            spread = self.macro(CREDIT_SPREAD, max_age_days=SPREAD_STALE_DAYS)
            average = spread.rolling(SPREAD_AVERAGE, min_periods=SPREAD_AVERAGE * 2 // 3).mean()
            return average - average.rolling(SPREAD_YEAR, min_periods=SPREAD_YEAR // 2).min()

        return self._cached("credit_stress", load)

    def jobless_rise(self) -> pd.Series:
        """How far the unemployment rate stands above its low of the past year, in
        percentage points, at each close: its average over the latest three months
        less the lowest such average of the twelve months before. At 0.5 or more
        this is the Sahm rule, which has come early in every US recession since 1970.

        It is worked out from the figures as they were published at the time, which
        is what makes it usable: revised figures show a recession starting sooner
        than anyone could see it. Missing until most of a year of figures was out, and
        while the latest month reported is more than JOBLESS_STALE_DAYS old."""

        def reading(day):
            # A month that was never reported (October 2025) stays a gap.
            rate = self.macro_asof(JOBLESS_RATE, day).resample("MS").last()
            average = rate.rolling(JOBLESS_AVERAGE, min_periods=JOBLESS_AVERAGE - 1).mean()
            before = average.iloc[-JOBLESS_YEAR - 1 : -1]
            enough = before.notna().sum() >= JOBLESS_YEAR * 3 // 4
            return {"rise": average.iloc[-1] - before.min() if enough else np.nan,
                    "month": rate.index[-1]}

        def load():
            # The figures change only on the days something is published.
            days = pd.DatetimeIndex(self._macro_rows(JOBLESS_RATE)["known_from"].unique())
            days = days.sort_values()
            readings = pd.DataFrame([reading(day) for day in days], index=days)
            both = days.union(self.calendar)
            held = readings.reindex(both).ffill().reindex(self.calendar)
            age = (self.calendar - pd.DatetimeIndex(held["month"])).days
            return held["rise"].astype(float).where(age <= JOBLESS_STALE_DAYS)

        return self._cached("jobless_rise", load)

    def cash_returns(self) -> pd.Series | None:
        """What T-bills earned each trading day, modelled: the 3-month Treasury yield
        at the previous close, for the calendar days since, less the T-bill fund's
        fee. Missing where no yield was known; None without a rates table."""
        rates = self.rates()
        if rates is None:
            return None
        days = pd.Series(self.calendar, index=self.calendar).diff().dt.days
        return (rates[CASH_YIELD].shift(1) / 100 - CASH_FEE) * days / 365

    def cash_modelled_before(self) -> pd.Timestamp | None:
        """The T-bill fund's first real price, when its history before that is
        modelled from Treasury yields; None when nothing is modelled."""
        if self.rates() is None:
            return None
        first = self.query("SELECT min(date) AS first FROM funds WHERE ticker = $t",
                           {"t": RISK_FREE})["first"].iloc[0]
        if pd.isna(first) or pd.Timestamp(first) <= self.calendar[0]:
            return None
        return pd.Timestamp(first)

    def _with_cash_history(self, fund: pd.Series) -> pd.Series:
        """The T-bill fund's prices, carried back from its first one by what T-bills
        earned, as far as yields are known without a break."""
        earned = self.cash_returns()
        first = fund.first_valid_index()
        if earned is None or first is None:
            return fund
        i = self.calendar.get_loc(first)
        steps = earned.iloc[1 : i + 1].to_numpy()  # steps[j]: the return from day j to j + 1
        unknown = np.flatnonzero(np.isnan(steps))
        start = unknown[-1] + 1 if len(unknown) else 0
        if start >= i:
            return fund
        # price[j] = price[i] / the growth from day j to day i
        growth = np.cumprod((1 + steps[start:])[::-1])[::-1]
        fund = fund.copy()
        fund.iloc[start:i] = fund.iloc[i] / growth
        return fund

    def prices(self, symbols: Iterable[str], column: str = "closeadj") -> pd.DataFrame:
        """Prices for any mix of stocks and funds: dates x symbols, on the calendar.

        `close` is adjusted for splits only, `closeadj` also for dividends, and
        `closeunadj` not at all.
        """
        if column not in {"close", "closeadj", "closeunadj"}:
            raise ValueError(f"unknown price column {column!r}")
        symbols = sorted(set(symbols))
        if not symbols:
            return pd.DataFrame(index=self.calendar)
        tables = [t for t in ("stocks", "funds") if t in self.version]
        union = " UNION ALL ".join(
            f"SELECT ticker, date, {column} AS price FROM {t} "
            "WHERE list_contains($symbols, ticker)"
            for t in tables
        )
        long = self.query(union, {"symbols": symbols})
        long["date"] = as_dates(long["date"])
        long = long.drop_duplicates(["ticker", "date"])
        wide = long.pivot(index="date", columns="ticker", values="price")
        wide.columns.name = None
        return wide.reindex(index=self.calendar, columns=symbols)

    def corporate_actions(self) -> pd.DataFrame:
        """Splits (value = new shares per old share) and ticker changes
        (contraticker is the old symbol, ticker the new one)."""
        if "actions" not in self.version:
            return pd.DataFrame(columns=["date", "action", "ticker", "contraticker", "value"])

        def load():
            actions = self.query(
                "SELECT date, action, ticker, contraticker, value FROM actions "
                "WHERE action IN ('split', 'tickerchangefrom') ORDER BY date"
            )
            actions["date"] = as_dates(actions["date"])
            return actions

        return self._cached("corporate_actions", load)

    def describe(self, symbols: Iterable[str]) -> pd.DataFrame:
        """Name, kind (stock or fund), sector and category for each symbol found."""
        symbols = sorted(set(symbols))
        if not symbols:
            return pd.DataFrame(columns=["name", "kind", "sector", "category"],
                                index=pd.Index([], name="ticker"))
        info = self.query(
            """
            SELECT ticker, name, CASE "table" WHEN 'stocks' THEN 'stock' ELSE 'fund' END AS kind,
                   sector, category
            FROM tickers WHERE "table" IN ('stocks', 'funds') AND list_contains($symbols, ticker)
            """,
            {"symbols": symbols},
        )
        return info.drop_duplicates("ticker").set_index("ticker")

    def names(self, tickers: Iterable[str], table: str) -> pd.Series:
        tickers = sorted(set(tickers))
        if not tickers:
            return pd.Series(dtype=object)
        names = self.query(
            'SELECT ticker, name FROM tickers WHERE "table" = $table '
            "AND list_contains($tickers, ticker)",
            {"table": table, "tickers": tickers},
        )
        return names.set_index("ticker")["name"]

    def stock_snapshot(self, dates: Sequence[pd.Timestamp]) -> pd.DataFrame:
        """One row per candidate stock trading on each date, with what was known then.

        Columns: date, ticker, name, sector, industry, price (unadjusted close),
        adv (average daily dollar volume over the last 63 sessions), adv_days,
        marketcap (USD millions), and from the latest trailing-twelve-month filing
        made on or before the date: filed, ebit, debt, cashneq, equity, gp, assets,
        revenue, netinc, ncfo, fcf. revenue_prior and assets_prior are from the
        filing for the same period a year earlier, if that too was public by then.
        """
        if not len(dates):
            return pd.DataFrame()
        return self._by_dates("snapshot", dates, self._query_snapshot)

    def _by_dates(self, kind: str, dates, query) -> pd.DataFrame:
        """A frame that depends on a list of dates: queried each time, or with
        memoize kept, and read from the shared folder when it was exported there."""
        if not self.memoize:
            return query(dates)
        key = _dates_key(dates)

        def load():
            file = self.shared / f"{kind}-{key}.parquet" if self.shared else None
            if file is not None and file.exists():
                frame = pd.read_parquet(file)
                frame["date"] = as_dates(frame["date"])
                return frame
            return query(dates)

        return self._cached((kind, key), load)

    def insider_coverage(self) -> pd.Timestamp | None:
        """The first day with insider filings in the lake, or None without the table.
        Before it (plus a window's length) insider activity is unknown, not zero."""
        if "insiders" not in self.version:
            return None

        def load():
            first = self.query("SELECT min(date) AS first FROM insiders")["first"].iloc[0]
            return pd.DataFrame({"first": [pd.Timestamp(first)]})

        return self._cached("insider_coverage", load)["first"].iloc[0]

    def insider_activity(self, dates: Sequence[pd.Timestamp]) -> pd.DataFrame:
        """Open-market buying and selling of ordinary shares by each company's insiders,
        from Form 4 filings made public on or before each date.

        One row per date and ticker that had any: buyers_3m and buyers_6m (different
        insiders who bought in the past 91 and 182 days), officer_buyers_3m and _6m
        (officers and directors among them, leaving out large shareholders who are
        neither), sellers_3m and _6m, and buy_value_3m, buy_value_6m and
        sell_value_6m in dollars. A ticker with no row had none.

        A purchase counts only if it looks like a decision to buy in the market:
        not one of INSIDER_DEAL_BUYERS or more insiders buying the same day at the
        same price (an offering, where insiders are allocated shares), within
        INSIDER_PRICE_BAND of that day's close when there is one, and more than
        INSIDER_SEASONING_DAYS after the stock listed. Without these, the "biggest
        clusters" are IPOs and bank conversions. Purchases are valued at the
        day's close, because reported prices include typing errors ($100,000 a
        share); share counts have them too, so cap anything built on values.
        Option exercises, grants, gifts and tax withholding are not open-market
        trades and are left out, as are restated filings, which repeat ones
        already counted.
        """
        columns = ["date", "ticker", "buyers_3m", "buyers_6m", "officer_buyers_3m",
                   "officer_buyers_6m", "sellers_3m", "sellers_6m", "buy_value_3m",
                   "buy_value_6m", "sell_value_6m"]
        if not len(dates) or "insiders" not in self.version:
            return pd.DataFrame(columns=columns)
        return self._by_dates("insiders", dates, self._query_insiders)[columns]

    def _query_insiders(self, dates: Sequence[pd.Timestamp]) -> pd.DataFrame:
        frame = self.query(
            f"""
            WITH rd AS (SELECT CAST(unnest($dates) AS DATE) AS asof),
            listed AS (
                SELECT ticker, min(firstpricedate) AS first FROM tickers
                WHERE "table" = 'stocks' GROUP BY 1
            ),
            buys AS (
                SELECT i.ticker, i.date AS filed, i.ownername, i.transactiondate AS traded,
                       (i.isofficer = 'Y' OR i.isdirector = 'Y') AS inside,
                       i.transactionpricepershare AS price, s.closeunadj AS close,
                       abs(i.transactionshares) * coalesce(s.closeunadj,
                                                           i.transactionpricepershare) AS value,
                       count(DISTINCT i.ownername) OVER (
                           PARTITION BY i.ticker, i.transactiondate,
                                        i.transactionpricepershare) AS same_deal,
                       listed.first AS first
                FROM insiders i
                LEFT JOIN stocks s ON s.ticker = i.ticker AND s.date = i.transactiondate
                LEFT JOIN listed ON listed.ticker = i.ticker
                WHERE i.formtype = '4' AND i.transactioncode = 'P' AND i.securityadcode = 'NA'
            ),
            tx AS (
                SELECT ticker, filed, ownername, 'P' AS code, value, inside FROM buys
                WHERE same_deal < {INSIDER_DEAL_BUYERS}
                  AND (close IS NULL OR price IS NULL OR price BETWEEN
                       {INSIDER_PRICE_BAND[0]} * close AND {INSIDER_PRICE_BAND[1]} * close)
                  AND (first IS NULL
                       OR traded > first + INTERVAL {INSIDER_SEASONING_DAYS} DAY)
                UNION ALL
                SELECT ticker, date, ownername, 'S', abs(transactionvalue),
                       (isofficer = 'Y' OR isdirector = 'Y')
                FROM insiders
                WHERE formtype = '4' AND transactioncode = 'S' AND securityadcode = 'ND'
            )
            SELECT day AS date, ticker,
                   count(DISTINCT ownername) FILTER (code = 'P' AND recent) AS buyers_3m,
                   count(DISTINCT ownername) FILTER (code = 'P') AS buyers_6m,
                   count(DISTINCT ownername) FILTER (code = 'P' AND inside AND recent)
                       AS officer_buyers_3m,
                   count(DISTINCT ownername) FILTER (code = 'P' AND inside) AS officer_buyers_6m,
                   count(DISTINCT ownername) FILTER (code = 'S' AND recent) AS sellers_3m,
                   count(DISTINCT ownername) FILTER (code = 'S') AS sellers_6m,
                   coalesce(sum(value) FILTER (code = 'P' AND recent), 0) AS buy_value_3m,
                   coalesce(sum(value) FILTER (code = 'P'), 0) AS buy_value_6m,
                   coalesce(sum(value) FILTER (code = 'S'), 0) AS sell_value_6m
            FROM (SELECT rd.asof AS day, tx.*,
                         tx.filed > rd.asof - INTERVAL {INSIDER_RECENT_DAYS} DAY AS recent
                  FROM rd JOIN tx ON tx.filed <= rd.asof
                                 AND tx.filed > rd.asof - INTERVAL {INSIDER_WINDOW_DAYS} DAY)
            GROUP BY 1, 2
            ORDER BY 1, 2
            """,
            {"dates": [pd.Timestamp(d).date() for d in dates]},
        )
        frame["date"] = as_dates(frame["date"])
        return frame

    def _query_snapshot(self, dates: Sequence[pd.Timestamp]) -> pd.DataFrame:
        snap = self.query(
            f"""
            WITH rd AS (SELECT CAST(unnest($dates) AS DATE) AS asof),
            cand AS (
                SELECT ticker, name, sector, industry FROM tickers
                WHERE "table" = 'stocks' AND list_contains($categories, category)
                  AND coalesce(exchange, '') <> 'OTC'
            ),
            px AS (
                SELECT s.ticker, s.date, s.closeunadj,
                       avg(s.close * s.volume) OVER w AS adv,
                       count(*) OVER w AS adv_days
                FROM stocks s SEMI JOIN cand ON s.ticker = cand.ticker
                WINDOW w AS (PARTITION BY s.ticker ORDER BY s.date
                             ROWS BETWEEN {ADV_WINDOW - 1} PRECEDING AND CURRENT ROW)
            ),
            fund AS (
                SELECT rd.asof, f.ticker, f.calendardate, f.date AS filed, f.ebit, f.debt,
                       f.cashneq, f.equity, f.gp, f.assets, f.revenue, f.netinc, f.ncfo, f.fcf
                FROM rd JOIN fundamentals f
                  ON f.dimension = 'ART' AND f.date <= rd.asof
                 AND f.date > rd.asof - INTERVAL {FUNDAMENTALS_MAX_AGE_DAYS} DAY
                QUALIFY row_number() OVER (
                    PARTITION BY rd.asof, f.ticker ORDER BY f.calendardate DESC, f.date DESC) = 1
            ),
            prior AS (
                SELECT fund.asof, fund.ticker, p.revenue AS revenue_prior,
                       p.assets AS assets_prior
                FROM fund JOIN fundamentals p
                  ON p.ticker = fund.ticker AND p.dimension = 'ART' AND p.date <= fund.asof
                 AND p.calendardate = CAST(fund.calendardate - INTERVAL 1 YEAR AS DATE)
                QUALIFY row_number() OVER (
                    PARTITION BY fund.asof, fund.ticker ORDER BY p.date DESC) = 1
            )
            SELECT px.date, px.ticker, cand.name, cand.sector, cand.industry,
                   px.closeunadj AS price, px.adv, px.adv_days, d.marketcap,
                   fund.filed, fund.ebit, fund.debt, fund.cashneq, fund.equity,
                   fund.gp, fund.assets, fund.revenue, fund.netinc, fund.ncfo, fund.fcf,
                   prior.revenue_prior, prior.assets_prior
            FROM px
            JOIN rd ON px.date = rd.asof
            JOIN cand ON cand.ticker = px.ticker
            LEFT JOIN daily d ON d.ticker = px.ticker AND d.date = px.date
            LEFT JOIN fund ON fund.ticker = px.ticker AND fund.asof = px.date
            LEFT JOIN prior ON prior.ticker = px.ticker AND prior.asof = px.date
            ORDER BY px.date, px.ticker
            """,
            {
                "dates": [pd.Timestamp(d).date() for d in dates],
                "categories": list(STOCK_CATEGORIES),
            },
        )
        snap["date"] = as_dates(snap["date"])
        return snap
