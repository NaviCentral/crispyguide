"""A small, made-up lake with the tables and columns the research code and the
web UI read. Real Sharadar data is never needed to run the tests."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from crispyguide import store
from crispyguide.research.data import Dataset
from crispyguide.research.strategies import ETF_UNIVERSES

DATES = pd.bdate_range("2020-01-01", periods=420)
SECTORS = ["Technology", "Healthcare", "Industrials", "Financial Services"]
PRIMARY_KEYS = {
    "funds": ["ticker", "date"],
    "stocks": ["ticker", "date"],
    "daily": ["ticker", "date"],
    "fundamentals": ["ticker", "dimension", "calendardate", "date"],
    "tickers": ["table", "ticker"],
    "actions": ["date", "action", "ticker"],
    "insiders": ["ticker", "date", "formtype", "ownername", "rownum"],
}
INSIDERS_FROM = 60  # the first day (an index into DATES) with insider filings
SPLIT = ("S01", DATES[350], 2.0)  # S01 splits 2-for-1
RENAME = ("OLD", "S02", DATES[200])  # OLD becomes S02


def write_table(lake, name, frame):
    lake.mkdir(parents=True, exist_ok=True)
    frame = frame.copy()
    for column in ("date", "calendardate"):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column]).dt.date  # DuckDB sees DATE
    frame.to_parquet(lake / f"{name}.parquet", index=False)
    manifest = store.read_manifest(lake)
    manifest["tables"][name] = {
        "file": f"{name}.parquet",
        "size": (lake / f"{name}.parquet").stat().st_size,
        "rows": len(frame),
        "version": "test",
        "source": "test",
        "primary_key": PRIMARY_KEYS[name],
        "synced_at": datetime.now(timezone.utc).isoformat(),
    }
    store.write_manifest(lake, manifest)


def price_frame(ticker, closes, dates=DATES, volume=1e6):
    return pd.DataFrame(
        {"ticker": ticker, "date": dates, "close": closes, "closeadj": closes,
         "closeunadj": closes, "volume": volume}
    )


def synthetic_tables(fund_drift=0.0004):
    """Funds (SPY, BIL, the asset ETFs) and 40 stocks, one of which delists."""
    rng = np.random.default_rng(7)
    funds = []
    for ticker in sorted({*ETF_UNIVERSES["assets"], "BIL"}):
        if ticker == "BIL":
            r = np.full(len(DATES), 0.0001)
        else:
            r = fund_drift + rng.normal(0, 0.003, len(DATES)) + rng.normal(0, 0.0004)
        funds.append(price_frame(ticker, 100 * np.cumprod(1 + r)))
    funds = pd.concat(funds)

    stocks, daily, fundamentals, tickers = [], [], [], []
    quarter_ends = pd.date_range("2019-09-30", DATES[-1], freq="QE")
    for k in range(40):
        ticker = f"S{k:02d}"
        closes = 20 * np.cumprod(1 + rng.normal(0.0002 * (k % 5), 0.02, len(DATES)))
        dates = DATES[:300] if ticker == "S39" else DATES  # S39 delists on day 300
        closes = closes[: len(dates)]
        stocks.append(price_frame(ticker, closes, dates))
        daily.append(pd.DataFrame({"ticker": ticker, "date": dates, "marketcap": closes * 50.0}))
        for q in quarter_ends:
            ebit, equity, gp = rng.uniform(1e7, 2e8), rng.uniform(2e8, 1e9), rng.uniform(1e8, 5e8)
            fundamentals.append(
                {"ticker": ticker, "dimension": "ART", "calendardate": q,
                 "date": q + pd.Timedelta(days=40), "ebit": ebit, "debt": 2e8, "cashneq": 1e8,
                 "equity": equity, "gp": gp, "assets": 1e9,
                 # Derived, so the random draws stay as they were.
                 "revenue": 2.5 * gp, "netinc": 0.7 * ebit, "ncfo": 0.9 * ebit, "fcf": 0.6 * ebit}
            )
            # Quarterly results for the Ticker tab: S00 is large, S05 reports at 30 to the
            # dollar. Fixed numbers, so the random draws above stay as they were.
            size, fx = (1e10 if k == 0 else 1e8), (30.0 if k == 5 else 1.0)
            fundamentals.append(
                {"ticker": ticker, "dimension": "ARQ", "calendardate": q,
                 "date": q + pd.Timedelta(days=35), "fiscalperiod": f"{q.year}-Q{q.quarter}",
                 "revenue": size * fx, "netinc": 0.1 * size * fx, "eps": 1.25 * fx,
                 "fcf": 0.08 * size * fx, "debt": 2e8 * fx, "equity": 5e8 * fx, "fxusd": fx}
            )
        tickers.append({"table": "stocks", "ticker": ticker, "name": f"Stock {k}",
                        "exchange": "NYSE", "category": "Domestic Common Stock",
                        "sector": SECTORS[k % 4], "industry": "Things",
                        "isdelisted": "Y" if ticker == "S39" else "N"})
    for ticker in funds["ticker"].unique():
        tickers.append({"table": "funds", "ticker": ticker, "name": f"Fund {ticker}",
                        "exchange": "NYSEARCA", "category": "ETF", "sector": None,
                        "industry": None, "isdelisted": "N"})
    actions = pd.DataFrame([
        {"date": SPLIT[1], "action": "split", "ticker": SPLIT[0], "contraticker": None,
         "value": SPLIT[2]},
        {"date": RENAME[2], "action": "tickerchangefrom", "ticker": RENAME[1],
         "contraticker": RENAME[0], "value": None},
    ])
    return {
        "funds": funds,
        "stocks": pd.concat(stocks),
        "daily": pd.concat(daily),
        "fundamentals": pd.DataFrame(fundamentals),
        "tickers": pd.DataFrame(tickers),
        "actions": actions,
        "insiders": insider_filings(),
    }


def insider_filings():
    """Form 4 filings with known answers. Open-market trades in ordinary shares:
    S00 has three officers buying every 40 days, S04 a director and a large
    shareholder every 60, S08 one officer every 60, S12 two sellers every 40, and
    S16 one purchase with an absurd reported value. S20 has only things that
    don't count: an option purchase, a share grant and a restated filing."""
    rows = []

    def file(ticker, day, owner, code="P", ad="NA", officer="Y", director="N", ten="N",
             form="4", shares=1000, value=20_000):
        rows.append({
            "ticker": ticker, "date": DATES[day], "formtype": form, "ownername": owner,
            "isdirector": director, "isofficer": officer, "istenpercentowner": ten,
            "transactiondate": DATES[day - 2], "securityadcode": ad, "transactioncode": code,
            # Sales are reported with negative share counts, as in the vendor's data.
            "transactionshares": -shares if code == "S" else shares,
            "transactionpricepershare": value / shares, "transactionvalue": value,
            "rownum": len(rows) + 1,
        })

    for day in range(INSIDERS_FROM, len(DATES), 40):
        for owner in ("Able Ann", "Baker Bob", "Cole Cy"):
            file("S00", day, owner)
        for owner in ("Sellers Sam", "Sellers Sue"):
            file("S12", day, owner, code="S", ad="ND", value=50_000)
    for day in range(INSIDERS_FROM, len(DATES), 60):
        file("S04", day, "Dunn Dee", officer="N", director="Y")
        file("S04", day, "Big Fund LP", officer="N", ten="Y", value=400_000)
        file("S08", day, "Eve Early")
    file("S16", 300, "Typo Tom", shares=99_000, value=9_900_000_000)
    file("S20", 300, "Opt Olga", ad="DA")  # an option, not shares
    file("S20", 300, "Grant Gus", code="A")  # a grant, not a purchase
    file("S20", 300, "Able Ann", form="RESTATED - 4")  # repeats a filing
    return pd.DataFrame(rows)


def build_lake(path, tables=None):
    for name, frame in (tables or synthetic_tables()).items():
        write_table(path, name, frame)
    return Dataset(path)
