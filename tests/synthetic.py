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
    "sp500": ["date", "action", "ticker"],
    "rates": ["date"],
    "macro": ["series", "date", "known_from"],
    "filing_changes": ["accession"],
    "events": ["ticker", "date"],
    "short_interest": ["settlement", "symbol"],
}
SP500 = [f"S{k:02d}" for k in range(10)]  # the index's members, S09 no longer one
INSIDERS_FROM = 60  # the first day (an index into DATES) with insider filings
NEWLY_LISTED = ("S28", 250)  # a stock whose first price is on this day
SPLIT = ("S01", DATES[350], 2.0)  # S01 splits 2-for-1
RENAME = ("OLD", "S02", DATES[200])  # OLD becomes S02


def write_table(lake, name, frame):
    lake.mkdir(parents=True, exist_ok=True)
    frame = frame.copy()
    for column in ("date", "calendardate", "filed", "settlement", "reportperiod"):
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


def rates_frame(dates=DATES, short=2.0, long=3.5, inverted_from=None, closed=()):
    """Treasury yields, not part of the default lake: the 3-month at `short` percent
    and longer maturities rising to `long` at 10 years and beyond. From the day
    numbered `inverted_from` the short yields sit above the long ones. `closed` lists
    day numbers the bond market was shut (no row)."""
    frame = pd.DataFrame({"date": dates})
    steps = {"yield_3m": 0.0, "yield_2y": 0.4, "yield_7y": 0.8, "yield_10y": 1.0,
             "yield_20y": 1.0, "yield_30y": 1.0}
    for column, share in steps.items():
        frame[column] = short + share * (long - short)
    if inverted_from is not None:
        frame.loc[inverted_from:, "yield_3m"] = long + 1.0
    return frame.drop(index=list(closed)).reset_index(drop=True)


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

    stocks, daily, fundamentals, tickers, closes_of = [], [], [], [], {}
    quarter_ends = pd.date_range("2019-09-30", DATES[-1], freq="QE")
    for k in range(40):
        ticker = f"S{k:02d}"
        closes = 20 * np.cumprod(1 + rng.normal(0.0002 * (k % 5), 0.02, len(DATES)))
        dates = DATES[:300] if ticker == "S39" else DATES  # S39 delists on day 300
        closes = closes[: len(dates)]
        closes_of[ticker] = closes
        stocks.append(price_frame(ticker, closes, dates))
        # Valuation ratios move with the price; S03 makes losses, so its P/E is negative.
        daily.append(pd.DataFrame({
            "ticker": ticker, "date": dates, "marketcap": closes * 50.0,
            "pe": closes * (-1.0 if k == 3 else 1.0), "evebitda": closes * 0.6,
            "evebit": closes * 0.8, "ps": closes / 10, "pb": closes / 5}))
        fundamentals.extend(annual_results(k, ticker))
        for q in quarter_ends:
            ebit, equity, gp = rng.uniform(1e7, 2e8), rng.uniform(2e8, 1e9), rng.uniform(1e8, 5e8)
            # S02's invested capital is below zero, as Sharadar's is for some companies,
            # so its return on it means nothing.
            invested = (equity + 1e8) * (-1.0 if k == 2 else 1.0)
            fundamentals.append(
                {"ticker": ticker, "dimension": "ART", "calendardate": q,
                 "date": q + pd.Timedelta(days=40), "ebit": ebit, "debt": 2e8, "cashneq": 1e8,
                 "equity": equity, "gp": gp, "assets": 1e9,
                 # Derived, so the random draws stay as they were.
                 "revenue": 2.5 * gp, "netinc": 0.7 * ebit, "ncfo": 0.9 * ebit, "fcf": 0.6 * ebit,
                 "opinc": 0.9 * ebit, "netinccmn": 0.7 * ebit, "roic": ebit / invested,
                 "invcapavg": invested, "intexp": 0.04 * ebit, "sbcomp": 0.05 * ebit,
                 "fxusd": 1.0}
            )
            # Quarterly results for the Company tab: S00 is large, S05 reports at 30 to the
            # dollar. Fixed numbers, so the random draws above stay as they were.
            size, fx = (1e10 if k == 0 else 1e8), (30.0 if k == 5 else 1.0)
            fundamentals.append(
                {"ticker": ticker, "dimension": "ARQ", "calendardate": q,
                 "date": q + pd.Timedelta(days=35), "fiscalperiod": f"{q.year}-Q{q.quarter}",
                 "revenue": size * fx, "netinc": 0.1 * size * fx, "eps": 1.25 * fx,
                 "fcf": 0.08 * size * fx, "debt": 2e8 * fx, "equity": 5e8 * fx, "fxusd": fx,
                 # In dollars, and different each quarter and for each stock (by a rule,
                 # not a random draw).
                 "netinccmnusd": 0.1 * size * (1 + 0.05 * ((7 * k + 3 * (4 * q.year + q.quarter))
                                                           % 11 - 5))}
            )
        tickers.append({"table": "stocks", "ticker": ticker, "name": f"Stock {k}",
                        "exchange": "NYSE", "category": "Domestic Common Stock",
                        "sector": SECTORS[k % 4], "industry": "Things",
                        "isdelisted": "Y" if ticker == "S39" else "N",
                        "secfilings": "https://www.sec.gov/cgi-bin/browse-edgar?"
                                      f"action=getcompany&CIK={1000 + k:010d}",
                        # Long listed, except S28, which listed on day 250.
                        "firstpricedate": DATES[NEWLY_LISTED[1]] if ticker == NEWLY_LISTED[0]
                        else pd.Timestamp("2015-01-02"), "lastpricedate": dates[-1]})
    for ticker in funds["ticker"].unique():
        tickers.append({"table": "funds", "ticker": ticker, "name": f"Fund {ticker}",
                        "exchange": "NYSEARCA", "category": "ETF", "sector": None,
                        "industry": None, "isdelisted": "N",
                        "firstpricedate": pd.Timestamp("2015-01-02"),
                        "lastpricedate": DATES[-1]})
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
        "insiders": insider_filings(closes_of),
        "filing_changes": filing_changes(),
        "events": results_announcements(),
        "short_interest": short_interest(),
        "sp500": pd.DataFrame(
            [{"date": DATES[100], "action": "historical", "ticker": t} for t in SP500]
            + [{"date": DATES[-1], "action": "current", "ticker": t} for t in SP500[:-1]]),
    }


ANNUAL_YEARS = range(2014, 2021)  # fiscal years ending in December, for the company page


def annual_results(k, ticker):
    """Each stock's annual results as first reported (dimension ARY), by rule rather
    than by random draw. S00 grows its revenue 10% a year from $40 billion and buys
    back 2% of its shares a year; S05 reports at 30 to the dollar; S28, which listed
    in December 2020, had a private company's share count before. S00's 2019 report
    was filed again later with other figures, which the page must not show."""
    fx = 30.0 if k == 5 else 1.0
    rows = []
    for i, year in enumerate(ANNUAL_YEARS):
        end = pd.Timestamp(f"{year}-12-31")
        revenue = (4e10 if k == 0 else 1e9) * 1.1 ** i
        shares = (1e9 * 0.98 ** i if k == 0 else 1e8)
        if ticker == NEWLY_LISTED[0] and end < DATES[NEWLY_LISTED[1]]:
            shares = 1e3
        rows.append({
            "ticker": ticker, "dimension": "ARY", "calendardate": end,
            "date": end + pd.Timedelta(days=60), "reportperiod": end,
            "revenue": revenue * fx, "opinc": 0.2 * revenue * fx,
            "netinccmn": 0.15 * revenue * fx, "fcf": 0.12 * revenue * fx,
            "debt": 0.3 * revenue * fx, "cashneq": 0.1 * revenue * fx,
            "epsdil": 2.0 * fx, "dps": 0.5 * fx, "grossmargin": 0.4,
            "roic": -0.15 if k == 2 else 0.15,
            "invcapavg": (-1.0 if k == 2 else 1.0) * 0.2 * revenue * fx / 0.15,
            "intexp": 0.01 * revenue * fx, "sbcomp": 0.02 * revenue * fx,
            "shareswadil": shares, "fxusd": fx})
    if k == 0:
        restated = {**rows[-2], "date": rows[-2]["date"] + pd.Timedelta(days=200),
                    "revenue": 1.0}
        rows.append(restated)
    return rows


def insider_filings(closes_of):
    """Form 4 filings with known answers. Open-market purchases of ordinary shares
    at the day's price: S00 has three officers buying every 40 days, S04 a director
    and a large shareholder every 60, S08 one officer every 60. S12 has two sellers
    every 40 days. S36 has one purchase with an absurd share count.

    Purchases that don't count as decisions to buy in the market: S16's, at
    $100,000 a share; S28's, months after it listed; S32's, five officers on the
    same day at the same price (an offering). And S20 has no trades at all: an
    option purchase, a share grant and a restated filing."""
    rows = []

    def file(ticker, day, owner, code="P", ad="NA", officer="Y", director="N", ten="N",
             form="4", shares=1000, price=None):
        traded = day - 2
        price = closes_of[ticker][traded] if price is None else price
        rows.append({
            "ticker": ticker, "date": DATES[day], "formtype": form, "ownername": owner,
            "isdirector": director, "isofficer": officer, "istenpercentowner": ten,
            "transactiondate": DATES[traded], "securityadcode": ad, "transactioncode": code,
            # Sales are reported with negative share counts, as in the vendor's data.
            "transactionshares": -shares if code == "S" else shares,
            "transactionpricepershare": price, "transactionvalue": round(shares * price),
            "rownum": len(rows) + 1,
        })

    for day in range(INSIDERS_FROM, len(DATES), 40):
        for owner in ("Able Ann", "Baker Bob", "Cole Cy"):
            file("S00", day, owner)
        for owner in ("Sellers Sam", "Sellers Sue"):
            file("S12", day, owner, code="S", ad="ND", shares=2500)
    for day in range(INSIDERS_FROM, len(DATES), 60):
        file("S04", day, "Dunn Dee", officer="N", director="Y")
        file("S04", day, "Big Fund LP", officer="N", ten="Y", shares=20_000)
        file("S08", day, "Eve Early")
    file("S36", 300, "Typo Tom", shares=50_000_000)  # a share count nobody could buy
    file("S16", 300, "Price Pat", price=100_000.0)  # nowhere near the market price
    for owner in ("New Nat", "New Ned"):
        file(NEWLY_LISTED[0], 300, owner)  # weeks after listing
    for k in range(5):
        file("S32", 300, f"Deal Dan {k}", price=10.0, shares=500)  # one price for all
    file("S20", 300, "Opt Olga", ad="DA")  # an option, not shares
    file("S20", 300, "Grant Gus", code="A")  # a grant, not a purchase
    file("S20", 300, "Able Ann", form="RESTATED - 4")  # repeats a filing
    return pd.DataFrame(rows)


ANNOUNCED_FROM = 25  # stock k announces results on day ANNOUNCED_FROM + k % 15, then
ANNOUNCED_EVERY = 63  # every quarter after


def results_announcements():
    """8-K filings: each stock's quarterly results (event code 22, with exhibits),
    and for each a filing about something else that must not count."""
    rows = []
    for k in range(40):
        last = 300 if k == 39 else len(DATES)  # S39 delists
        for day in range(ANNOUNCED_FROM + k % 15, last, ANNOUNCED_EVERY):
            rows.append({"ticker": f"S{k:02d}", "date": DATES[day], "eventcodes": "22|91"})
        rows.append({"ticker": f"S{k:02d}", "date": DATES[10 + k % 7], "eventcodes": "52|81"})
    return pd.DataFrame([*rows, *RED_FLAGS])


# 8-K filings that are red flags (research/flags.py), with what each tests.
RED_FLAGS = [
    {"ticker": "S05", "date": DATES[300], "eventcodes": "41|91"},  # auditor; S05 also rewrote
    {"ticker": "S10", "date": DATES[310], "eventcodes": "42"},  # a restatement, nothing else
    {"ticker": "S14", "date": DATES[380], "eventcodes": "31|81"},  # a listing notice, then
    {"ticker": "S14", "date": DATES[385], "eventcodes": "32"},  # a private sale: two warnings
    {"ticker": "S16", "date": DATES[150], "eventcodes": "32|91"},  # lapses a year on
    {"ticker": "S17", "date": pd.Timestamp("2021-06-30"), "eventcodes": "41"},  # on a month end
    {"ticker": "S20", "date": DATES[330], "eventcodes": "25|91"},  # tested, not warnings:
    {"ticker": "S21", "date": DATES[340], "eventcodes": "26"},  # exit costs, an impairment,
    {"ticker": "S22", "date": DATES[345], "eventcodes": "24"},  # a debt due early
]


SHARES = 50e6  # every stock's share count: its market value is 50 times its price, in $M
SHORT_GROWS = "S08"  # the stock whose short interest rises every cycle


def settlement_dates():
    """FINRA's settlement dates: the 15th and the month end, or the business day
    before, for every whole month of DATES."""
    days = pd.Series(DATES, index=DATES)
    days = days[days < DATES[-1].replace(day=1)]
    early = days[days.index.day <= 15]
    return sorted({*early.groupby(early.index.to_period("M")).max(),
                   *days.groupby(days.index.to_period("M")).max()})


def short_interest():
    """FINRA's figure for each stock on each settlement date: stock k has 1% + k/500
    of its shares short, and one stock half a point more every cycle. S02 is listed
    as OLD until its rename, and there is a security that is no stock here."""
    rows = []
    for n, day in enumerate(settlement_dates()):
        for k in range(40):
            ticker = f"S{k:02d}"
            if ticker == "S39" and day >= DATES[300]:
                continue  # delisted
            symbol = RENAME[0] if ticker == RENAME[1] and day < RENAME[2] else ticker
            short = round(SHARES * (0.01 + k / 500 + (0.005 * n if ticker == SHORT_GROWS else 0)))
            rows.append({"settlement": day, "symbol": symbol, "market": "NYSE",
                         "short_interest": short, "avg_daily_volume": 1_000_000,
                         "days_to_cover": short / 1e6})
        rows.append({"settlement": day, "symbol": "ZZZZF", "market": "OTC",
                     "short_interest": 500, "avg_daily_volume": 0, "days_to_cover": None})
    return pd.DataFrame(rows)


FILED_FROM = 200  # stock k's annual report is filed on day FILED_FROM + k % 20


def filing_changes():
    """One annual report per stock, already compared with the year before: stock k's
    risk factors are k/1000 less similar than S00's, its whole report up to 0.004
    less, and S07, S14, ... have the most new passages."""
    rows = []
    for k in range(40):
        rows.append({
            "ticker": f"S{k:02d}", "cik": 1000 + k, "accession": f"{1000 + k:010d}-21-000001",
            "form": "10-K", "filed": DATES[FILED_FROM + k % 20], "period": "2020-09-30",
            "words": 40_000.0, "risk_words": 9_000.0, "mdna_words": 8_000.0,
            "sim_cosine": 0.995 - (k % 5) / 1000, "sim_jaccard": 0.9,
            "risk_cosine": 0.99 - k / 1000,
            "risk_jaccard": 0.9, "mdna_cosine": 0.99, "mdna_jaccard": 0.8,
            "length_change": 0.02, "risk_length_change": 0.03, "risk_semantic": 0.9,
            "risk_new_share": 0.05 + (k % 7) / 100, "risk_dropped_share": 0.04,
        })
    return pd.DataFrame(rows)


def build_lake(path, tables=None):
    for name, frame in (tables or synthetic_tables()).items():
        write_table(path, name, frame)
    return Dataset(path)
