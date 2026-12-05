"""One company, all of it: what the Company tab and `cg company` show of a stock.

These read the lake alone, so they work on the server, on the worker's mirror and
on the sample:

    identity     name, exchange, sector, industry, where it is, when it listed
    performance  the latest close, returns against SPY, the year's range, its
                 volatility and beta
    market_value the latest market value
    annual       ten years of results, each year as first reported (dimension
                 ARY): revenue and its growth, margins, free cash flow, return on
                 invested capital, net debt and the share count
    valuation    P/E, EV/EBITDA, EV/EBIT, P/S and P/B each day for ten years, and
                 where today's value sits in the company's own history and among
                 every stock that day
    implied      what the price assumes: the revenue growth and cash margin it
                 needs, read as a discounted cash flow run backwards, against the
                 company's own record and how often companies its size grew as fast

These read what the server prepares from the lake and the filings:

    signals      every measure the Study tab can use, set against the other
                 stocks the models rank (the observatory's panel)
    reports      the risks its latest annual report newly says, by theme, and
                 those its quarterly reports have added (the filings index)
    among_peers  its peers by what it is (the reports that read like its own, the
                 stocks that move like it) and its customers and suppliers, each
                 with the same figures as the company, against the peers' median

Amounts are in US dollars: a company reporting in another currency is converted
at Sharadar's rate for each year (fxusd), as the quarterly table is. A part the
lake can't supply comes back empty (or None), never as an error, because a page
about one company shows whatever is known of it.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .research.data import BENCHMARK, Dataset, to_returns

YEARS = 10  # of results and of valuation history
TRADING_DAYS = 252
RETURNS = {"1 month": 21, "3 months": 63, "1 year": 252, "3 years": 756, "5 years": 1260}
MIN_HISTORY = 126  # trading days a stock needs for a volatility and a beta

# Ratios from the daily table, in the order shown. Below zero, the four marked are
# not meaningful (losses, or equity below zero) and are left out of every comparison.
MEASURES = {"pe": "P/E", "evebitda": "EV/EBITDA", "evebit": "EV/EBIT", "ps": "P/S",
            "pb": "P/B"}
POSITIVE_ONLY = {"pe", "evebitda", "evebit", "pb"}

# The red flags that count as warnings (research/flags.py; the fifth, risk factors
# rewritten, has no column of its own), and those that don't.
WARNING_FLAGS = ("flg_auditor", "flg_restated", "flg_listing", "flg_private_sale")
OTHER_FLAGS = ("flg_exit", "flg_impaired", "flg_debt")
FIFTHS = ("worst", "second-worst", "middle", "second-best", "best")

ANNUAL = """
SELECT reportperiod, date AS filed,
       revenue / nullif(fxusd, 0) AS revenue,
       opinc / nullif(fxusd, 0) AS opinc,
       netinccmn / nullif(fxusd, 0) AS netinc,
       fcf / nullif(fxusd, 0) AS fcf,
       debt / nullif(fxusd, 0) AS debt,
       cashneq / nullif(fxusd, 0) AS cashneq,
       epsdil / nullif(fxusd, 0) AS eps,
       dps / nullif(fxusd, 0) AS dps,
       grossmargin,
       -- A return on invested capital at or below zero means nothing.
       CASE WHEN invcapavg > 0 THEN roic END AS roic,
       shareswadil, fxusd
FROM fundamentals WHERE ticker = $t AND dimension = 'ARY'
-- One row a fiscal year: the report as first filed.
QUALIFY row_number() OVER (PARTITION BY calendardate ORDER BY date) = 1
ORDER BY calendardate DESC LIMIT {n}
"""


def identity(data: Dataset, ticker: str) -> dict | None:
    """Who it is, from the tickers table; None for a symbol the lake doesn't know.
    A symbol listed as both a stock and a fund is taken as the stock."""
    if "tickers" not in data.version:
        return None
    rows = data.query(
        'SELECT * FROM tickers WHERE ticker = $t AND "table" IN (\'stocks\', \'funds\') '
        "ORDER BY (\"table\" = 'stocks') DESC LIMIT 1", {"t": ticker.upper()})
    if rows.empty:
        return None
    row = rows.iloc[0].to_dict()

    def text(name):
        value = row.get(name)
        return value if isinstance(value, str) and value.strip() else None

    def day(name):
        value = row.get(name)
        return None if value is None or pd.isna(value) else pd.Timestamp(value)

    return {"ticker": row["ticker"], "name": text("name") or row["ticker"],
            "kind": "stock" if row["table"] == "stocks" else "fund",
            "exchange": text("exchange"), "category": text("category"),
            "sector": text("sector"), "industry": text("industry"),
            "location": text("location"), "website": text("companysite"),
            "filings": text("secfilings"), "listed": day("firstpricedate"),
            "last_price": day("lastpricedate"), "delisted": row.get("isdelisted") == "Y"}


def performance(data: Dataset, ticker: str) -> dict | None:
    """The latest close and how the stock has done: returns over each period in
    RETURNS beside SPY's (total returns, dividends included), the past year's high
    and low, and, with half a year of prices or more, its volatility and beta to
    SPY over the past year. None without a price."""
    ticker = ticker.upper()
    total = data.prices([ticker, BENCHMARK], "closeadj")
    close = data.prices([ticker], "close")[ticker].dropna()
    if close.empty:
        return None
    last = close.index[-1]
    total = total.loc[:last]
    mine, spy = total[ticker], total[BENCHMARK]
    returns = {}
    for label, days in RETURNS.items():
        if len(mine) > days and pd.notna(mine.iloc[-1 - days]):
            returns[label] = (mine.iloc[-1] / mine.iloc[-1 - days] - 1,
                              spy.iloc[-1] / spy.iloc[-1 - days] - 1
                              if pd.notna(spy.iloc[-1 - days]) else math.nan)
    year = close.iloc[-TRADING_DAYS:]
    daily = to_returns(total.iloc[-TRADING_DAYS - 1:]).iloc[1:]
    volatility = beta = math.nan
    if daily[ticker].notna().sum() >= MIN_HISTORY:
        volatility = float(daily[ticker].std() * math.sqrt(TRADING_DAYS))
        both = daily.dropna()
        if len(both) >= MIN_HISTORY and both[BENCHMARK].var() > 0:
            beta = float(both[ticker].cov(both[BENCHMARK]) / both[BENCHMARK].var())
    return {"date": last, "close": float(close.iloc[-1]), "returns": returns,
            "high": float(year.max()), "low": float(year.min()),
            "volatility": volatility, "beta": beta}


def market_value(data: Dataset, ticker: str) -> tuple[pd.Timestamp, float] | None:
    """The latest market value in US dollars (the daily table's, which is in
    millions), with its day; None without one."""
    if "daily" not in data.version:
        return None
    row = data.query("SELECT date, marketcap FROM daily WHERE ticker = $t AND marketcap > 0 "
                     "ORDER BY date DESC LIMIT 1", {"t": ticker.upper()})
    if row.empty:
        return None
    return pd.Timestamp(row["date"].iloc[0]), float(row["marketcap"].iloc[0]) * 1e6


def annual(data: Dataset, ticker: str, years: int = YEARS) -> pd.DataFrame:
    """Up to `years` fiscal years, newest first, each as first reported: when it
    ended and was filed, revenue and its growth on the year before, gross,
    operating, net and free-cash-flow margins, free cash flow, return on invested
    capital (where that capital is above zero), net debt (debt less cash), diluted
    EPS, the dividend a share, and the
    diluted share count with its change. Amounts in US dollars.

    A share count from a year that ended before the stock listed is often a
    private company's (Rivian's was 101,000 for 2020 and 204 million for 2021), so
    the change against it is left out, and `listed` says which years ended after
    the first price."""
    if "fundamentals" not in data.version:
        return pd.DataFrame()
    rows = data.query(ANNUAL.format(n=int(years) + 1), {"t": ticker.upper()})  # +1: growth
    if rows.empty:
        return rows
    for column in ("reportperiod", "filed"):
        rows[column] = pd.to_datetime(rows[column])
    who = identity(data, ticker)
    first = who["listed"] if who and who["listed"] is not None else None
    rows["listed"] = rows["reportperiod"] >= first if first is not None else True
    revenue = rows["revenue"].where(rows["revenue"] > 0)
    earlier = rows.shift(-1)  # the row below is the year before
    earlier.loc[~earlier["listed"].fillna(False).astype(bool), "shareswadil"] = np.nan
    out = pd.DataFrame({
        "period": rows["reportperiod"], "filed": rows["filed"],
        "revenue": rows["revenue"],
        "revenue_growth": rows["revenue"] / earlier["revenue"].where(earlier["revenue"] > 0) - 1,
        "gross_margin": rows["grossmargin"],
        "operating_margin": rows["opinc"] / revenue,
        "net_margin": rows["netinc"] / revenue,
        "fcf": rows["fcf"],
        "fcf_margin": rows["fcf"] / revenue,
        "roic": rows["roic"],
        "net_debt": rows["debt"] - rows["cashneq"],
        "eps": rows["eps"], "dps": rows["dps"],
        "shares": rows["shareswadil"],
        "share_change": rows["shareswadil"] / earlier["shareswadil"]
        .where(earlier["shareswadil"] > 0) - 1,
        "converted": rows["fxusd"].fillna(1) != 1,
        "listed": rows["listed"].astype(bool),
    })
    return out.head(years).reset_index(drop=True)


def growth_a_year(table: pd.DataFrame, column: str = "revenue") -> float:
    """The compound growth a year from the oldest year in `table` to the newest
    (as annual() returns it), when both are positive."""
    values = table[column].dropna()
    if len(values) < 2:
        return math.nan
    first, last = values.iloc[-1], values.iloc[0]
    span = (table.loc[values.index[0], "period"] - table.loc[values.index[-1], "period"]).days
    if first <= 0 or last <= 0 or span < 300:
        return math.nan
    return float((last / first) ** (365.25 / span) - 1)


def valuation(data: Dataset, ticker: str, years: int = YEARS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The company's valuation ratios each day for up to `years` years (date and a
    column for each of MEASURES), and a summary with a row for each: its latest
    value, its median, 10th and 90th percentiles over those years, the share of
    those days it was lower than now (`own`), and the share of all stocks with a
    lower value on the latest day (`market`). Values that aren't meaningful (see
    POSITIVE_ONLY) are dropped from the history and leave `now` empty."""
    summary_columns = ["measure", "label", "now", "median", "low", "high", "own", "market",
                       "days"]
    if "daily" not in data.version:
        return pd.DataFrame(), pd.DataFrame(columns=summary_columns)
    have = set(data.query("SELECT * FROM daily LIMIT 0").columns)
    measures = [m for m in MEASURES if m in have]
    if not measures:
        return pd.DataFrame(), pd.DataFrame(columns=summary_columns)
    listed = ", ".join(measures)
    history = data.query(f"SELECT date, {listed} FROM daily WHERE ticker = $t ORDER BY date",
                         {"t": ticker.upper()})
    if history.empty:
        return history, pd.DataFrame(columns=summary_columns)
    history["date"] = pd.to_datetime(history["date"])
    since = history["date"].iloc[-1] - pd.DateOffset(years=years)
    history = history[history["date"] > since].reset_index(drop=True)
    for m in measures:
        if m in POSITIVE_ONLY:
            history[m] = history[m].where(history[m] > 0)
    latest_day = history["date"].iloc[-1]
    market = data.query(f"SELECT {listed} FROM daily WHERE date = $d",
                        {"d": latest_day.date()})
    rows = []
    for m in measures:
        values = history[m].dropna()
        now = history[m].iloc[-1]
        everyone = market[m].dropna()
        if m in POSITIVE_ONLY:
            everyone = everyone[everyone > 0]
        rows.append({
            "measure": m, "label": MEASURES[m], "now": now,
            "median": values.median() if len(values) else math.nan,
            "low": values.quantile(0.1) if len(values) else math.nan,
            "high": values.quantile(0.9) if len(values) else math.nan,
            "own": float((values < now).mean()) if pd.notna(now) and len(values) else math.nan,
            "market": float((everyone < now).mean())
            if pd.notna(now) and len(everyone) else math.nan,
            "days": len(values)})
    return history, pd.DataFrame(rows, columns=summary_columns)


# ------------------------------------------------------ what the price assumes

AHEAD = 10  # years of growth the price is read for
LATER = 0.025  # growth a year after them, for ever
OVER_TREASURY = 0.04  # the discount rate is the 10-year Treasury yield and this
NO_TREASURY = 0.09  # the discount rate when the lake has no Treasury yields
TAX = 0.21  # saved on interest, which free cash flow is after
USUAL_YEARS = 5  # the fiscal years whose median cash margin is its usual one
GROWTH_LOOKED = (-0.5, 1.0)  # growth a year looked for; beyond, said to be beyond
FILED_WITHIN = 9  # months after a fiscal year ends by which nearly every company has reported
# Revenue bands for the base rates, in US dollars of the day, and how fast companies
# in them went on to grow.
BANDS = (0.0, 250e6, 1e9, 5e9, 25e9, 100e9, math.inf)
GREW = (-math.inf, 0.0, 0.05, 0.10, 0.15, 0.20, 0.30, math.inf)

CASH = """
SELECT calendardate, revenue / nullif(fxusd, 0) AS revenue,
       debt / nullif(fxusd, 0) AS debt, cashneq / nullif(fxusd, 0) AS cash,
       -- Free cash flow before interest (after the tax it saves) and after the pay
       -- given in shares, of revenue above zero.
       (fcf + coalesce(intexp, 0) * (1 - {tax}) - coalesce(sbcomp, 0))
           / CASE WHEN revenue > 0 THEN revenue END AS margin,
       fcf / CASE WHEN revenue > 0 THEN revenue END AS fcf_margin
FROM fundamentals WHERE ticker = $t AND dimension = $dimension
-- One row a period: the figures as first reported.
QUALIFY row_number() OVER (PARTITION BY calendardate ORDER BY date) = 1
ORDER BY calendardate DESC LIMIT {n}
"""

LATER_REVENUE = """
WITH y AS (
    SELECT ticker, calendardate, revenue / nullif(fxusd, 0) AS revenue
    FROM fundamentals WHERE dimension = 'ARY'
    QUALIFY row_number() OVER (PARTITION BY ticker, calendardate ORDER BY date) = 1)
SELECT a.calendardate, a.revenue, b.revenue AS later
FROM y AS a LEFT JOIN y AS b
  ON b.ticker = a.ticker AND b.calendardate = a.calendardate + INTERVAL {years} YEAR
WHERE a.revenue > 0 AND a.revenue >= $low AND a.revenue < $high
  AND a.calendardate + INTERVAL {years} YEAR <= $until
"""


def worth(revenue: float, margin: float, growth: float, rate: float, later: float = LATER,
          ahead: int = AHEAD) -> float:
    """What a business is worth today if its revenue grows `growth` a year for
    `ahead` years and `later` a year from then on, turning `margin` of it into free
    cash each year, with each year's cash discounted at `rate` a year."""
    if rate <= later:
        return math.inf
    years = np.arange(1, ahead + 1)
    flows = revenue * margin * (1 + growth) ** years
    discount = (1 + rate) ** years
    return float((flows / discount).sum()
                 + flows[-1] * (1 + later) / (rate - later) / discount[-1])


def growth_needed(value: float, revenue: float, margin: float, rate: float) -> float:
    """The growth a year for AHEAD years at which the business is worth `value`:
    -inf or inf when it lies beyond GROWTH_LOOKED, NaN when no growth can give it (a
    margin at or below zero, or no value)."""
    if not (revenue > 0 and margin > 0 and value > 0):
        return math.nan
    low, high = GROWTH_LOOKED
    if worth(revenue, margin, low, rate) >= value:
        return -math.inf
    if worth(revenue, margin, high, rate) <= value:
        return math.inf
    for _ in range(100):
        middle = (low + high) / 2
        low, high = (middle, high) if worth(revenue, margin, middle, rate) < value else (low, middle)
    return (low + high) / 2


def margin_needed(value: float, revenue: float, growth: float, rate: float) -> float:
    """The cash margin at which the business is worth `value` if its revenue grows
    `growth` a year for AHEAD years (worth is in proportion to the margin)."""
    if not (revenue > 0 and value > 0) or not math.isfinite(growth):
        return math.nan
    return value / worth(revenue, 1.0, growth, rate)


def _rate(data: Dataset) -> tuple[float, float | None]:
    """The discount rate, and the 10-year Treasury yield it is built on (None
    without the rates table, when it is NO_TREASURY)."""
    yields = data.rates()
    if yields is None or yields["yield_10y"].dropna().empty:
        return NO_TREASURY, None
    treasury = float(yields["yield_10y"].dropna().iloc[-1]) / 100
    return treasury + OVER_TREASURY, treasury


def implied(data: Dataset, ticker: str) -> dict | None:
    """What today's price needs the company to do, read as a discounted cash flow
    run backwards, set against what it has done.

    The business is valued at its market value and its debt less its cash. Its
    cash margin is free cash flow before interest (after the tax interest saves)
    and after the pay it gives in shares, of revenue: the cash a year's sales leave
    for its owners and lenders. Read with its usual cash margin (the median of its
    past USUAL_YEARS fiscal years), the price gives the growth a year its revenue
    needs for AHEAD years, slowing to LATER for ever after, each year discounted at
    the 10-year Treasury yield and OVER_TREASURY; read with its growth of the past
    five years, it gives the cash margin needed. Set against them: its growth over
    three, five and ten years, its cash margin each year, and how often companies
    of its size have grown that fast (base_rates).

    None without a market value or revenue; for a financial company, a REIT or one
    whose cash is worth more than its market value, `unworked` says why and the rest is
    left out."""
    who = identity(data, ticker)
    priced = market_value(data, ticker)
    if who is None or who["kind"] != "stock" or priced is None or "fundamentals" not in \
            data.version:
        return None
    ticker = who["ticker"]
    found = {"ticker": ticker, "date": priced[0], "market_value": priced[1], "unworked": None}
    if who["sector"] == "Financial Services":
        found["unworked"] = ("A bank's or an insurer's debt is part of its business, so its free "
                             "cash flow says little of what it is worth: what the price assumes "
                             "isn't worked out for financial companies.")
        return found
    if (who["industry"] or "").startswith("REIT"):
        found["unworked"] = ("A REIT's spending on property is mostly buying more of it, paid "
                             "for with new shares and debt, so its free cash flow says little "
                             "of what it is worth: what the price assumes isn't worked out for "
                             "REITs.")
        return found
    numbers = {c: float for c in ("revenue", "debt", "cash", "margin", "fcf_margin")}
    trailing = data.query(CASH.format(tax=TAX, n=1),
                          {"t": ticker, "dimension": "ART"}).astype(numbers)
    if trailing.empty or not trailing["revenue"].iloc[0] > 0:
        return None
    now = trailing.iloc[0]
    debt = 0.0 if pd.isna(now["debt"]) else float(now["debt"])
    cash = 0.0 if pd.isna(now["cash"]) else float(now["cash"])
    value = priced[1] + debt - cash
    found.update({"debt": debt, "cash": cash, "value": value, "revenue": float(now["revenue"]),
                  "period": pd.Timestamp(now["calendardate"]),
                  "margin_now": float(now["margin"]), "fcf_margin_now": float(now["fcf_margin"])})
    if value <= 0:
        found["unworked"] = ("Its cash less its debt is more than the market values it at: the "
                             "price assumes the business is worth nothing, or less.")
        return found
    history = data.query(CASH.format(tax=TAX, n=YEARS),
                         {"t": ticker, "dimension": "ARY"}).astype(numbers)
    history["calendardate"] = pd.to_datetime(history["calendardate"])
    usual = history["margin"].head(USUAL_YEARS).dropna()
    years = annual(data, ticker, YEARS + 1)  # +1: ten years of growth
    grew = {n: growth_a_year(years.head(n + 1)) if len(years) > n else math.nan
            for n in (3, 5, YEARS)}
    used = next((n for n in (5, 3, YEARS) if pd.notna(grew[n])), None)
    rate, treasury = _rate(data)
    margin = float(usual.median()) if len(usual) else math.nan
    needed = growth_needed(value, found["revenue"], margin, rate)
    margins = sorted({round(margin, 4)} | {m / 100 for m in range(5, 100, 5)
                                           if abs(m / 100 - margin) <= 0.1} if margin > 0
                     else [m / 100 for m in range(5, 30, 5)])
    rates = (rate - 0.01, rate, rate + 0.01)
    grid = pd.DataFrame([[growth_needed(value, found["revenue"], m, r) for r in rates]
                         for m in margins], index=pd.Index(margins, name="margin"),
                        columns=pd.Index(rates, name="rate"))
    found.update({
        "rate": rate, "treasury": treasury, "margin": margin, "margin_years": len(usual),
        "history": history.rename(columns={"calendardate": "period"}),
        "growth_needed": needed, "grew": grew, "grew_over": used,
        "margin_needed": margin_needed(value, found["revenue"], grew[used], rate)
        if used else math.nan,
        "grid": grid,
        "base": base_rates(data, found["revenue"], needed) if math.isfinite(needed) else None})
    base = found["base"]
    found["margin_at_median"] = (margin_needed(value, found["revenue"], base["median"], rate)
                                 if base and pd.notna(base["median"]) else math.nan)
    return found


def base_rates(data: Dataset, revenue: float, growth: float, years: int = AHEAD,
               until: pd.Timestamp | None = None) -> dict | None:
    """How often companies of the same size have grown as fast: every fiscal year
    in which a company's revenue fell in the same band of BANDS as `revenue`, the
    growth a year of its revenue over the `years` years after (for those still
    reporting then), the share that grew `growth` a year or more, their median
    growth, and how they spread over the steps of GREW. Only fiscal years whose
    later one ended FILED_WITHIN months before `until` (by default the latest
    close) are counted, so a company that hasn't yet reported isn't taken for one
    that stopped."""
    if not (revenue > 0) or "fundamentals" not in data.version:
        return None
    band = int(np.searchsorted(BANDS, revenue, side="right")) - 1
    low, high = BANDS[band], BANDS[band + 1]
    until = (until if until is not None else data.calendar[-1]) - pd.DateOffset(
        months=FILED_WITHIN)
    rows = data.query(LATER_REVENUE.format(years=int(years)),
                      {"low": low, "high": high if math.isfinite(high) else 1e18,
                       "until": pd.Timestamp(until).date()})
    if rows.empty:
        return None
    reporting = rows[rows["later"].notna()]
    rate = np.where(reporting["later"] > 0,
                    (reporting["later"].clip(lower=1e-9) / reporting["revenue"])
                    ** (1 / years) - 1, -1.0)
    steps = pd.cut(pd.Series(rate), bins=list(GREW), right=False)
    spread = steps.value_counts(sort=False)
    labels = [_step(a, b) for a, b in zip(GREW[:-1], GREW[1:])]
    return {"low": low, "high": high, "years": years,
            "since": pd.Timestamp(rows["calendardate"].min()).year,
            "started": len(rows), "reporting": len(reporting),
            "share": float((rate >= growth - 1e-12).mean()) if len(reporting) else math.nan,
            "median": float(np.median(rate)) if len(reporting) else math.nan,
            "spread": pd.DataFrame({"grew": labels, "times": spread.to_numpy(),
                                    "share": spread.to_numpy() / max(len(reporting), 1)})}


def _step(low: float, high: float) -> str:
    if not math.isfinite(low):
        return "shrank"
    if not math.isfinite(high):
        return f"{low:.0%} or more"
    return f"{low:.0%} to {high:.0%}"


def band_name(low: float, high: float) -> str:
    def amount(value):
        return f"${value / 1e9:g}bn" if value >= 1e9 else f"${value / 1e6:g}M"

    if low <= 0:
        return f"under {amount(high)}"
    if not math.isfinite(high):
        return f"over {amount(low)}"
    return f"{amount(low)} to {amount(high)}"


def growth_text(value: float) -> str:
    """A growth needed a year, in words for its bounds."""
    if pd.isna(value):
        return "n/a"
    if value == math.inf:
        return f"over {GROWTH_LOOKED[1]:+.0%}"
    if value == -math.inf:
        return f"under {GROWTH_LOOKED[0]:+.0%}"
    return f"{value:+.1%}"


def describe_implied(found: dict | None) -> list[str]:
    """What the price assumes, in words."""
    if found is None:
        return ["Without a market value and revenue, what the price assumes can't be worked "
                "out."]
    if found["unworked"] and "value" not in found:
        return [found["unworked"]]
    owes, day = found["debt"] - found["cash"], found["date"]
    lines = [f"At the close on {day.day} {day:%B %Y} the market values it at "
             f"{money(found['market_value'])}, and its "
             + (f"debt less its cash at {money(owes)}" if owes >= 0
                else f"cash less its debt at {money(-owes)}")
             + (f": {money(found['value'])} for the business." if found["value"] > 0 else ".")]
    if found["unworked"]:
        return [*lines, found["unworked"]]
    usual, years = found["margin"], found["margin_years"]
    if years:
        lines.append(
            f"Its cash margin, free cash flow before interest and after the pay it gives in "
            f"shares, has been {_pct(usual)} at the median of its past {years} fiscal years"
            + (f" ({_pct(found['margin_now'])} over the past four quarters)."
               if pd.notna(found["margin_now"]) else "."))
    rate = (f"discounting each year at {_pct(found['rate'])} (the 10-year Treasury's "
            f"{found['treasury']:.2%} and {OVER_TREASURY * 100:g} points more)"
            if found["treasury"] is not None else
            f"discounting each year at {_pct(found['rate'])} (the lake has no Treasury "
            f"yields)")
    needed = found["growth_needed"]
    if pd.isna(needed):
        lines.append("At a cash margin below zero no growth gives the price, since each "
                     "sale would use cash: the price counts on the margin rising." if years
                     else "Without its yearly cash flows the growth the price needs can't be "
                     "worked out.")
    elif needed == math.inf:
        lines.append(f"At that margin no growth up to {GROWTH_LOOKED[1]:.0%} a year for "
                     f"{AHEAD} years gives the price, {rate}.")
    elif needed == -math.inf:
        lines.append(f"At that margin the price is less than the business would be worth if "
                     f"its revenue halved every year for {AHEAD} years, {rate}.")
    elif needed >= 0:
        lines.append(f"At that margin the price needs revenue to grow {_pct(needed)} a year "
                     f"for {AHEAD} years and {LATER:.1%} a year after, {rate}.")
    else:
        lines.append(f"At that margin the price is met even if revenue shrinks {_pct(-needed)} "
                     f"a year for {AHEAD} years and grows {LATER:.1%} a year after, {rate}.")
    grew, used = found["grew"], found["grew_over"]
    if used:
        spans = [n for n in (3, 5, YEARS) if pd.notna(grew[n])]
        said = [f"{_pct(grew[n], True)} over the past {n}" for n in spans]
        said[0] = said[0].replace(" over the past", " a year over the past") + " years"
        line = "Its revenue grew " + _and(said) + "."
        if pd.notna(found["margin_needed"]):
            line += (f" At its growth of the past {used} years the price needs a cash margin "
                     f"of {_pct(found['margin_needed'])}")
            best = found["history"]["margin"].max()
            line += (f"; its best of the past {len(found['history'])} years was {_pct(best)}."
                     if pd.notna(best) else ".")
        lines.append(line)
    base = found["base"]
    if base and base["reporting"]:
        lines.append(
            f"Of the {base['started']:,} times since {base['since']} that a company had revenue "
            f"of {band_name(base['low'], base['high'])} in a year, {base['reporting']:,} were still "
            f"reporting {base['years']} years on, and {_few(base['share'])} of those had "
            + (f"grown it {_pct(needed)} a year or more" if needed >= 0 else
               f"done no worse than shrink it {_pct(-needed)} a year")
            + (f"; at their median growth, {_pct(base['median'], True)} a year, the price needs "
               f"a cash margin of {_pct(found['margin_at_median'])}."
               if pd.notna(found["margin_at_median"]) else "."))
    return lines


def _few(share: float) -> str:
    """A share in words that keeps a small one from reading as none."""
    if share == 0:
        return "none"
    return f"{share:.1%}" if share < 0.01 else f"{share:.0%}"


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# ---------------------------------------------------------------- the signals


def signals(panel, ticker: str) -> pd.DataFrame | None:
    """Every measure the Study tab can use (observatory/measures.py), for one stock
    at the panel's latest date, set against the other stocks the models rank: its
    section, name and what it is, its value, and `rank`, the share of those stocks
    with a lower value (0 to 1), and `above`, the share with a higher one (the two
    differ by the ties: most stocks have no insider buyers, say); then the value and
    rank at the month end a year or more before (`value_before`, `rank_before`).
    None when the stock isn't among those ranked on the latest date: too small, too
    thinly traded, or a financial."""
    from .observatory import measures

    dates = panel.dates
    if not len(dates):
        return None
    latest = dates[-1]
    before = dates[dates <= latest - pd.DateOffset(years=1)]
    wanted = [latest] + ([before[-1]] if len(before) else [])
    shown = [(section, name) for section, names in measures.SECTIONS.items()
             if section not in ("The company",) for name in names if name in panel.names]
    names = [name for _, name in shown]
    rows = _panel_rows(panel, wanted, names)
    ticker = ticker.upper()
    now = rows[rows["date"] == latest]
    if ticker not in set(now["ticker"]):
        return None
    known = measures.catalogue()

    def placed(day) -> tuple[pd.Series, pd.Series, pd.Series]:
        those = rows[rows["date"] == day].set_index("ticker")[names]
        if ticker not in those.index:
            return (pd.Series(np.nan, index=names),) * 3
        mine = those.loc[ticker]
        counted = those.notna().sum()
        lower = (those < mine).sum() / counted
        higher = (those > mine).sum() / counted
        return mine, lower.where(mine.notna()), higher.where(mine.notna())

    value, rank, above = placed(latest)
    value_before, rank_before, _ = placed(wanted[1]) if len(wanted) > 1 else (
        (pd.Series(np.nan, index=names),) * 3)
    out = pd.DataFrame({"section": [s for s, _ in shown], "measure": names,
                        "what": [known[n] for n in names]})
    for column, series in (("value", value), ("rank", rank), ("above", above),
                           ("value_before", value_before), ("rank_before", rank_before)):
        out[column] = series.reindex(names).astype(float).to_numpy()
    out.attrs.update(date=latest, before=wanted[1] if len(wanted) > 1 else None,
                     stocks=int(now["ticker"].nunique()))
    return out


def _panel_rows(panel, dates, names) -> pd.DataFrame:
    """The panel's rows on a few dates: read straight from its file, not a column at a
    time, when it has one."""
    if getattr(panel, "file", None) is not None:
        import duckdb

        listed = ", ".join(f'"{n}"' for n in names)
        con = duckdb.connect()
        try:
            rows = con.execute(
                f"SELECT date, ticker, {listed} FROM read_parquet($file) "
                "WHERE date IN (SELECT unnest($dates))",
                {"file": str(panel.file), "dates": [pd.Timestamp(d).to_pydatetime()
                                                    for d in dates]}).df()
        finally:
            con.close()
        rows["date"] = pd.to_datetime(rows["date"]).dt.as_unit("ns")
        return rows
    frame = panel.frame(["date", "ticker", *names])
    return frame[frame["date"].isin(dates)]


def describe_signals(table: pd.DataFrame | None, extreme: float = 0.1,
                     most: int = 5) -> list[str]:
    """What stands out among a stock's signals (as signals() gives them), in words:
    the model's ranking, any warnings, and the measures in the top or bottom tenth,
    the `most` furthest out at each end.
    The top tenth is higher than nine in ten of the others, the bottom lower than nine
    in ten, so a stock tied with many (no insider buyers, say) is in neither."""
    if table is None:
        return ["Not among the stocks the models rank (ordinary US common stock of at least $5 "
                "a share, $300M of market value and $2M traded a day, without financials and "
                "real estate), so its signals aren't set against theirs."]
    by = table.set_index("measure")
    day = table.attrs.get("date")
    lines = []
    score = by["value"].get("model_score")
    if score is not None and pd.notna(score):
        fifth = FIFTHS[min(int(score * 5), 4)]
        lines.append(f"The model ranks it in its {fifth} fifth (score {score:.2f}, 1 best) of "
                     f"the {table.attrs.get('stocks', 0):,} stocks ranked"
                     + (f" at {day:%Y-%m-%d}" if day is not None else "") + ".")

    def said(names) -> list[str]:
        return [_lower_first(by.loc[n, "what"].split(" in the past year")[0].rstrip(","))
                for n in names if n in by.index and pd.notna(by.loc[n, "value"])
                and by.loc[n, "value"] > 0]

    warnings = by["value"].get("flg_warnings")
    if warnings is not None and pd.notna(warnings) and warnings > 0:
        flagged = said(WARNING_FLAGS)
        if len(flagged) < warnings:
            flagged.append("rewrote much of its risk factors")
        lines.append(f"Warnings in force: {int(warnings)} (in the past year it "
                     f"{'; '.join(flagged)}). Stocks with two or more have lagged; a "
                     "warning is a reason to read the filing, not a sell signal.")
    other = said(OTHER_FLAGS)
    if other:
        lines.append(f"Also in the past year it {'; '.join(other)} (not warnings: nothing "
                     "consistent followed these).")
    measured = (table["section"] != "The model") & ~table["measure"].str.startswith("flg_")
    for label, share, word in (("Among the highest", "rank", "higher"),
                               ("Among the lowest", "above", "lower")):
        rows = table[measured & (table[share] >= 1 - extreme - 1e-9)].sort_values(
            share, ascending=False, kind="stable")
        if len(rows):
            listed = "; ".join(f"{_lower_first(r.what)} ({_figure(r.value)}, {word} than "
                               f"{getattr(r, share):.0%})" for r in rows.head(most).itertuples())
            more = f"; and {len(rows) - most} more in the table" if len(rows) > most else ""
            lines.append(f"{label} {extreme:.0%} of stocks: {listed}{more}.")
    return lines


def _lower_first(text: str) -> str:
    """'Return over…' to 'return over…', but 'EBIT / …' as it is."""
    if len(text) > 1 and text[0].isupper() and not text[1].isupper():
        return text[0].lower() + text[1:]
    return text


def _figure(value: float) -> str:
    return "n/a" if pd.isna(value) else f"{value:,.3g}"


# ---------------------------------------------------------------- what its reports newly say

PASSAGES = 8  # of the latest annual report's newly said passages, the most novel shown
THEMES_SHOWN = 5


def reports(data_dir, ticker: str, themes=None) -> dict | None:
    """What a company's reports newly say of its risks, from the filings index.

    `annual`: its latest annual report (filed, accession, `compared`: whether there
    was one the year before to set it against), or None. `new`: that report's
    newly said risk passages, those nothing in the year before's comes close to in
    meaning, least like anything before first: filed, text, words, closest (to
    anything before, 0 to 1), theme and label. `themes`: those passages by theme,
    with the share of companies adding to the theme in the report's year and the
    average of the years before. `previous`: the annual report before it, if any.
    `quarterly`: the risk passages its quarterly reports added since that previous
    annual report, newest first: what led up to the latest one, and anything since;
    None if the quarterly reports haven't been judged here.

    `themes` is the index's themes (trends.themes), if already loaded. None when
    the reports aren't indexed on this machine: they are on the server."""
    from pathlib import Path

    import duckdb

    from .filings import quarterly, trends

    data_dir = Path(data_dir)
    held = trends.meta(data_dir)
    if held is None:
        return None
    ticker = ticker.upper()
    con = duckdb.connect()
    try:
        texts = trends._glob(data_dir, "text")
        filed = con.execute(
            f"SELECT cik, accession, filed, compared FROM read_parquet('{texts}') WHERE cik IN "
            f"(SELECT cik FROM read_parquet('{texts}') WHERE ticker = $t) "
            "ORDER BY filed DESC, accession DESC", {"t": ticker}).df()
        out = {"annual": None, "previous": None, "new": _no_passages(), "themes": None,
               "quarterly": _no_passages()}
        if filed.empty:
            return out
        filed["filed"] = pd.to_datetime(filed["filed"])
        ciks = sorted(set(filed["cik"].astype(int)))
        out["annual"] = filed.iloc[0][["accession", "filed", "compared"]].to_dict()
        out["annual"]["compared"] = bool(out["annual"]["compared"])
        if len(filed) > 1:
            out["previous"] = filed.iloc[1][["accession", "filed"]].to_dict()
        new = con.execute(
            "SELECT filename, file_row_number AS row, filed, passage, words, closest, text "
            f"FROM read_parquet('{trends._glob(data_dir, 'new')}', filename = true, "
            "file_row_number = true) WHERE accession = $a ORDER BY closest, passage",
            {"a": out["annual"]["accession"]}).df()
        since = out["previous"]["filed"] if out["previous"] else (
            out["annual"]["filed"] - pd.Timedelta(days=400))
        added = None
        if (quarterly.local(data_dir) / "new").exists():
            added = con.execute(
                "SELECT accession, filed, passage, words, closest, text "
                f"FROM read_parquet('{quarterly._glob(data_dir, 'new')}') "
                "WHERE cik IN (SELECT unnest($ciks)) AND filed > $since "
                "ORDER BY filed DESC, closest, passage",
                {"ciks": ciks, "since": since.date()}).df()
    finally:
        con.close()

    if themes is None:
        try:
            themes = trends.themes(data_dir)
        except ValueError:
            themes = None
    labels = None
    if themes is not None and themes.meta.get("stamp") == held.get("stamp"):
        labels = _annual_themes(data_dir, new)  # sorted from this very index: rows line up
    named = ({} if themes is None else
             {int(r["theme"]): trends.label(r) for r in themes.table.to_dict("records")})
    new = new.drop(columns=["filename", "row"]).assign(
        theme=labels if labels is not None else pd.NA)
    new["label"] = new["theme"].map(lambda t: named.get(int(t)) if pd.notna(t) else None)
    new["filed"] = pd.to_datetime(new["filed"])
    out["new"] = new
    if labels is not None and len(new):
        out["themes"] = _theme_counts(themes, new, out["annual"]["filed"].year)

    if added is None:
        out["quarterly"] = None
    elif len(added):
        added["filed"] = pd.to_datetime(added["filed"])
        added["theme"] = pd.NA
        if themes is not None and quarterly.current(data_dir):
            members = pd.read_parquet(quarterly.local(data_dir) / "members.parquet",
                                      columns=["accession", "passage", "theme"],
                                      filters=[("accession", "in", list(set(added["accession"])))])
            added = added.drop(columns="theme").merge(members, on=["accession", "passage"],
                                                      how="left")
        added["label"] = added["theme"].map(lambda t: named.get(int(t)) if pd.notna(t) else None)
        added["since_annual"] = added["filed"] > out["annual"]["filed"]
        out["quarterly"] = added.sort_values(["filed", "closest"], ascending=[False, True],
                                             ignore_index=True)
    return out


def _no_passages() -> pd.DataFrame:
    return pd.DataFrame(columns=["filed", "passage", "words", "closest", "text", "theme",
                                 "label"])


def _annual_themes(data_dir, rows: pd.DataFrame) -> np.ndarray | None:
    """The theme each newly said passage was sorted into: labels.npy holds one a
    passage, in the order of the index's parts."""
    from pathlib import Path

    from .filings import trends

    file = trends.folder(data_dir) / "themes" / "labels.npy"
    if not file.exists():
        return None
    labels = np.load(file, mmap_mode="r")
    parts = trends._parts(data_dir)
    if sum(count for _, _, count in parts) != len(labels):
        return None
    starts = {path.stem: start for path, start, _ in parts}
    at = [starts[Path(name).stem] + int(row) for name, row in zip(rows["filename"], rows["row"])]
    return np.asarray(labels[at], dtype=int) if at else np.zeros(0, dtype=int)


def _theme_counts(themes, new: pd.DataFrame, year: int) -> pd.DataFrame:
    """A report's newly said passages by theme, most first, with the share of companies
    adding to each theme that year and the average of the years before."""
    from .filings import trends

    counts = (new.groupby(["theme", "label"])["passage"].size().rename("passages")
              .reset_index().sort_values(["passages", "theme"], ascending=[False, True]))
    years = themes.years.pivot(index="theme", columns="year", values="share").fillna(0.0)
    before = [y for y in years.columns if year - trends.USUAL_YEARS <= y < year]
    counts["share"] = counts["theme"].map(years[year] if year in years.columns
                                          else pd.Series(dtype=float))
    counts["usual"] = counts["theme"].map(years[before].mean(axis=1) if before
                                          else pd.Series(dtype=float))
    return counts.reset_index(drop=True)


def describe_reports(found: dict | None, most: int = THEMES_SHOWN) -> list[str]:
    """What a company's reports newly say, as reports() gives it, in words."""
    if found is None:
        return ["The reports aren't indexed on this machine: they are on the server."]
    annual = found["annual"]
    if annual is None:
        return ["No annual report of its is in the filings index."]
    day = f"{annual['filed']:%Y-%m-%d}"
    new = found["new"]
    if not annual["compared"]:
        lines = [f"Its annual report filed {day} had none the year before to set it against."]
    elif new.empty:
        lines = [f"Its annual report filed {day} newly says nothing in its risk factors: every "
                 "passage comes close in meaning to one in the report before."]
    else:
        lines = [f"Its annual report filed {day} newly says {len(new):,} risk "
                 + ("passage" if len(new) == 1 else "passages")
                 + ": nothing in the report before comes close to them in meaning."]
        by = found["themes"]
        if by is not None and len(by):
            from .filings import trends

            def counted(r) -> str:
                share = (f"; {r.share:.1%} against {r.usual:.1%}" if pd.notna(r.share)
                         and pd.notna(r.usual) else "")
                return f"{r.label} ({r.passages}{share})"

            lines.append(
                f"By theme, with the share of companies adding to each in {annual['filed'].year} "
                f"against the {trends.USUAL_YEARS} years before: "
                + "; ".join(counted(r) for r in by.head(most).itertuples())
                + (f"; and {len(by) - most} more" if len(by) > most else "") + ".")
    added = found["quarterly"]
    previous = found["previous"]
    after = (f"the annual report of {previous['filed']:%Y-%m-%d}" if previous
             else "the 400 days before it")
    if added is None:
        return lines
    if len(added):
        each = added.groupby("filed").size().sort_index(ascending=False)
        lines.append(f"Its quarterly reports since {after} added {len(added):,} risk "
                     + ("passage" if len(added) == 1 else "passages") + ": "
                     + ", ".join(f"{n} in the one filed {d:%Y-%m-%d}" for d, n in each.items())
                     + ".")
    else:
        lines.append(f"Its quarterly reports since {after} added no risk passage that its "
                     "annual report hadn't already said.")
    return lines


# ---------------------------------------------------------------- among its peers

MOVES_ALIKE = 0.3  # the least correlation for a stock that moves like it to be a peer
MOVES_LOOKED = 10  # how many of the stocks moving most like it are looked at
NAMED_TIMES = 2  # a report naming another company this often or more links the two
STALE_DAYS = 10  # a company not priced within this many days of the latest close is left out
PEERS_SAID = 8  # peers named in words; the table has them all
# The figures each company in the comparison has, and their names in words.
COMPARED = {
    "marketcap": "market value", "revenue": "revenue over the past four quarters",
    "revenue_growth": "revenue growth", "gross_margin": "gross margin",
    "operating_margin": "operating margin", "net_margin": "net margin",
    "roic": "return on invested capital", "pe": "P/E", "evebitda": "EV/EBITDA", "ps": "P/S",
    "return_1y": "return over the past year"}
PERCENTS = {"revenue_growth", "gross_margin", "operating_margin", "net_margin", "roic",
            "return_1y"}
# Set against the median in words, in this order.
SET_AGAINST = ("revenue_growth", "operating_margin", "roic", "pe", "evebitda", "ps",
               "return_1y")

TRAILING = """
WITH f AS (
    -- A margin is only a margin of revenue above zero, and a return only on invested
    -- capital above zero.
    SELECT ticker, calendardate,
           revenue / nullif(fxusd, 0) AS revenue,
           gp / CASE WHEN revenue > 0 THEN revenue END AS gross_margin,
           opinc / CASE WHEN revenue > 0 THEN revenue END AS operating_margin,
           netinccmn / CASE WHEN revenue > 0 THEN revenue END AS net_margin,
           CASE WHEN invcapavg > 0 THEN roic END AS roic
    FROM fundamentals WHERE dimension = 'ART' AND ticker IN (SELECT unnest($t))
    -- One row a period: the figures as first reported.
    QUALIFY row_number() OVER (PARTITION BY ticker, calendardate ORDER BY date) = 1)
SELECT now.*,
       CASE WHEN before.revenue > 0 AND now.revenue >= 0
            THEN now.revenue / before.revenue - 1 END AS revenue_growth
FROM f AS now LEFT JOIN f AS before
  ON before.ticker = now.ticker AND before.calendardate = now.calendardate - INTERVAL 1 YEAR
QUALIFY row_number() OVER (PARTITION BY now.ticker ORDER BY now.calendardate DESC) = 1
"""


def relations(ticker: str, kin=None, cust=None, moves=None) -> pd.DataFrame:
    """Whom a company is compared with, and why, from what is known of what it is
    rather than from a sector code.

    Its peers: the companies whose annual reports describe a business most like its
    own (kinship: `alike`, 0 to 1), and the stocks whose moves, the market's part
    aside, have been most like its own (links: `correlation`, MOVES_ALIKE or more).
    Its chain, the rest it deals with: the customers its report names (`customer`:
    their share of its revenue, in percent, where given), the suppliers whose
    reports name it (`supplier`: its share of theirs), and companies its report
    names, or whose reports name it, NAMED_TIMES times or more (`named`,
    `names_it`), which may be rivals, partners or buyers. A company that reads or
    moves alike is a peer whatever else it is (Monster, Coca-Cola's supplier, is
    its peer too), and its `why` says the rest. One row a company, `relation`
    "peer" or "chain", `why` in words; peers found more ways first. Any of kin,
    cust and moves may be None."""
    from .observatory import links

    ticker = ticker.upper()
    found: dict[str, dict] = {}

    def at(other: str) -> dict:
        return found.setdefault(other, {
            "ticker": other, "alike": math.nan, "correlation": math.nan, "named": 0,
            "names_it": 0, "is_customer": False, "customer": math.nan,
            "is_supplier": False, "supplier": math.nan})

    if kin is not None:
        for r in kin.peers[kin.peers["ticker"] == ticker].itertuples():
            at(r.peer)["alike"] = float(r.alike)
        sure = kin.mentions[kin.mentions["sure"].astype(bool)]
        for r in sure[sure["ticker"] == ticker].itertuples():
            at(r.names)["named"] = int(r.times)
        for r in sure[sure["names"] == ticker].itertuples():
            at(r.ticker)["names_it"] = int(r.times)
    if cust is not None:
        from .filings import customers

        theirs = customers.one(cust, ticker)
        for r in theirs["customers"].itertuples():
            row = at(r.customer)
            row["is_customer"] = True
            row["customer"] = _larger(row["customer"], r.share)
        for r in theirs["named_by"].itertuples():
            row = at(r.ticker)
            row["is_supplier"] = True
            row["supplier"] = _larger(row["supplier"], r.share)
    if moves is not None and ticker in set(moves.stocks["ticker"]):
        for r in links.peers(moves, ticker, MOVES_LOOKED).itertuples():
            if r.correlation >= MOVES_ALIKE:
                at(r.ticker)["correlation"] = float(r.correlation)
    found.pop(ticker, None)
    columns = ["ticker", "relation", "why", "alike", "correlation", "named", "names_it",
               "customer", "supplier"]
    if not found:
        return pd.DataFrame(columns=columns)
    out = pd.DataFrame(list(found.values()))
    dealt = out["is_customer"] | out["is_supplier"]
    peer = out["alike"].notna() | out["correlation"].notna()
    named = (out["named"] >= NAMED_TIMES) | (out["names_it"] >= NAMED_TIMES)
    out["relation"] = np.select([peer, dealt | named], ["peer", "chain"], "")
    out = out[out["relation"] != ""].copy()
    out["why"] = [_why(r) for r in out.to_dict("records")]
    out["ways"] = (out["alike"].notna().astype(int) + out["correlation"].notna().astype(int)
                   + named.reindex(out.index).astype(int))
    out["dealt"] = dealt.reindex(out.index)
    out["linked"] = out[["named", "names_it"]].max(axis=1)

    def ordered(relation: str, by: list[str]) -> pd.DataFrame:
        return out[out["relation"] == relation].sort_values(
            by, ascending=False, na_position="last", kind="stable")

    # Peers found more ways first; in the chain, customers and suppliers by their
    # share, then the companies only named, most named first.
    out = pd.concat([ordered("peer", ["ways", "alike", "correlation"]),
                     ordered("chain", ["dealt", "customer", "supplier", "linked"])])
    return out[columns].reset_index(drop=True)


def _larger(held: float, value) -> float:
    """The larger of two shares, either of which may be missing."""
    if value is None or pd.isna(value):
        return held
    return float(value) if pd.isna(held) else max(held, float(value))


def _times(n: int) -> str:
    return {1: "once", 2: "twice"}.get(n, f"{n} times")


def _why(r: dict) -> str:
    said = []
    if pd.notna(r["alike"]):
        said.append(f"reads alike {r['alike']:.2f}")
    if pd.notna(r["correlation"]):
        said.append(f"moves alike {r['correlation']:.2f}")
    if r["is_customer"]:
        said.append("its customer" + (f", {r['customer']:g}% of its revenue"
                                      if pd.notna(r["customer"]) else ""))
    if r["is_supplier"]:
        said.append("its supplier" + (f", which gets {r['supplier']:g}% of its revenue from it"
                                      if pd.notna(r["supplier"]) else ""))
    if r["named"] >= NAMED_TIMES:
        said.append(f"named {_times(r['named'])} in its report")
    if r["names_it"] >= NAMED_TIMES:
        said.append(f"names it {_times(r['names_it'])}")
    return "; ".join(said)


def figures(data: Dataset, tickers) -> pd.DataFrame:
    """The figures COMPARED, for each of some stocks, one row a ticker: its name,
    sector, industry, the day of its latest price (`priced`), market value in US
    dollars, the past four quarters' revenue (as first reported, converted to US
    dollars) and its growth on the four before, gross, operating and net margins
    (of revenue above zero only), return on invested capital (where that capital is
    above zero), P/E, EV/EBITDA and
    P/S at the latest close (below zero not meaningful, so left out), and the
    return, with dividends, over the past year."""
    tickers = list(dict.fromkeys(t.upper() for t in tickers))
    out = pd.DataFrame(index=pd.Index(tickers, name="ticker"),
                       columns=["name", "sector", "industry", "priced", *COMPARED], dtype=object)
    if not tickers:
        return out
    params = {"t": tickers}
    if "tickers" in data.version:
        named = data.query('SELECT ticker, name, sector, industry FROM tickers '
                           'WHERE "table" = \'stocks\' AND ticker IN (SELECT unnest($t))',
                           params).set_index("ticker")
        out.update(named)
    if "daily" in data.version:
        daily = data.query(
            "SELECT ticker, date AS priced, marketcap * 1e6 AS marketcap, pe, evebitda, ps "
            "FROM daily WHERE ticker IN (SELECT unnest($t)) "
            "QUALIFY row_number() OVER (PARTITION BY ticker ORDER BY date DESC) = 1",
            params).set_index("ticker")
        for column in ("pe", "evebitda", "ps"):  # below zero: losses, or no revenue
            daily[column] = daily[column].where(daily[column] > 0)
        out.update(daily)
    if "fundamentals" in data.version:
        out.update(data.query(TRAILING, params).set_index("ticker").drop(
            columns="calendardate"))
    prices = data.prices(tickers, "closeadj").reindex(columns=tickers)
    if len(prices) > TRADING_DAYS:
        out["return_1y"] = prices.iloc[-1] / prices.iloc[-1 - TRADING_DAYS] - 1
    out["priced"] = pd.to_datetime(out["priced"])
    for column in COMPARED:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def among_peers(data: Dataset, ticker: str, kin=None, cust=None, moves=None) -> dict:
    """A company among its peers (see relations): `me`, its own figures; `peers` and
    `chain`, the related companies still trading, as relations() orders them, each
    with its figures; `median`, the peers' median of each figure; `left_out`, the
    related companies no longer priced; `sources`, which of the three were at hand."""
    ticker = ticker.upper()
    related = relations(ticker, kin, cust, moves)
    known = figures(data, [ticker, *related["ticker"]])
    latest = data.calendar[-1]
    trading = known["priced"] >= latest - pd.Timedelta(days=STALE_DAYS)
    related = related.assign(trading=related["ticker"].map(trading).fillna(False).astype(bool))

    def table(relation: str) -> pd.DataFrame:
        rows = related[(related["relation"] == relation) & related["trading"]]
        return rows.drop(columns="trading").merge(known.reset_index(), on="ticker",
                                                   how="left")

    peers = table("peer")
    return {"ticker": ticker, "me": known.loc[ticker], "peers": peers, "chain": table("chain"),
            "median": peers[list(COMPARED)].median(numeric_only=True).reindex(list(COMPARED)),
            "left_out": related.loc[~related["trading"], "ticker"].tolist(),
            "sources": {"reads alike": kin is not None, "customers": cust is not None,
                        "moves alike": moves is not None}}


def shown(column: str, value) -> str:
    """A compared figure as the words and the command line show it."""
    if value is None or pd.isna(value):
        return "n/a"
    if column in PERCENTS:
        return f"{value:+.1%}" if column in ("revenue_growth", "return_1y") else f"{value:.1%}"
    if column in ("marketcap", "revenue"):
        return money(value)
    return f"{value:.1f}"


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def standing(found: dict, column: str) -> str | None:
    """Where the company stands on one figure among itself and its peers: "2nd highest
    of 10", or from the bottom when it is in the lower half; None without a value."""
    mine = found["me"][column]
    if pd.isna(mine):
        return None
    others = found["peers"][column].dropna()
    count = len(others) + 1
    above = int((others > mine).sum())
    if above < count / 2:
        return f"{'the highest' if above == 0 else _ordinal(above + 1) + ' highest'} of {count}"
    below = int((others < mine).sum())
    return f"{'the lowest' if below == 0 else _ordinal(below + 1) + ' lowest'} of {count}"


def describe_peers(found: dict) -> list[str]:
    """A company among its peers (as among_peers gives it), in words."""
    sources = found["sources"]
    if not sources["reads alike"] and not sources["moves alike"]:
        return ["Its peers come from the reports that read like its own and the stocks "
                "that move like it, neither of which is worked out here."]
    peers, chain = found["peers"], found["chain"]
    gone = found["left_out"]
    if peers.empty:
        lines = ["No peers found: no report reads much like its own and no stock moves "
                 "much like it."]
    else:
        lines = ["Its peers, by what it is rather than a sector code: " + "; ".join(
            f"{r.ticker} ({r.why})" for r in peers.head(PEERS_SAID).itertuples())
            + (f"; and {len(peers) - PEERS_SAID} more" if len(peers) > PEERS_SAID else "")
            + "."]
    if gone:
        lines.append("Left out as no longer trading: " + ", ".join(gone[:6])
                     + (f" and {len(gone) - 6} more" if len(gone) > 6 else "") + ".")
    if len(peers):
        median, me, against = found["median"], found["me"], []
        for column in SET_AGAINST:
            where = standing(found, column)
            if where is None or pd.isna(median[column]):
                continue
            against.append(f"{COMPARED[column]} {shown(column, me[column])} against "
                           f"{shown(column, median[column])}, {where}")
        if against:
            lines.append(f"Against the median of its {len(peers)} "
                         + ("peer" if len(peers) == 1 else "peers") + ": "
                         + "; ".join(against) + ".")
    if len(chain):
        lines.append("Its customers, suppliers and the companies its reports name most: "
                     + "; ".join(f"{r.ticker} ({r.why})" for r in chain.head(6).itertuples())
                     + (f"; and {len(chain) - 6} more" if len(chain) > 6 else "") + ".")
    if not all(sources.values()):
        missing = [name for name, held in (("the reports that read alike", sources["reads alike"]),
                                           ("the stocks that move alike", sources["moves alike"]),
                                           ("customers and suppliers", sources["customers"]))
                   if not held]
        lines.append("Not worked out here, so not looked at: " + ", ".join(missing) + ".")
    return lines


# ---------------------------------------------------------------- in words


def money(value: float) -> str:
    """$416bn, $1.2bn, $350M, $12K."""
    if value is None or pd.isna(value):
        return "n/a"
    sign, value = ("-" if value < 0 else ""), abs(value)
    for size, unit in ((1e12, "tn"), (1e9, "bn"), (1e6, "M"), (1e3, "K")):
        if value >= size:
            figure = value / size
            return f"{sign}${figure:,.{0 if figure >= 100 else 1}f}{unit}"
    return f"{sign}${value:,.0f}"


def _pct(value: float, signed: bool = False) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value:+.1%}" if signed else f"{value:.1%}"


def describe(data: Dataset, ticker: str) -> list[str]:
    """The company in sentences: who it is, how the stock has done, its latest year
    against the ones before, and how its valuation compares."""
    ticker = ticker.upper()
    who = identity(data, ticker)
    if who is None:
        raise ValueError(f"{ticker} isn't in the lake's tickers")
    parts = [p for p in (who["sector"], who["industry"], who["exchange"], who["location"]) if p]
    lines = [f"{ticker}: {who['name']}" + (f" ({', '.join(parts)})" if parts else "")
             + (", delisted" if who["delisted"] else "") + "."]
    perf = performance(data, ticker)
    if perf:
        line = f"{perf['close']:,.2f} at the close on {perf['date']:%Y-%m-%d}"
        worth = market_value(data, ticker)
        if worth:
            line += f" (market value {money(worth[1])})"
        if "1 year" in perf["returns"]:
            mine, spy = perf["returns"]["1 year"]
            line += f", {_pct(mine, True)} over the year" + (
                f" against {_pct(spy, True)} for {BENCHMARK}" if ticker != BENCHMARK else "")
        line += f"; the year's range {perf['low']:,.2f} to {perf['high']:,.2f}"
        if pd.notna(perf["volatility"]):
            line += f", volatility {perf['volatility']:.0%} a year"
        if pd.notna(perf["beta"]):
            line += f", beta {perf['beta']:.2f}"
        lines.append(line + ".")
    if who["kind"] == "fund":
        return lines
    years = annual(data, ticker)
    if len(years):
        y = years.iloc[0]
        line = (f"In the year to {y['period']:%Y-%m}: revenue {money(y['revenue'])}"
                + (f" ({_pct(y['revenue_growth'], True)})" if pd.notna(y["revenue_growth"])
                   else ""))
        margins = [f"{label} {_pct(y[column])}" for column, label in (
            ("gross_margin", "gross margin"), ("operating_margin", "operating margin"),
            ("fcf_margin", "free cash flow margin"), ("roic", "return on invested capital"))
            if pd.notna(y[column])]
        if margins:
            line += "; " + ", ".join(margins)
        lines.append(line + ".")
        grew = growth_a_year(years)
        if pd.notna(grew):
            oldest = years.loc[years["revenue"].last_valid_index(), "period"]
            lines.append(f"Revenue has {'grown' if grew >= 0 else 'shrunk'} {abs(grew):.1%} "
                         f"a year since the year to {oldest:%Y-%m}.")
        shares = years.loc[years["listed"], "shares"].dropna()
        if len(shares) >= 2 and shares.iloc[-1] > 0:
            change = shares.iloc[0] / shares.iloc[-1] - 1
            lines.append(f"Diluted shares {'up' if change >= 0 else 'down'} "
                         f"{abs(change):.0%} over {len(shares)} years as a listed company.")
    _, summary = valuation(data, ticker)
    told = []
    for r in summary.itertuples():
        if pd.isna(r.now):
            told.append(f"{r.label} not meaningful (losses or negative equity)")
        elif pd.notna(r.own):
            told.append(f"{r.label} {r.now:,.1f}, higher than on {r.own:.0%} of days in its "
                        f"past {YEARS} years (median {r.median:,.1f})"
                        + (f" and than {r.market:.0%} of stocks today" if pd.notna(r.market)
                           else ""))
    if told:
        lines.append("Valuation: " + "; ".join(told) + ".")
    return lines
