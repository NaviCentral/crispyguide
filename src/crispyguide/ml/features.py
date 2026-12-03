"""The factor library: what the models learn from, as known at the close of each date.

Every feature uses prices up to the date and fundamentals filed by it (the same
point-in-time snapshot the stock-factors strategy uses). The label is the return
a monthly rebalance would earn: from the trade after one signal date to the trade
after the next, with a delisted stock held as cash, exactly as the backtester does.
A slower model learns from the return over three such months instead.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..research import flags as red_flags
from ..research.backtest import TRADE_LAG
from ..research.data import (
    BENCHMARK,
    EARNINGS_FRESH_DAYS,
    INSIDER_WINDOW_DAYS,
    Dataset,
    to_returns,
)
from ..research.strategies import MONTH, SECTORS

YEAR = 12 * MONTH
WARMUP = YEAR  # a year of prices before the first date with features
SLOW_MONTHS = 3  # the longer holding period a model can be trained on
FEATURES = {
    # Price
    "mom_12_1": "Return over the past 12 months, skipping the latest month",
    "mom_6_1": "Return over the past 6 months, skipping the latest month",
    "rev_1m": "Return over the latest month (short-term reversal)",
    "high_52w": "Price relative to its 52-week high",
    "vol_3m": "Volatility of daily returns over 3 months, annualised",
    "beta_1y": "Beta to SPY over a year of daily returns",
    "max_1m": "Largest one-day return in the latest month",
    # Size and trading
    "log_mcap": "Log of market capitalisation",
    "log_adv": "Log of average daily dollar volume over 3 months",
    "turnover": "Average daily dollar volume / market capitalisation",
    # Value
    "earnings_yield": "EBIT / enterprise value",
    "book_to_market": "Book equity / market capitalisation",
    "sales_to_price": "Revenue / market capitalisation",
    "fcf_yield": "Free cash flow / market capitalisation",
    "net_earnings_yield": "Net income / market capitalisation",
    # Quality
    "gross_profitability": "Gross profit / total assets",
    "roe": "Net income / book equity",
    "accruals": "(Net income - operating cash flow) / total assets",
    "leverage": "Debt / total assets",
    # Growth
    "revenue_growth": "Revenue growth over the year",
    "asset_growth": "Total asset growth over the year",
    # Insiders: open-market trades in ordinary shares, from Form 4 filings
    "ins_buyers_3m": "Different insiders who bought in the past 3 months",
    "ins_buyers_6m": "Different insiders who bought in the past 6 months",
    "ins_officer_buyers_6m": "Officers and directors among the 6-month buyers",
    "ins_sellers_6m": "Different insiders who sold in the past 6 months",
    "ins_buy_value_6m": "Insider purchases over 6 months / market capitalisation, capped",
    # Filings: the latest annual report against the previous year's
    "fil_report_same": "How closely the whole annual report repeats last year's (similarity "
                       "of word counts)",
    "fil_risk_same": "How closely the risk factors repeat last year's (similarity of word counts)",
    "fil_risk_new": "Share of the risk-factor passages that are new this year, by meaning",
    # Earnings: the latest results announcement, and the quarter it reported
    "ern_reaction": "Return less the market's over the 3 days around the latest results "
                    "announcement",
    "ern_surprise": "Change in quarterly net income from the same quarter a year earlier / "
                    "market capitalisation",
    # Issuance: the change in shares outstanding, with splits taken out
    "iss_shares_1y": "Growth in shares outstanding over a year (issues less buybacks)",
    "iss_shares_3y": "Growth in shares outstanding over three years",
    # Short interest: FINRA's latest published figure (finra.py)
    "shi_ratio": "Shares sold short / shares outstanding",
    "shi_days": "Days to cover: shares sold short / average daily volume",
    "shi_change": "Change in the share sold short over three months",
    # Red flags: what the company disclosed in the past year (research/flags.py)
    "flg_auditor": "Changed its auditor in the past year (8-K item 4.01)",
    "flg_restated": "Said earlier accounts can't be relied on, in the past year (item 4.02)",
    "flg_listing": "Was told it broke a listing rule, or moved its listing, in the past year "
                   "(item 3.01)",
    "flg_private_sale": "Sold shares privately, unregistered, in the past year (item 3.02)",
    "flg_exit": "Announced exit or restructuring costs in the past year (item 2.05)",
    "flg_impaired": "Announced a material impairment in the past year (item 2.06)",
    "flg_debt": "Had a debt come due early in the past year (item 2.04)",
    "flg_warnings": "How many warnings apply: the first four above, and risk factors "
                    "heavily rewritten in the latest annual report",
    # Customers: the large customers the latest annual report names (filings/customers.py)
    "cus_return_1m": "Return over the latest month of the large customers the latest annual "
                     "report names, weighted by their shares of revenue",
    "cus_share": "Share of revenue the large customers named in the latest annual report "
                 "bring in, where the report gives it (0 to 1)",
}
ASSUMED_CUSTOMER_SHARE = 10.0  # percent: a customer named without a share brings in at least this
# Each red-flag feature, and the column of flags.table() it comes from.
FLAG_FEATURES = {
    "flg_auditor": "auditor_change", "flg_restated": "restatement",
    "flg_listing": "listing_notice", "flg_private_sale": "private_sale",
    "flg_exit": "exit_costs", "flg_impaired": "impairment", "flg_debt": "debt_accelerated",
    "flg_warnings": "warnings",
}
# Features that came from one source, so a model can be trained with and without
# them to see what they add (train.py's ablations).
GROUPS = {"insider": tuple(name for name in FEATURES if name.startswith("ins_")),
          "filings": tuple(name for name in FEATURES if name.startswith("fil_")),
          "earnings": tuple(name for name in FEATURES if name.startswith("ern_")),
          "issuance": tuple(name for name in FEATURES if name.startswith("iss_")),
          "flags": tuple(name for name in FEATURES if name.startswith("flg_")),
          "short": tuple(name for name in FEATURES if name.startswith("shi_")),
          "customers": tuple(name for name in FEATURES if name.startswith("cus_"))}
# Groups still on trial: built and tested in every training run, but not given to
# the models that rank stocks until they have shown they help. The insider signals
# are here because, over 219 months, they left XGBoost's ranking skill no better
# (mean IC 0.029 with them, 0.032 without): its universe is larger, liquid
# companies, where insider buying has carried no signal.
# The filings signals (how much a company rewrote its annual report and its risk
# factors): on the full corpus the most rewritten fifth lagged the least by 3-4% a
# year, mostly among companies under $2bn. Alone the signals rank weakly (mean IC
# about 0.01, t 3.5); added to XGBoost over 246 months in December 2026 they left
# its mean IC at 0.032, against 0.034 without them (t -0.7).
# The earnings signals (stocks keep drifting the way they moved on their results) and
# the issuance signals (companies that issue shares lag, those that buy back lead)
# are among the best documented effects. Tested over 309 months in December 2026:
# earnings left XGBoost's mean IC at 0.041, and issuance moved it to 0.043 (t 1.0).
# Issuance is strong alone (IC -0.030, t -4.5), but the other inputs already carry it.
# The red flags (auditor changes, restatements, listing notices, private share sales,
# and three other 8-K items) lowered XGBoost's mean IC from 0.035 to 0.027 over 255
# months (t -1.3): they work as warnings for a person (research/flags.py), not as
# inputs. Short interest, which FINRA's free files cover only from 2018, moved it
# from 0.047 to 0.042 over 106 months (t -0.9): the models already score heavily
# shorted stocks low. Both tested in December 2026.
# The customer signals (a supplier's stock following its large customers' a month
# later, and how much of its revenue a few customers bring in) were added in December
# 2026 and are on trial from the start.
CANDIDATES = ("insider", "filings", "earnings", "issuance", "flags", "short", "customers")


def production() -> list[str]:
    """The features the models are trained on: every one not in a candidate group."""
    on_trial = {name for group in CANDIDATES for name in GROUPS[group]}
    return [name for name in FEATURES if name not in on_trial]
INSIDER_VALUE_CAP = 0.05  # reported values include typing errors worth billions
INFO = ("name", "sector", "price", "marketcap")  # carried alongside, not learned from


@dataclass(frozen=True)
class Universe:
    """Which stocks are ranked: the stock-factors strategy's default universe."""

    min_price: float = 5.0  # USD
    min_mcap: float = 300.0  # USD millions
    min_adv: float = 2.0  # USD millions a day
    exclude_sectors: tuple[str, ...] = ("Financial Services", "Real Estate")

    def as_dict(self) -> dict:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}


def _ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return (numerator / denominator).where(denominator > 0)


def build(data: Dataset, dates, universe: Universe = Universe()) -> pd.DataFrame:
    """One row per eligible stock per date: date, ticker, INFO columns and FEATURES."""
    prices = data.stock_prices_filled()
    returns = prices.pct_change(fill_method=None)
    market = data.fund_prices([BENCHMARK])[BENCHMARK].pct_change(fill_method=None)
    usable = [d for d in dates if data.calendar.get_loc(d) >= WARMUP]
    snapshot = data.stock_snapshot(usable)
    insiders = dict(iter(data.insider_activity(usable).groupby("date")))
    reports = dict(iter(data.filing_changes(usable).groupby("date")))
    reactions = dict(iter(data.earnings_reactions(usable).groupby("date")))
    announced_from = data.earnings_coverage()
    if announced_from is not None:  # a full window after the record begins
        first = min(data.calendar.get_loc(announced_from) + EARNINGS_FRESH_DAYS,
                    len(data.calendar) - 1)
        announced_from = data.calendar[first]
    quarters = dict(iter(data.quarterly_earnings(usable).groupby("date")))
    # Red flags are known from a year after 8-K items are on record; before that a
    # stock without one is missing, not clean.
    shorts = data.short_interest(usable)
    shorts = dict(iter(shorts.groupby("date"))) if len(shorts) else {}
    flagged = red_flags.table(data, usable)
    flagged = dict(iter(flagged.groupby("date"))) if len(flagged) else {}
    flags_from = red_flags.coverage(data)
    customer_lists = data.customer_links(usable)
    customer_lists = (dict(iter(customer_lists.groupby("date"))) if len(customer_lists)
                      else {})
    # Shares outstanding now, a year ago and three years ago, for every date at once.
    back = {d: [data.calendar[i - n] if i >= n else None for n in (YEAR, 3 * YEAR)]
            for d in usable for i in [data.calendar.get_loc(d)]}
    wanted_days = {d for d in usable} | {b for pair in back.values() for b in pair if b is not None}
    counts = data.share_counts(sorted(wanted_days))
    shares = dict(iter(counts.set_index("ticker").groupby("date")["shares"])) if len(counts) else {}
    # Insider activity is known from a full window after the first filing on record;
    # before that it is missing, not zero.
    covered = data.insider_coverage()
    if covered is not None:
        covered += pd.Timedelta(days=INSIDER_WINDOW_DAYS)
    frames = []
    for date, s in snapshot.groupby("date"):
        i = data.calendar.get_loc(date)
        s = s.set_index("ticker")
        s = s[
            (s["price"] >= universe.min_price)
            & (s["marketcap"] >= universe.min_mcap)
            & (s["adv"] >= universe.min_adv * 1e6)
            & (s["adv_days"] >= 50)
            & s["sector"].notna()
            & ~s["sector"].isin(universe.exclude_sectors)
        ]
        tickers = s.index
        year = prices.iloc[i - YEAR + 1 : i + 1].reindex(columns=tickers)
        now, month_ago = year.iloc[-1], year.iloc[-1 - MONTH]
        daily = returns.iloc[i - YEAR + 1 : i + 1].reindex(columns=tickers)
        spy = market.iloc[i - YEAR + 1 : i + 1]
        recent = daily.iloc[-3 * MONTH :]

        f = pd.DataFrame(index=tickers)
        f["mom_12_1"] = month_ago / prices.iloc[i - YEAR].reindex(tickers) - 1
        f["mom_6_1"] = month_ago / year.iloc[-1 - 6 * MONTH] - 1
        f["rev_1m"] = now / month_ago - 1
        f["high_52w"] = now / year.max() - 1
        f["vol_3m"] = (recent.std() * math.sqrt(252)).where(recent.count() >= 50)
        moved = daily.sub(daily.mean()).mul(spy - spy.mean(), axis=0)
        f["beta_1y"] = (moved.sum() / (daily.count() - 1) / spy.var()).where(daily.count() >= 200)
        f["max_1m"] = daily.iloc[-MONTH:].max()

        mcap = s["marketcap"] * 1e6
        ev = mcap + s["debt"].fillna(0) - s["cashneq"].fillna(0)
        f["log_mcap"] = np.log(mcap)
        f["log_adv"] = np.log(s["adv"])
        f["turnover"] = s["adv"] / mcap
        f["earnings_yield"] = _ratio(s["ebit"], ev)
        f["book_to_market"] = s["equity"] / mcap
        f["sales_to_price"] = s["revenue"] / mcap
        f["fcf_yield"] = s["fcf"] / mcap
        f["net_earnings_yield"] = s["netinc"] / mcap
        f["gross_profitability"] = _ratio(s["gp"], s["assets"])
        f["roe"] = _ratio(s["netinc"], s["equity"])
        f["accruals"] = _ratio(s["netinc"] - s["ncfo"], s["assets"])
        f["leverage"] = _ratio(s["debt"], s["assets"])
        f["revenue_growth"] = _ratio(s["revenue"], s["revenue_prior"]) - 1
        f["asset_growth"] = _ratio(s["assets"], s["assets_prior"]) - 1

        if covered is not None and date >= covered:
            wanted = ["buyers_3m", "buyers_6m", "officer_buyers_6m", "sellers_6m",
                      "buy_value_6m"]
            active = insiders.get(date)
            active = (active.set_index("ticker")[wanted] if active is not None
                      else pd.DataFrame(columns=wanted))
            active = active.reindex(tickers).fillna(0.0)  # no filings: none traded
            f["ins_buyers_3m"] = active["buyers_3m"]
            f["ins_buyers_6m"] = active["buyers_6m"]
            f["ins_officer_buyers_6m"] = active["officer_buyers_6m"]
            f["ins_sellers_6m"] = active["sellers_6m"]
            f["ins_buy_value_6m"] = (active["buy_value_6m"] / mcap).clip(upper=INSIDER_VALUE_CAP)
        else:
            for name in GROUPS["insider"]:
                f[name] = np.nan

        # The latest annual report against the year before. No report measured
        # (none filed in the past year, or none before it to compare) is missing.
        report = reports.get(date)
        report = (report.set_index("ticker") if report is not None
                  else pd.DataFrame(columns=["sim_cosine", "risk_cosine", "risk_new_share"]))
        f["fil_report_same"] = report["sim_cosine"].reindex(tickers)
        f["fil_risk_same"] = report["risk_cosine"].reindex(tickers)
        f["fil_risk_new"] = report["risk_new_share"].reindex(tickers)

        # Earnings. Before announcements are on record a missing reaction says
        # nothing; after, it means no announcement in the past three months.
        moved = reactions.get(date)
        if announced_from is not None and date >= announced_from and moved is not None:
            f["ern_reaction"] = moved.set_index("ticker")["reaction"].reindex(tickers)
        else:
            f["ern_reaction"] = np.nan
        quarter = quarters.get(date)
        if quarter is not None:
            quarter = quarter.set_index("ticker").reindex(tickers)
            f["ern_surprise"] = (quarter["earned"] - quarter["earned_prior"]) / mcap
        else:
            f["ern_surprise"] = np.nan

        if flags_from is not None and date >= flags_from:
            marks = flagged.get(date)
            marks = (marks.set_index("ticker") if marks is not None
                     else pd.DataFrame(columns=list(FLAG_FEATURES.values())))
            for name, column in FLAG_FEATURES.items():
                f[name] = marks[column].reindex(tickers).fillna(0).astype(float)
        else:
            for name in FLAG_FEATURES:
                f[name] = np.nan

        # Short interest, where a figure was public and fresh; a stock FINRA
        # doesn't list is missing.
        short = shorts.get(date)
        short = (short.set_index("ticker") if short is not None
                 else pd.DataFrame(columns=["ratio", "days_to_cover", "ratio_change"]))
        f["shi_ratio"] = short["ratio"].reindex(tickers)
        f["shi_days"] = short["days_to_cover"].reindex(tickers)
        f["shi_change"] = short["ratio_change"].reindex(tickers)

        # Customers: missing where the latest report names none the models could rank.
        links = customer_lists.get(date)
        if links is not None:
            moved = prices.iloc[i] / prices.iloc[i - MONTH] - 1  # every stock's latest month
            weight = links["share"].fillna(ASSUMED_CUSTOMER_SHARE)
            gained = links["customer"].map(moved)
            priced = gained.notna()
            by = links.loc[priced, "ticker"]
            f["cus_return_1m"] = ((gained[priced] * weight[priced]).groupby(by).sum()
                                  / weight[priced].groupby(by).sum()).reindex(tickers)
            f["cus_share"] = (links.groupby("ticker")["share"].sum(min_count=1) / 100) \
                .clip(upper=1.0).reindex(tickers)
        else:
            f["cus_return_1m"] = f["cus_share"] = np.nan

        # Issuance: log growth in shares outstanding, splits taken out.
        held = shares.get(date)
        for name, earlier in zip(("iss_shares_1y", "iss_shares_3y"), back[date]):
            before = shares.get(earlier) if earlier is not None else None
            if held is None or before is None:
                f[name] = np.nan
                continue
            f[name] = np.log(held.reindex(tickers) / before.reindex(tickers))

        f = f[f["mom_12_1"].notna()]  # a year of history, as stock-factors requires
        frames.append(pd.concat([s.loc[f.index, list(INFO)], f], axis=1)
                      .assign(date=date).rename_axis("ticker").reset_index())
    if not frames:
        return pd.DataFrame(columns=["date", "ticker", *INFO, *FEATURES])
    out = pd.concat(frames, ignore_index=True)[["date", "ticker", *INFO, *FEATURES]]
    out[list(FEATURES)] = out[list(FEATURES)].astype(float).replace([np.inf, -np.inf], np.nan)
    return out


def matrix(frame: pd.DataFrame, sector: bool = False, names=None) -> pd.DataFrame:
    """Model inputs: each feature as its percentile rank among that date's stocks,
    centred on zero, so a model learns from relative standing rather than levels
    that drift over time. Missing stays missing. With `sector`, also the sector
    as a category. `names` picks the features (default: the ones the models
    use, production()): a model trained before a feature existed is still given
    just the ones it knows."""
    x = frame.groupby("date")[list(names or production())].rank(pct=True) - 0.5
    if sector:
        x["sector"] = pd.Categorical(frame["sector"], categories=SECTORS)
    return x


def label(months: int = 1) -> str:
    """The column holding the return over the next `months` holding periods."""
    return "forward_return" if months == 1 else f"forward_return_{months}m"


def target(frame: pd.DataFrame, months: int = 1) -> pd.Series:
    """What the models predict: the forward return's percentile rank that month, centred."""
    return frame.groupby("date")[label(months)].rank(pct=True) - 0.5


def forward_returns(data: Dataset, dates, months: int = 1) -> tuple[pd.DataFrame, dict]:
    """Each stock's return over the holding period that follows each signal date,
    or over the next `months` of them.

    Returns a long frame (date, ticker, forward_return) and, for each date, the
    day the label is complete: a model may only learn from it on or after that day.
    The last `months` dates have no period that long after them, so no label.
    """
    calendar = data.calendar
    growth = (1 + to_returns(data.stock_prices())).cumprod()
    dates = sorted(pd.Timestamp(d) for d in dates)
    frames, known_on = [], {}
    for date, following in zip(dates, dates[months:]):
        start = calendar.get_loc(date) + TRADE_LAG
        end = calendar.get_loc(following) + TRADE_LAG
        if end >= len(calendar):
            continue
        r = growth.iloc[end] / growth.iloc[start] - 1
        frames.append(pd.DataFrame({"date": date, "ticker": r.index, "forward_return": r.values}))
        known_on[date] = calendar[end]
    if not frames:
        return pd.DataFrame(columns=["date", "ticker", "forward_return"]), known_on
    return pd.concat(frames, ignore_index=True), known_on
