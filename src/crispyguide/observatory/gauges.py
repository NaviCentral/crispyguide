"""Gauges: one reading a month of something about the market, set against its own history.

Most are totals over the stocks the models rank, from the study panel: how many
are rising, how many insiders are buying, how much is sold short, how many
companies have disclosed a warning. A few are about what has been paying (the
best fifth of stocks on a style, less the worst), and a few come from the wider
economy. Many are also worked out sector by sector.

A gauge's reading means little alone. Each is placed in its own history (higher
than what share of earlier months?), and for an unusual one the months when it
last read as it does now are found, with what the average stock did next. Those
months come in runs, so they are counted as separate episodes: three episodes
are three examples, however many months they lasted.

Built from the panel and kept beside it in <data dir>/observatory/.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..research.data import BENCHMARK, Dataset
from . import measures

log = logging.getLogger(__name__)

BUILD = 1  # raise when a gauge is worked out differently under the same name
MIN_STOCKS = 20  # stocks with a value for a gauge's month to count
MIN_INSIDERS = 20  # insiders trading, for the share of them buying to mean anything
MIN_HISTORY = 60  # months of history before a reading can be called unusual
UNUSUAL = 0.05  # the top or bottom twentieth of its own history
STALE_MONTHS = 2  # a gauge with nothing newer than this is left out of "unusual now"
EPISODE_GAP = 6  # months between two readings for them to be separate episodes
FEW_MONTHS = 12  # fewer months at or beyond today's reading: use the outer twentieth
COMOVEMENT_DAYS = 63
AHEAD = (3, 12)  # months of return after a reading
STYLES = {  # style: (measure, +1 when a high value is the side that is held)
    "momentum": ("mom_12_1", 1), "value": ("earnings_yield", 1),
    "quality": ("gross_profitability", 1), "small": ("log_mcap", -1),
    "calm": ("vol_3m", -1), "model": ("model_score", 1),
}


@dataclass(frozen=True)
class Gauge:
    name: str
    title: str
    meaning: str
    group: str
    unit: str = "share"  # share: a fraction, shown in percent. points: already in percent
    sectors: bool = False  # also worked out sector by sector


def _g(name, title, meaning, group, unit="share", sectors=False) -> Gauge:
    return Gauge(name, title, meaning, group, unit, sectors)


PRICES, STYLE, VALUE, RESULTS = "Prices", "What has been paying", "Valuation", "Results"
INSIDERS, SHORT, ISSUANCE = "Insiders", "Short interest", "Share issuance"
WARNINGS, ECONOMY = "Warnings", "Economy and rates"
GAUGES = (
    _g("up_1m", "Rose last month", "Share of stocks that rose over the latest month", PRICES,
       sectors=True),
    _g("up_12m", "Up over the year", "Share of stocks higher than a year ago", PRICES,
       sectors=True),
    _g("near_high", "Near a 52-week high", "Share of stocks within 10% of their 52-week high",
       PRICES, sectors=True),
    _g("far_from_high", "Far below their high",
       "Share of stocks more than 30% below their 52-week high", PRICES, sectors=True),
    _g("dispersion", "How differently stocks moved",
       "Spread (standard deviation) of stocks' returns over the latest month", PRICES),
    _g("comovement", "How alike stocks moved",
       "Average correlation between pairs of stocks' daily returns over three months: high "
       "when everything moves together", PRICES, unit="number"),
    _g("volatility", "Stock volatility",
       "The typical stock's volatility over three months, a year", PRICES, sectors=True),
    *(_g(f"paid_{style}_{months}m", f"{label}, past {months} months",
         f"Return of the {held} less that of the {other}, over the past {months} months",
         STYLE)
      for style, label, held, other in (
          ("momentum", "Winners", "past year's best fifth of stocks", "worst fifth"),
          ("value", "Cheap stocks", "cheapest fifth of stocks (earnings yield)",
           "dearest fifth"),
          ("quality", "Profitable companies", "most profitable fifth (gross profit to assets)",
           "least profitable"),
          ("small", "Small companies", "smallest fifth of stocks", "largest fifth"),
          ("calm", "Calm stocks", "least volatile fifth of stocks", "most volatile fifth"),
          ("model", "The model's ranking", "fifth the model ranked best", "fifth it ranked "
                                                                          "worst"))
      for months in (3, 12)),
    _g("earnings_yield", "Earnings yield", "The typical stock's operating profit over its "
       "enterprise value: higher is cheaper", VALUE, sectors=True),
    _g("value_spread", "Gap between cheap and dear",
       "Earnings yield of the stock a fifth from the cheapest, less that of the stock a "
       "fifth from the dearest", VALUE, sectors=True),
    _g("loss_makers", "Loss-making companies", "Share of companies with a net loss over the "
       "past year", VALUE, sectors=True),
    _g("revenue_growth", "Revenue growth", "The typical company's revenue growth over a year",
       RESULTS, sectors=True),
    _g("earnings_up", "Earnings up on a year ago",
       "Share of companies whose latest quarter's net income rose on a year earlier", RESULTS,
       sectors=True),
    _g("leverage", "Debt to assets", "The typical company's debt over its assets", RESULTS,
       sectors=True),
    _g("insider_buying", "Companies with insider buying",
       "Share of companies where an insider bought on the market in the past 6 months",
       INSIDERS, sectors=True),
    _g("insider_selling", "Companies with insider selling",
       "Share of companies where an insider sold in the past 6 months", INSIDERS,
       sectors=True),
    _g("insider_buy_share", "Buyers among insiders trading",
       "Of the insiders who traded in the past 6 months, the share who bought", INSIDERS,
       sectors=True),
    _g("short_median", "Short interest, typical stock",
       "The typical stock's shares sold short over its shares outstanding", SHORT,
       sectors=True),
    _g("short_total", "Short interest, by value",
       "Value of shares sold short over the value of all ranked stocks", SHORT, sectors=True),
    _g("short_heavy", "Heavily shorted stocks",
       "Share of stocks with more than 10% of their shares sold short", SHORT, sectors=True),
    _g("issuance_total", "Net share issuance",
       "Growth in share counts over a year, weighted by company value: below zero, "
       "companies are buying back more than they issue", ISSUANCE, sectors=True),
    _g("issuers", "Companies issuing shares",
       "Share of companies whose share count grew more than 5% in a year", ISSUANCE,
       sectors=True),
    _g("buybacks", "Companies buying back",
       "Share of companies whose share count fell more than 2% in a year", ISSUANCE,
       sectors=True),
    _g("warned", "Companies with a warning",
       "Share of companies with at least one warning in force (auditor change, restatement, "
       "listing notice, private share sale, risk factors rewritten)", WARNINGS, sectors=True),
    _g("warned_twice", "Companies with two or more", "Share with two or more warnings in "
       "force", WARNINGS, sectors=True),
    _g("auditor_changes", "Auditor changes", "Share of companies that changed auditor in the "
       "past year", WARNINGS, sectors=True),
    _g("restatements", "Restatements",
       "Share that said earlier accounts can't be relied on, in the past year", WARNINGS),
    _g("listing_notices", "Listing notices",
       "Share told they broke a listing rule, or that moved their listing, in the past year",
       WARNINGS),
    _g("private_sales", "Private share sales",
       "Share that sold unregistered shares privately in the past year", WARNINGS,
       sectors=True),
    _g("impairments", "Impairments", "Share that announced a material impairment in the past "
       "year", WARNINGS, sectors=True),
    _g("exit_costs", "Restructurings",
       "Share that announced exit or restructuring costs in the past year", WARNINGS,
       sectors=True),
    _g("risk_new", "New risk text",
       "The typical annual report's share of risk-factor passages that are new this year",
       WARNINGS, sectors=True),
    _g("spy_trend", "S&P 500 against its trend",
       "SPY's price over its average of the past ten months, less 1", ECONOMY),
    _g("spy_12m", "S&P 500 over the year", "SPY's return over the past 12 months", ECONOMY),
    _g("vix", "VIX", "The S&P 500's expected volatility, from option prices", ECONOMY,
       unit="points"),
    _g("yield_10y", "10-year Treasury yield", "Percent a year", ECONOMY, unit="points"),
    _g("curve", "Yield curve", "10-year Treasury yield less the 3-month: below zero, the "
       "curve is inverted", ECONOMY, unit="points"),
    _g("fed_funds", "Federal funds rate", "Percent a year", ECONOMY, unit="points"),
    _g("inflation_expected", "Expected inflation",
       "Inflation expected over the next 10 years, from Treasury prices", ECONOMY,
       unit="points"),
    _g("inflation", "Inflation", "Consumer prices against a year earlier, as last published",
       ECONOMY),
    _g("credit_spread", "Credit spread",
       "Baa corporate bond yield over the 10-year Treasury: wide when lenders fear defaults",
       ECONOMY, unit="points"),
    _g("credit_stress", "Credit spread above its low",
       "The credit spread's monthly average less its lowest of the past year", ECONOMY,
       unit="points"),
    _g("unemployment", "Unemployment rate", "As last published", ECONOMY, unit="points"),
    _g("jobless_rise", "Unemployment above its low",
       "The unemployment rate's 3-month average less its lowest of the year before: 0.5 "
       "or more has come early in every recession since 1970", ECONOMY, unit="points"),
    _g("claims", "New unemployment claims", "In the latest week published", ECONOMY,
       unit="number"),
    _g("production", "Industrial production", "Against a year earlier, as last published",
       ECONOMY),
)
BY_NAME = {g.name: g for g in GAUGES}
GROUPS = tuple(dict.fromkeys(g.group for g in GAUGES))
# Gauges that are the average, the middle or a spread of one measure.
MEANS = {"auditor_changes": "flg_auditor", "restatements": "flg_restated",
         "listing_notices": "flg_listing", "private_sales": "flg_private_sale",
         "impairments": "flg_impaired", "exit_costs": "flg_exit"}
MEDIANS = {"volatility": "vol_3m", "earnings_yield": "earnings_yield",
           "revenue_growth": "revenue_growth", "leverage": "leverage",
           "short_median": "shi_ratio", "risk_new": "fil_risk_new"}
MACRO = {"vix": "VIXCLS", "credit_spread": "BAA10Y", "fed_funds": "DFF",
         "inflation_expected": "T10YIE", "unemployment": "UNRATE", "claims": "ICSA"}
YEARLY = {"inflation": "CPIAUCSL", "production": "INDPRO"}
NEEDS = ("rev_1m", "mom_12_1", "high_52w", "vol_3m", "earnings_yield", "net_earnings_yield",
         "revenue_growth", "ern_surprise", "leverage", "ins_buyers_6m", "ins_sellers_6m",
         "shi_ratio", "iss_shares_1y", "flg_warnings", "fil_risk_new", "gross_profitability",
         "log_mcap", "model_score", "marketcap", "sector", *MEANS.values())


def show(gauge: Gauge, value) -> str:
    """A reading as a person would write it."""
    if value is None or value != value:
        return "n/a"
    if gauge.unit == "share":
        return f"{value:.1%}"
    if gauge.unit == "points":
        return f"{value:.2f}"
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.2f}"


# ---------------------------------------------------------------- building


def _derived(frame: pd.DataFrame) -> pd.DataFrame:
    """The panel's rows with a column per gauge that is a share of stocks: 1 or 0, and
    missing where the measure behind it is."""
    def share(condition: pd.Series, of: pd.Series) -> pd.Series:
        return condition.astype(float).where(of.notna())

    f = frame
    d = pd.DataFrame({"date": f["date"], "sector": f["sector"]})
    d["up_1m"] = share(f["rev_1m"] > 0, f["rev_1m"])
    year = (1 + f["mom_12_1"]) * (1 + f["rev_1m"]) - 1
    d["up_12m"] = share(year > 0, year)
    d["near_high"] = share(f["high_52w"] > -0.10, f["high_52w"])
    d["far_from_high"] = share(f["high_52w"] < -0.30, f["high_52w"])
    d["loss_makers"] = share(f["net_earnings_yield"] < 0, f["net_earnings_yield"])
    d["earnings_up"] = share(f["ern_surprise"] > 0, f["ern_surprise"])
    d["insider_buying"] = share(f["ins_buyers_6m"] > 0, f["ins_buyers_6m"])
    d["insider_selling"] = share(f["ins_sellers_6m"] > 0, f["ins_sellers_6m"])
    d["short_heavy"] = share(f["shi_ratio"] > 0.10, f["shi_ratio"])
    d["issuers"] = share(f["iss_shares_1y"] > math.log(1.05), f["iss_shares_1y"])
    d["buybacks"] = share(f["iss_shares_1y"] < math.log(0.98), f["iss_shares_1y"])
    d["warned"] = share(f["flg_warnings"] >= 1, f["flg_warnings"])
    d["warned_twice"] = share(f["flg_warnings"] >= 2, f["flg_warnings"])
    for name, measure in MEANS.items():
        d[name] = f[measure]
    for name, measure in MEDIANS.items():
        d[f"_{name}"] = f[measure]
    d["_rev_1m"] = f["rev_1m"]
    # For the gauges weighted by company value.
    cap = f["marketcap"]
    d["_short_value"] = f["shi_ratio"] * cap
    d["_short_cap"] = cap.where(f["shi_ratio"].notna())
    d["_issued_value"] = np.expm1(f["iss_shares_1y"]) * cap
    d["_issued_cap"] = cap.where(f["iss_shares_1y"].notna())
    d["_buyers"], d["_sellers"] = f["ins_buyers_6m"], f["ins_sellers_6m"]
    return d


def _totals(d: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Each gauge over the stocks of each group (a month, or a month and sector)."""
    grouped = d.groupby(keys, observed=True)
    shares = [c for c in d.columns if not c.startswith("_") and c not in ("date", "sector")]
    enough = grouped[shares].count() >= MIN_STOCKS
    out = grouped[shares].mean().where(enough)
    middles = [f"_{name}" for name in MEDIANS]
    enough = grouped[middles].count() >= MIN_STOCKS
    middle = grouped[middles].median().where(enough)
    out[list(MEDIANS)] = middle.to_numpy()
    wide = grouped["_earnings_yield"].count() >= MIN_STOCKS
    spread = (grouped["_earnings_yield"].quantile(0.8)
              - grouped["_earnings_yield"].quantile(0.2))
    out["value_spread"] = spread.where(wide)
    out["dispersion"] = grouped["_rev_1m"].std().where(grouped["_rev_1m"].count() >= MIN_STOCKS)
    sums = grouped[["_short_value", "_short_cap", "_issued_value", "_issued_cap", "_buyers",
                    "_sellers"]].sum(min_count=1)
    counted = grouped[["_short_value", "_issued_value"]].count() >= MIN_STOCKS
    out["short_total"] = (sums["_short_value"] / sums["_short_cap"]).where(
        counted["_short_value"])
    out["issuance_total"] = (sums["_issued_value"] / sums["_issued_cap"]).where(
        counted["_issued_value"])
    trading = sums["_buyers"] + sums["_sellers"]
    out["insider_buy_share"] = (sums["_buyers"] / trading).where(trading >= MIN_INSIDERS)
    return out


def _paid(frame: pd.DataFrame) -> pd.DataFrame:
    """What each style paid over the past 3 and 12 months, at each date: the sum of the
    monthly returns of its best fifth less its worst, for the months whose returns were
    in by then."""
    by_date = frame.groupby("date")
    out = {}
    for style, (measure, sign) in STYLES.items():
        rank = by_date[measure].rank(pct=True)
        known = rank.notna() & frame["forward_return"].notna()
        best = frame["forward_return"].where(known & ((rank > 0.8) if sign > 0 else (rank <= 0.2)))
        worst = frame["forward_return"].where(known & ((rank <= 0.2) if sign > 0
                                                        else (rank > 0.8)))
        enough = (best.groupby(frame["date"]).count() >= MIN_STOCKS // 2) & (
            worst.groupby(frame["date"]).count() >= MIN_STOCKS // 2)
        gap = (best.groupby(frame["date"]).mean() - worst.groupby(frame["date"]).mean())
        gap = gap.where(enough)
        # A month's return is in by the next month end; the latest close is partway
        # through a month, so it shows what was known at the last month end.
        known_by = gap.shift(1)
        for months in (3, 12):
            paid = known_by.rolling(months, min_periods=months).sum()
            out[f"paid_{style}_{months}m"] = paid.ffill(limit=1)
    return pd.DataFrame(out)


def _comovement(data: Dataset, members: dict) -> pd.Series:
    """The average correlation between pairs of ranked stocks' daily returns over the
    three months to each date, from the variance of their summed standardised returns."""
    returns = data.stock_prices_filled().pct_change(fill_method=None)
    out = {}
    for date, tickers in members.items():
        i = data.calendar.get_loc(date)
        if i + 1 < COMOVEMENT_DAYS:
            continue
        block = returns.iloc[i + 1 - COMOVEMENT_DAYS : i + 1].reindex(columns=tickers)
        block = block.dropna(axis=1)
        spread = block.std()
        block = block.loc[:, spread > 0]
        n = block.shape[1]
        if n < MIN_STOCKS:
            continue
        standard = (block - block.mean()) / block.std()
        out[date] = float((standard.sum(axis=1).var() - n) / (n * (n - 1)))
    return pd.Series(out, dtype=float)


def _economy(data: Dataset, dates: pd.DatetimeIndex) -> pd.DataFrame:
    out = {}
    spy = data.fund_prices([BENCHMARK])[BENCHMARK]
    out["spy_trend"] = spy / spy.rolling(210, min_periods=180).mean() - 1
    out["spy_12m"] = spy / spy.shift(252) - 1
    rates = data.rates()
    if rates is not None:
        out["yield_10y"] = rates["yield_10y"]
        out["curve"] = rates["yield_10y"] - rates["yield_3m"]
    if "macro" in data.version:
        held = set(data.query("SELECT DISTINCT series FROM macro")["series"])
        for name, series in MACRO.items():
            if series in held:
                out[name] = data.macro(series)
        for name, series in YEARLY.items():
            if series in held:
                level = data.macro(series)
                out[name] = level / level.shift(252) - 1
        if "BAA10Y" in held:
            out["credit_stress"] = data.credit_stress()
        if "UNRATE" in held:
            out["jobless_rise"] = data.jobless_rise()
    return pd.DataFrame(out).reindex(dates)


def build(data: Dataset, panel: measures.Panel) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every gauge at every panel date: for the market (indexed by date) and sector by
    sector (by date and sector). Each also carries what the average stock did over the
    3 and 12 months that followed (a sector's, less the market's)."""
    columns = [n for n in NEEDS if n in panel.names]
    frame = panel.frame(["date", "ticker", "forward_return", *columns,
                         *(measures.returns_columns()[m] for m in AHEAD)])
    for name in NEEDS:  # a lake without a table: the gauges from it stay empty
        if name not in frame:
            frame[name] = np.nan
    dates = panel.dates
    d = _derived(frame)
    market = _totals(d, ["date"]).reindex(dates)
    market = market.join(_paid(frame).reindex(dates))
    members = {date: rows["ticker"].to_numpy() for date, rows in frame.groupby("date")}
    market["comovement"] = _comovement(data, members).reindex(dates)
    market = market.join(_economy(data, dates))
    sectors = _totals(d, ["date", "sector"])
    ahead = {m: measures.returns_columns()[m] for m in AHEAD}
    for months, column in ahead.items():
        everything = frame.groupby("date")[column].mean()
        market[f"ahead_{months}m"] = everything.reindex(dates)
        own = frame.groupby(["date", "sector"], observed=True)[column].mean()
        sectors[f"ahead_{months}m"] = own - everything.reindex(
            own.index.get_level_values("date")).to_numpy()
    names = [g.name for g in GAUGES]
    market = market.reindex(columns=[*names, *(f"ahead_{m}m" for m in AHEAD)])
    kept = [g.name for g in GAUGES if g.sectors]
    sectors = sectors.reindex(columns=[*kept, *(f"ahead_{m}m" for m in AHEAD)])
    return market.rename_axis("date"), sectors


# ---------------------------------------------------------------- on disk


@dataclass
class Gauges:
    market: pd.DataFrame  # by date: a column per gauge, and ahead_3m, ahead_12m
    sectors: pd.DataFrame  # by date and sector: the gauges worked out by sector
    through: pd.Timestamp  # the latest close


def _stamp(data: Dataset) -> dict:
    return {"panel": measures.stamp(data), "gauges": [g.name for g in GAUGES], "build": BUILD}


def refresh(data: Dataset, data_dir: Path, force: bool = False) -> bool:
    """Rebuild the gauges on disk if the panel or the list of gauges changed."""
    folder = measures.folder(data_dir)
    meta = folder / "gauges.json"
    rebuilt = measures.refresh(data, data_dir)
    if not force and not rebuilt and meta.exists() and (folder / "gauges.parquet").exists():
        try:
            if json.loads(meta.read_text()).get("stamp") == _stamp(data):
                return False
        except (OSError, ValueError):
            pass
    market, sectors = build(data, measures.panel(data, data_dir))
    for name, table in (("gauges", market.reset_index()),
                        ("sector_gauges", sectors.reset_index())):
        tmp = folder / f"{name}.{os.getpid()}.tmp"
        table.to_parquet(tmp, index=False)
        os.replace(tmp, folder / f"{name}.parquet")
    meta.write_text(json.dumps({"stamp": _stamp(data)}, indent=1))
    log.info("observatory gauges rebuilt: %s gauges over %s months", market.shape[1] - len(AHEAD),
             len(market))
    return True


def ready(data: Dataset, data_dir: Path) -> bool:
    """Whether the gauges on disk are current, so that loading them builds nothing."""
    folder = measures.folder(data_dir)
    try:
        held = json.loads((folder / "gauges.json").read_text())
    except (OSError, ValueError):
        return False
    return (held.get("stamp") == _stamp(data) and (folder / "gauges.parquet").exists()
            and measures.ready(data, data_dir) is not None)


def load(data: Dataset, data_dir: Path) -> Gauges:
    """The gauges for the lake as it stands, built first if the copy on disk is stale."""
    refresh(data, data_dir)
    folder = measures.folder(data_dir)
    market = pd.read_parquet(folder / "gauges.parquet")
    market["date"] = pd.to_datetime(market["date"]).dt.as_unit("ns")
    sectors = pd.read_parquet(folder / "sector_gauges.parquet")
    sectors["date"] = pd.to_datetime(sectors["date"]).dt.as_unit("ns")
    return Gauges(market.set_index("date"), sectors.set_index(["date", "sector"]),
                  data.calendar[-1])


def run(settings) -> None:
    """The scheduler's step: the panel and the gauges, ready before anyone looks."""
    refresh(Dataset(settings.lake, memoize=True), settings.data_dir)


# ---------------------------------------------------------------- reading them


def standing(series: pd.Series) -> dict | None:
    """Where a gauge's latest reading stands in its own history."""
    s = series.dropna()
    if len(s) < 2:
        return None
    latest, when, before = float(s.iloc[-1]), s.index[-1], s.iloc[:-1]

    def back(months: int):
        earlier = s[s.index <= when - pd.DateOffset(months=months)]
        return float(earlier.iloc[-1]) if len(earlier) else None

    return {"latest": latest, "date": when, "months": len(s), "since": s.index[0],
            # Months below it, and half of those level with it: a reading that never
            # changes sits in the middle, not at the top.
            "percentile": float((before < latest).mean() + (before == latest).mean() / 2),
            "median": float(before.median()),
            "low": float(before.min()), "high": float(before.max()),
            "ago_3m": back(3), "ago_12m": back(12)}


def _row(gauge: Gauge, series: pd.Series, through: pd.Timestamp) -> dict | None:
    stand = standing(series)
    if stand is None:
        return None
    stale = stand["date"] < through - pd.DateOffset(months=STALE_MONTHS)
    far = abs(stand["percentile"] - 0.5) * 2
    unusual = (not stale and stand["months"] >= MIN_HISTORY
               and (stand["percentile"] >= 1 - UNUSUAL or stand["percentile"] <= UNUSUAL))
    return {"gauge": gauge.name, "title": gauge.title, "group": gauge.group, **stand,
            "far": far, "unusual": unusual, "stale": stale, "meaning": gauge.meaning}


COLUMNS = ["gauge", "title", "group", "latest", "date", "months", "since", "percentile",
           "median", "low", "high", "ago_3m", "ago_12m", "far", "unusual", "stale", "meaning"]


def table(gauges: Gauges) -> pd.DataFrame:
    """One row per gauge with a reading: the latest, and where it stands."""
    rows = [_row(g, gauges.market[g.name], gauges.through) for g in GAUGES]
    return pd.DataFrame([r for r in rows if r], columns=COLUMNS)


def sector_table(gauges: Gauges) -> pd.DataFrame:
    """The same for every sector and every gauge worked out by sector: each reading
    against that sector's own history."""
    rows = []
    for sector in sorted(gauges.sectors.index.get_level_values("sector").unique()):
        part = gauges.sectors.xs(sector, level="sector")
        for g in GAUGES:
            if g.sectors and g.name in part:
                row = _row(g, part[g.name], gauges.through)
                if row:
                    rows.append({"sector": sector, **row})
    return pd.DataFrame(rows, columns=["sector", *COLUMNS])


def history(gauges: Gauges, name: str, sector: str | None = None) -> pd.Series:
    if name not in BY_NAME:
        raise ValueError(f"no gauge called {name!r}; `cg market list` shows them")
    if sector is None:
        return gauges.market[name].dropna()
    if not BY_NAME[name].sectors:
        raise ValueError(f"{name} is worked out for the market only, not by sector")
    known = sorted(gauges.sectors.index.get_level_values("sector").unique())
    if sector not in known:
        raise ValueError(f"no sector called {sector!r}; sectors: {', '.join(known)}")
    return gauges.sectors.xs(sector, level="sector")[name].dropna()


def followed(gauges: Gauges, name: str, sector: str | None = None) -> dict | None:
    """The earlier months when the gauge read as it does now, and what came next.

    "As it does now" is at or beyond today's reading, on the side of its history it
    is on; when fewer than FEW_MONTHS months were, the outer twentieth of its history
    stands in. Months within EPISODE_GAP of each other are one episode. For the market,
    what came next is the average ranked stock's return; for a sector, its stocks'
    average less the market's."""
    series = history(gauges, name, sector)
    stand = standing(series)
    if stand is None or stand["months"] < MIN_HISTORY:
        return None
    before, latest = series.iloc[:-1], stand["latest"]
    high = stand["percentile"] >= 0.5
    alike = before[before >= latest] if high else before[before <= latest]
    widened = len(alike) < FEW_MONTHS
    if widened:
        edge = before.quantile(1 - UNUSUAL if high else UNUSUAL)
        alike = before[before >= edge] if high else before[before <= edge]
    order = {date: k for k, date in enumerate(series.index)}
    episode, last, labels = 0, None, {}
    for date in alike.index:
        if last is not None and order[date] - order[last] > EPISODE_GAP:
            episode += 1
        labels[date], last = episode, date
    labels = pd.Series(labels, dtype=int)
    # The run of such months leading up to today is today's own spell, not an earlier one.
    running = 0
    if last is not None and order[series.index[-1]] - order[last] <= EPISODE_GAP:
        current = labels == labels.iloc[-1]
        running = int(current.sum())
        labels, alike = labels[~current], alike[~current.to_numpy()]
    source = (gauges.market if sector is None
              else gauges.sectors.xs(sector, level="sector"))
    ahead = {}
    for months in AHEAD:
        # Set against the months the gauge itself covers, not the market's whole history.
        outcome = source[f"ahead_{months}m"].reindex(series.index).dropna()
        after = outcome.reindex(alike.index).dropna()
        each = after.groupby(labels.reindex(after.index)).mean()
        ahead[months] = {
            "months": int(len(after)), "episodes": int(len(each)),
            "after": float(after.mean()) if len(after) else None,
            "usual": float(outcome.mean()) if len(outcome) else None,
            "worst": float(each.min()) if len(each) else None,
            "best": float(each.max()) if len(each) else None}
    starts = labels.groupby(labels).apply(lambda part: part.index[0])
    return {"gauge": name, "sector": sector, "side": "high" if high else "low",
            "widened": widened, "alike": int(len(alike)), "running": running,
            "episodes": int(labels.nunique()) if len(labels) else 0,
            "began": [str(pd.Timestamp(d).date())[:7] for d in starts], "ahead": ahead,
            "standing": stand}


def describe(gauges: Gauges, name: str, sector: str | None = None) -> list[str]:
    """A gauge's reading, its place in its history and what followed, in sentences."""
    gauge = BY_NAME.get(name)
    series = history(gauges, name, sector)
    stand = standing(series)
    where = f" in {sector}" if sector else ""
    if stand is None:
        return [f"{gauge.title}{where}: no readings yet."]
    lines = [f"{gauge.title}{where}: {show(gauge, stand['latest'])} at "
             f"{stand['date']:%Y-%m-%d}. {gauge.meaning}. That is higher than in "
             f"{stand['percentile']:.0%} of the {stand['months'] - 1} earlier months since "
             f"{stand['since']:%Y-%m} (their middle: {show(gauge, stand['median'])}; range "
             f"{show(gauge, stand['low'])} to {show(gauge, stand['high'])}). Three months "
             f"ago it was {show(gauge, stand['ago_3m'])}, a year ago "
             f"{show(gauge, stand['ago_12m'])}."]
    found = followed(gauges, name, sector)
    if found is None:
        lines.append(f"Under {MIN_HISTORY} months of history: too short to say what is "
                     "usual.")
        return lines
    high = found["side"] == "high"
    what = (f"in the {'top' if high else 'bottom'} twentieth of its history"
            if found["widened"] else f"this {found['side']} or {'higher' if high else 'lower'}")
    lately = (f"It has been {what} for {found['running']} of the latest months. "
              if found["running"] else "")
    if not found["alike"]:
        lines.append(f"{lately}It had not been before.")
        return lines
    times = found["episodes"]
    opening = (f"{lately}Before that it was in {found['alike']} months" if lately
               else f"It was {what} in {found['alike']} earlier months")
    lines.append(f"{opening}, in {times} separate spell{'' if times == 1 else 's'} "
                 f"(beginning {', '.join(found['began'][:8])}{' ...' if times > 8 else ''}).")
    subject = (f"{sector} stocks returned, against the average stock," if sector
               else "the average stock returned")
    for months, a in found["ahead"].items():
        if not a["episodes"]:
            continue
        span = "3 months" if months == 3 else "year"
        usual = "" if sector else f", against {a['usual']:+.1%} in all months"
        spread = (f"; by spell, from {a['worst']:+.1%} to {a['best']:+.1%}"
                  if a["episodes"] > 1 else "")
        lines.append(f"Over the next {span} {subject} {a['after']:+.1%} on average{usual}"
                     f"{spread}.")
    if times < 5:
        lines.append(f"{times} spell{'' if times == 1 else 's'} is too few to expect "
                     "the same again: read it as what happened, not what will.")
    return lines
