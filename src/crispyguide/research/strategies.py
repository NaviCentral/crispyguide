"""Strategies: how to rank a universe on a date, and which positions to hold.

A strategy has three parts the backtester and the screener use:

- `rank(data, dates)`: for each signal date, a table of the eligible universe
  ranked best first (column `rank`), built only from data public on that date.
- `select(table, previous)`: target weights, given the ranked table and the
  tickers held before.
- `prices(data)`: adjusted closes for everything it may hold.

Parameters live in a frozen dataclass so runs can record them, the command line
can override them (`--set name=value`) and the web UI can build a form.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, replace

import pandas as pd

from .data import CASH_YIELD, RISK_FREE, STALE_PRICE_DAYS, Dataset

MONTH = 21  # trading days

SECTORS = (
    "Basic Materials",
    "Communication Services",
    "Consumer Cyclical",
    "Consumer Defensive",
    "Energy",
    "Financial Services",
    "Healthcare",
    "Industrials",
    "Real Estate",
    "Technology",
    "Utilities",
)


def param(default, help: str, **extra):
    return field(default=default, metadata={"help": help, **extra})


# Construction settings every strategy carries (see construction.py).


def weighting_param():
    return param(
        "equal",
        "How positions are sized. equal: the same weight each. inverse_vol: in proportion to "
        "1 / volatility over the past 3 months, so each carries similar risk.",
        choices=("equal", "inverse_vol"),
    )


def max_weight_param():
    return param(
        1.0,
        "Cap on any one position, as a share of the portfolio (1 = no cap). What a capped "
        "position gives up goes to the others, or to T-bills once all are capped.",
        step=0.05,
    )


def vol_target_param():
    return param(
        0.0,
        "Target volatility for the whole portfolio, a year (0 = off; 0.15 is 15%). When the "
        "holdings' volatility over the past 3 months is above it, every position is scaled "
        "down and the rest held in T-bills. It never borrows to scale up.",
        step=0.05,
    )


def max_sector_param():
    return param(
        1.0,
        "Most of the portfolio's names that may come from one sector, as a share (1 = no "
        "limit; 0.3 with 20 stocks allows 6). The next best-ranked stocks from other "
        "sectors fill the places.",
        step=0.1,
    )


def check_construction(params) -> None:
    if not 0 < params.max_weight <= 1:
        raise ValueError("max_weight must be above 0 and at most 1")
    if not 0 < getattr(params, "max_sector", 1.0) <= 1:
        raise ValueError("max_sector must be above 0 and at most 1")


AVOID_FRACTION = 0.2  # a veto drops the model's worst-ranked fifth


def _coerce(value: str, like):
    if isinstance(like, bool):
        if value.lower() in {"1", "true", "yes", "on"}:
            return True
        if value.lower() in {"0", "false", "no", "off"}:
            return False
        raise ValueError(f"expected true or false, not {value!r}")
    if isinstance(like, tuple):
        item = like[0] if like else ""
        return tuple(_coerce(v.strip(), item) for v in value.split(",") if v.strip())
    return type(like)(value)


def with_overrides(params, overrides: dict[str, str]):
    """Return params with text overrides applied, as given on the command line."""
    known = {f.name: f for f in fields(params)}
    changes = {}
    for name, text in overrides.items():
        if name not in known:
            raise ValueError(f"unknown parameter {name!r}; known: {', '.join(known)}")
        default = getattr(params, name)
        try:
            changes[name] = _coerce(text, default)
        except ValueError:
            kind = "true or false" if isinstance(default, bool) else type(default).__name__
            if isinstance(default, tuple):
                kind = "a comma-separated list"
            raise ValueError(f"{name} must be {kind}, not {text!r}") from None
    return validate(replace(params, **changes))


def validate(params):
    for f in fields(params):
        value = getattr(params, f.name)
        choices = f.metadata.get("choices")
        values = value if isinstance(value, tuple) else (value,)
        if choices and any(v not in choices for v in values):
            raise ValueError(f"{f.name} must be from {choices}, not {value!r}")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value < 0:
            raise ValueError(f"{f.name} cannot be negative")
    return params


def pct_rank(values: pd.Series, groups: pd.Series | None = None) -> pd.Series:
    """Percentile rank, 1.0 = highest. Optionally within groups (sectors)."""
    if groups is None:
        return values.rank(pct=True)
    return values.groupby(groups).rank(pct=True)


def fill_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Carry prices forward over short gaps. Prices staler than STALE_PRICE_DAYS
    count as missing, so a stock that stopped trading has no momentum. Forward
    filling only looks backwards, so filling the whole panel once is safe."""
    return prices.ffill(limit=STALE_PRICE_DAYS)


def trailing_return(filled: pd.DataFrame, i: int, start_back: int, end_back: int = 0) -> pd.Series:
    """Return from `start_back` to `end_back` trading days before row i, per column,
    from a panel prepared by fill_prices."""
    if i - start_back < 0:
        return pd.Series(float("nan"), index=filled.columns)
    return filled.iloc[i - end_back] / filled.iloc[i - start_back] - 1


# ---------------------------------------------------------------- stock factors


@dataclass(frozen=True)
class StockFactorParams:
    top_n: int = param(20, "Number of stocks held.")
    keep_rank: int = param(
        40,
        "Keep a holding while its rank is this or better, even if it has dropped out of "
        "the top. Cuts turnover; set it equal to top_n to turn it off.",
    )
    rebalance: str = param("monthly", "How often to rebalance.", choices=("monthly", "weekly"))
    cost_bps: float = param(
        10.0, "Trading cost per side in basis points of the amount traded (spread and slippage)."
    )
    min_price: float = param(5.0, "Minimum share price, USD.")
    min_mcap: float = param(300.0, "Minimum market capitalisation, USD millions.", step=50.0)
    min_adv: float = param(
        2.0, "Minimum average daily dollar volume over 3 months, USD millions.", step=0.5
    )
    exclude_sectors: tuple[str, ...] = param(
        ("Financial Services", "Real Estate"),
        "Sectors left out. Banks, insurers and REITs have no comparable gross profit or EV.",
        choices=SECTORS,
    )
    momentum_weight: float = param(1.0, "Weight of momentum in the composite score.", step=0.25)
    value_weight: float = param(1.0, "Weight of value in the composite score.", step=0.25)
    quality_weight: float = param(1.0, "Weight of quality in the composite score.", step=0.25)
    sector_neutral: bool = param(False, "Rank each factor within its sector instead of overall.")
    avoid_model: str = param(
        "none",
        "A veto: drop any stock this trained model ranks in its worst fifth before picking. "
        "The models are better at spotting stocks to avoid than at picking winners. "
        "Backtests then start when the model's predictions do.",
        choices=("none", "xgb", "ridge", "xgb_3m", "xgb_avg"),
    )
    max_sector: float = max_sector_param()
    weighting: str = weighting_param()
    max_weight: float = max_weight_param()
    vol_target: float = vol_target_param()


class StockFactors:
    name = "stock-factors"
    title = "Stock factors"
    description = (
        "US common stocks ranked on an equal mix of three factors, holding the top N "
        "equally weighted. Momentum: total return over the past 12 months, skipping the "
        "most recent month. Value: average rank of EBIT / enterprise value and book / "
        "market. Quality: gross profit / total assets. Fundamentals are the trailing "
        "twelve months as reported, from the latest filing public on the signal date."
    )
    warmup = 12 * MONTH
    uses_stock_panels = True  # what a sweep shares between its workers
    uses_snapshots = True
    factor_columns = ("momentum_rank", "value_rank", "quality_rank", "score")
    display_columns = (
        "rank", "name", "sector", "price", "marketcap", "momentum", "earnings_yield",
        "book_to_market", "gross_profitability", "momentum_rank", "value_rank",
        "quality_rank", "score", "model_score", "warnings",
    )

    def __init__(self, params: StockFactorParams | None = None):
        self.params = validate(params or StockFactorParams())
        p = self.params
        if p.momentum_weight + p.value_weight + p.quality_weight <= 0:
            raise ValueError("at least one factor weight must be positive")
        if p.top_n < 1 or p.keep_rank < p.top_n:
            raise ValueError("top_n must be at least 1 and keep_rank at least top_n")
        check_construction(p)
        self.uses_model = p.avoid_model != "none"

    def extra_symbols(self) -> list[str]:
        return [RISK_FREE]  # where a volatility target or a cap parks cash

    def available_from(self, data: Dataset) -> pd.Timestamp | None:
        """The first date it can be ranked honestly, when that's later than its warm-up."""
        if not self.uses_model:
            return None
        from ..ml import predict

        return pd.Timestamp(predict.meta(data, self.params.avoid_model)["first_prediction"])

    def status(self, data: Dataset) -> str | None:
        if not self.uses_model:
            return None
        from ..ml import predict

        return "Veto by: " + predict.status(data, self.params.avoid_model)

    def cache_key(self, data: Dataset) -> str:
        if not self.uses_model:
            return ""
        from ..ml import predict

        try:
            return predict.meta(data, self.params.avoid_model)["trained_at"]
        except ValueError:
            return ""

    def prices(self, data: Dataset) -> pd.DataFrame:
        return data.stock_prices()

    def returns(self, data: Dataset) -> pd.DataFrame:
        return data.stock_returns()

    def rank(self, data: Dataset, dates) -> dict[pd.Timestamp, pd.DataFrame]:
        p = self.params
        prices = data.stock_prices_filled()
        snapshot = data.stock_snapshot(dates)
        vetoes = None
        if self.uses_model:
            from ..ml import predict  # the ML code builds on this module

            vetoes = predict.ranked(data, p.avoid_model, dates)
        tables = {}
        for date, s in snapshot.groupby("date"):
            i = data.calendar.get_loc(date)
            if i < self.warmup:
                continue
            if vetoes is not None and date not in vetoes:
                continue  # no honest model score for this date, so no veto and no table
            s = s.set_index("ticker")
            s = s[
                (s["price"] >= p.min_price)
                & (s["marketcap"] >= p.min_mcap)
                & (s["adv"] >= p.min_adv * 1e6)
                & (s["adv_days"] >= 50)
                & s["sector"].notna()
                & ~s["sector"].isin(p.exclude_sectors)
            ].copy()

            s["momentum"] = trailing_return(prices, i, 12 * MONTH, MONTH).reindex(s.index)
            mcap = s["marketcap"] * 1e6
            ev = mcap + s["debt"].fillna(0) - s["cashneq"].fillna(0)
            s["earnings_yield"] = (s["ebit"] / ev).where(ev > 0)
            s["book_to_market"] = s["equity"] / mcap
            s["gross_profitability"] = (s["gp"] / s["assets"]).where(s["assets"] > 0)

            has_value = s["earnings_yield"].notna() | s["book_to_market"].notna()
            s = s[s["momentum"].notna() & has_value & s["gross_profitability"].notna()]
            if vetoes is not None:
                # The model's percentile, 1 = best. Stocks it didn't score are kept.
                s["model_score"] = vetoes[date]["score"].reindex(s.index)
                s = s[~(s["model_score"] <= AVOID_FRACTION)]
            if s.empty:
                continue
            groups = s["sector"] if p.sector_neutral else None
            s["momentum_rank"] = pct_rank(s["momentum"], groups)
            s["value_rank"] = pd.concat(
                [pct_rank(s["earnings_yield"], groups), pct_rank(s["book_to_market"], groups)],
                axis=1,
            ).mean(axis=1)
            s["quality_rank"] = pct_rank(s["gross_profitability"], groups)
            total = p.momentum_weight + p.value_weight + p.quality_weight
            s["score"] = (
                p.momentum_weight * s["momentum_rank"]
                + p.value_weight * s["value_rank"]
                + p.quality_weight * s["quality_rank"]
            ) / total
            s["rank"] = s["score"].rank(ascending=False, method="first").astype(int)
            tables[date] = s.sort_values("rank")
        return tables

    def select(self, table: pd.DataFrame, previous: pd.Index) -> pd.Series:
        p = self.params
        return top_with_buffer(table["rank"], previous, p.top_n, p.keep_rank,
                               table.get("sector"), p.max_sector)


def top_with_buffer(ranks: pd.Series, previous: pd.Index, top_n: int, keep_rank: int,
                    sectors: pd.Series | None = None, max_sector: float = 1.0) -> pd.Series:
    """Equal weights in the top_n, keeping earlier holdings still ranked keep_rank or
    better. With max_sector below 1, no sector supplies more than that share of the
    names: the next best from other sectors take the places."""
    limited = sectors is not None and max_sector < 1
    limit = max(1, math.floor(max_sector * top_n + 1e-9)) if limited else top_n
    chosen, taken, counts = [], set(), {}

    def take(candidates) -> None:
        for ticker in candidates:
            if len(chosen) >= top_n:
                return
            if ticker in taken:
                continue
            sector = sectors.get(ticker) if limited else None
            if counts.get(sector, 0) >= limit:
                continue
            chosen.append(ticker)
            taken.add(ticker)
            counts[sector] = counts.get(sector, 0) + 1

    keep = ranks.reindex(previous).dropna()
    take(keep[keep <= keep_rank].sort_values().index)
    take(ranks.sort_values().index)
    return pd.Series(1.0 / len(chosen), index=chosen) if chosen else pd.Series(dtype=float)


# ---------------------------------------------------------------- ETF rotation

ETF_UNIVERSES = {
    "assets": ("SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "TLT", "IEF", "LQD", "HYG", "GLD", "DBC"),
    "sectors": ("XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY"),
}
# Bond funds, and the Treasury yield nearest what each holds: what a fund yields over
# T-bills is what it earns if nothing else changes (its "carry"). The corporate fund
# yields more than this, by a credit spread the Treasury curve doesn't show.
BOND_YIELDS = {"TLT": "yield_20y", "IEF": "yield_7y", "LQD": "yield_10y"}
# Funds that hold shares, which the curve and jobs filters step away from.
STOCK_FUNDS = frozenset({"SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", *ETF_UNIVERSES["sectors"]})
# The credit filter steps away from those and from the corporate bond funds, which
# lose directly when spreads widen.
CREDIT_FUNDS = STOCK_FUNDS | {"LQD", "HYG"}
CURVE = ("yield_10y", CASH_YIELD)  # inverted when the first yields less than the second
# Unemployment is published to one decimal and its averages are thirds of those: a
# rise of exactly 0.5 must not miss the threshold by a rounding error.
EPSILON = 1e-9


@dataclass(frozen=True)
class EtfRotationParams:
    universe: str = param(
        "assets",
        "assets: US large, tech and small caps, developed and emerging markets, REITs, "
        "Treasuries, credit, gold and commodities. sectors: the eleven S&P 500 sector funds.",
        choices=tuple(ETF_UNIVERSES),
    )
    top_n: int = param(3, "Number of funds held.")
    lookback_months: tuple[int, ...] = param(
        (3, 6, 12),
        "Momentum is the average total return over these lookbacks.",
        choices=(1, 3, 6, 12),
    )
    cash_filter: bool = param(
        True,
        f"Hold the T-bill fund ({RISK_FREE}) in place of any pick whose momentum is below "
        f"{RISK_FREE}'s.",
    )
    carry: float = param(
        0.0,
        "Adds to each bond fund's score this multiple of what it yields over T-bills (0 = "
        "off; 1 adds a year of the extra yield). Favours bonds when long yields are well "
        "above short ones, and counts against them when the curve is inverted.",
        step=0.5,
    )
    curve_filter: bool = param(
        False,
        "While the 10-year Treasury yields less than the 3-month (an inverted curve, which "
        f"has come before recessions), hold T-bills ({RISK_FREE}) in place of any stock fund.",
    )
    credit_filter: float = param(
        0.0,
        "While corporate bonds' yield over Treasuries (the Baa spread, averaged over a "
        "month) is at least this many percentage points above its low of the past year, "
        f"hold T-bills ({RISK_FREE}) in place of any stock or corporate bond fund (0 = off; "
        "at 0.5 it has been on a little over a quarter of the time, at 1 in the worst "
        "episodes only). Needs the FRED data.",
        step=0.25,
    )
    jobs_filter: float = param(
        0.0,
        "While the unemployment rate's 3-month average, as published at the time, is at "
        "least this many points above its low of the past year, hold T-bills "
        f"({RISK_FREE}) in place of any stock fund (0 = off; 0.5 is the Sahm rule, which "
        "has come early in every recession since 1970). Needs the FRED data.",
        step=0.1,
    )
    rebalance: str = param("monthly", "How often to rebalance.", choices=("monthly", "weekly"))
    cost_bps: float = param(5.0, "Trading cost per side in basis points of the amount traded.")
    weighting: str = weighting_param()
    max_weight: float = max_weight_param()
    vol_target: float = vol_target_param()


class EtfRotation:
    name = "etf-rotation"
    title = "ETF momentum rotation"
    description = (
        "Holds the N funds with the strongest recent momentum from a fixed list, equally "
        "weighted. Momentum is the average total return over the lookback periods. With "
        f"the cash filter on, a pick that isn't beating T-bills ({RISK_FREE}) is replaced "
        "by T-bills, which moves the portfolio to cash in falling markets."
    )
    factor_columns = ()

    def __init__(self, params: EtfRotationParams | None = None):
        self.params = validate(params or EtfRotationParams())
        if not self.params.lookback_months:
            raise ValueError("lookback_months needs at least one period")
        if self.params.top_n < 1:
            raise ValueError("top_n must be at least 1")
        check_construction(self.params)
        self.funds = ETF_UNIVERSES[self.params.universe]
        self.warmup = max(self.params.lookback_months) * MONTH
        returns = tuple(f"return_{m}m" for m in sorted(self.params.lookback_months))
        self.uses_rates = bool(self.params.carry) or self.params.curve_filter
        # The filters that can send a pick to T-bills whatever its momentum.
        self.stands_aside = bool(self.params.curve_filter or self.params.credit_filter
                                 or self.params.jobs_filter)
        self.display_columns = (
            "rank", "name", *returns, *(("carry",) if self.params.carry else ()), "score",
            "beats_cash", *(("stand_aside",) if self.stands_aside else ()),
        )

    def prices(self, data: Dataset) -> pd.DataFrame:
        return data.fund_prices([*self.funds, RISK_FREE])

    def rank(self, data: Dataset, dates) -> dict[pd.Timestamp, pd.DataFrame]:
        prices = fill_prices(self.prices(data))
        names = data.names(prices.columns, "funds")
        rates = data.rates() if self.uses_rates else None
        if self.uses_rates and rates is None:
            raise ValueError("carry and curve_filter need Treasury yields, and the lake has "
                             "no rates table: run `cg rates --update`")
        # Both fail with what to do about it when the lake has no FRED data.
        credit = data.credit_stress() if self.params.credit_filter else None
        jobs = data.jobless_rise() if self.params.jobs_filter else None
        tables = {}
        for date in dates:
            i = data.calendar.get_loc(date)
            if i < self.warmup:
                continue
            returns = pd.DataFrame(
                {
                    f"return_{m}m": trailing_return(prices, i, m * MONTH)
                    for m in sorted(self.params.lookback_months)
                }
            )
            returns["score"] = returns.mean(axis=1, skipna=False)
            curve = rates.loc[date] if rates is not None else None
            if self.params.carry:
                # A yield that isn't known adds nothing, rather than dropping the fund.
                over_cash = pd.Series({fund: curve[column] - curve[CASH_YIELD]
                                       for fund, column in BOND_YIELDS.items()}) / 100
                returns["carry"] = over_cash.reindex(returns.index)
                returns["score"] += self.params.carry * returns["carry"].fillna(0.0)
            # T-bills before the T-bill fund existed (mid-2007) come from Treasury
            # yields. In a lake without those, cash earns nothing before then, and a
            # pick has to have positive momentum to beat it.
            cash_score = returns.loc[RISK_FREE, "score"]
            if pd.isna(cash_score):
                cash_score = 0.0
            table = returns.drop(RISK_FREE).dropna(subset=["score"])
            if table.empty:
                continue
            table.insert(0, "name", names.reindex(table.index))
            table["beats_cash"] = table["score"] > cash_score
            if self.stands_aside:
                # A reading that isn't known counts as no reason to stand aside.
                aside = pd.Series(False, index=table.index)
                if self.params.curve_filter and curve[CURVE[0]] < curve[CURVE[1]]:
                    aside |= table.index.isin(STOCK_FUNDS)
                if credit is not None and credit[date] >= self.params.credit_filter - EPSILON:
                    aside |= table.index.isin(CREDIT_FUNDS)
                if jobs is not None and jobs[date] >= self.params.jobs_filter - EPSILON:
                    aside |= table.index.isin(STOCK_FUNDS)
                table["stand_aside"] = aside
            table["rank"] = table["score"].rank(ascending=False, method="first").astype(int)
            tables[date] = table.sort_values("rank")
        return tables

    def status(self, data: Dataset) -> str | None:
        """Where each filter in use stands at the latest close."""
        if not self.stands_aside:
            return None
        date, notes = data.calendar[-1], []

        def verdict(on: bool, funds: str) -> str:
            return f"so {funds} stand aside" if on else "so nothing stands aside"

        if self.params.curve_filter:
            long, short = (data.rates().loc[date, column] for column in CURVE)
            known = pd.notna(long) and pd.notna(short)
            notes.append(
                f"Curve: the 10-year yields {long:.2f}% and the 3-month {short:.2f}%, "
                + verdict(long < short, "stock funds") if known
                else "Curve: the latest Treasury yields aren't known")
        for name, setting, reading, funds in (
            ("Credit: the Baa spread's monthly average", self.params.credit_filter,
             data.credit_stress, "stock and corporate bond funds"),
            ("Jobs: the unemployment rate's 3-month average", self.params.jobs_filter,
             data.jobless_rise, "stock funds"),
        ):
            if not setting:
                continue
            value = reading()[date]
            if pd.isna(value):
                notes.append(f"{name} isn't known")
                continue
            notes.append(f"{name} is {max(value, 0.0):.2f} points above its low of the past "
                         f"year (the filter acts at {setting:g}), "
                         + verdict(value >= setting - EPSILON, funds))
        return ". ".join(notes) + "."

    def select(self, table: pd.DataFrame, previous: pd.Index) -> pd.Series:
        picks = table.head(self.params.top_n)
        weight = 1.0 / self.params.top_n
        weights: dict[str, float] = {}
        for ticker, row in picks.iterrows():
            to_cash = (self.params.cash_filter and not row["beats_cash"]) or (
                self.stands_aside and row["stand_aside"])
            held = RISK_FREE if to_cash else ticker
            weights[held] = weights.get(held, 0.0) + weight
        # Fewer eligible funds than top_n: the empty slots are cash too.
        if len(picks) < self.params.top_n:
            weights[RISK_FREE] = weights.get(RISK_FREE, 0.0) + weight * (
                self.params.top_n - len(picks)
            )
        return pd.Series(weights)


# ---------------------------------------------------------------- model-ranked stocks

ML_MODELS = ("xgb_avg", "xgb", "ridge", "xgb_3m")


@dataclass(frozen=True)
class MlStockParams:
    model: str = param(
        "xgb_avg",
        "Which trained model ranks the stocks. xgb_avg: five gradient-boosted tree models "
        "averaged, whose top picks move less when the data is revised than one model's do. "
        "xgb: one of the five. ridge: a linear model, the baseline the trees have to beat. "
        "xgb_3m: trees taught to rank returns over three months, not one: a ranking that "
        "changes more slowly.",
        choices=ML_MODELS,
    )
    top_n: int = param(20, "Number of stocks held.")
    keep_rank: int = param(
        40,
        "Keep a holding while its rank is this or better, even if it has dropped out of "
        "the top. Cuts turnover; set it equal to top_n to turn it off.",
    )
    rebalance: str = param(
        "monthly",
        "How often to rebalance. Quarterly goes with model=xgb_3m, which ranks returns over "
        "three months.",
        choices=("monthly", "quarterly"),
    )
    cost_bps: float = param(
        10.0, "Trading cost per side in basis points of the amount traded (spread and slippage)."
    )
    max_sector: float = max_sector_param()
    weighting: str = weighting_param()
    max_weight: float = max_weight_param()
    vol_target: float = vol_target_param()


class MlStocks:
    name = "ml-stocks"
    title = "Model-ranked stocks"
    description = (
        "US common stocks ranked by a model trained on 21 factors (momentum, reversal, "
        "volatility, beta, size, liquidity, value, quality and growth) to predict the next "
        "month's return (or the next three months', with model=xgb_3m), holding the top N "
        "equally weighted. The universe is stock-factors' "
        "default one. Backtests replay predictions made walk-forward, each by a model "
        "trained only on months already complete, so they start once two years of history "
        "were available to learn from."
    )
    warmup = 12 * MONTH
    uses_stock_panels = True
    uses_model = True
    factor_columns = ("score",)
    display_columns = (
        "rank", "name", "sector", "price", "marketcap", "mom_12_1", "earnings_yield",
        "book_to_market", "gross_profitability", "score", "warnings",
    )

    def __init__(self, params: MlStockParams | None = None):
        self.params = validate(params or MlStockParams())
        p = self.params
        if p.top_n < 1 or p.keep_rank < p.top_n:
            raise ValueError("top_n must be at least 1 and keep_rank at least top_n")
        check_construction(p)

    def extra_symbols(self) -> list[str]:
        return [RISK_FREE]

    def available_from(self, data: Dataset) -> pd.Timestamp | None:
        from ..ml import predict

        return pd.Timestamp(predict.meta(data, self.params.model)["first_prediction"])

    def prices(self, data: Dataset) -> pd.DataFrame:
        return data.stock_prices()

    def returns(self, data: Dataset) -> pd.DataFrame:
        return data.stock_returns()

    def rank(self, data: Dataset, dates) -> dict[pd.Timestamp, pd.DataFrame]:
        from ..ml import predict  # the ML code builds on this module

        return predict.ranked(data, self.params.model, dates)

    def select(self, table: pd.DataFrame, previous: pd.Index) -> pd.Series:
        p = self.params
        return top_with_buffer(table["rank"], previous, p.top_n, p.keep_rank,
                               table.get("sector"), p.max_sector)

    def status(self, data: Dataset) -> str:
        from ..ml import predict

        return predict.status(data, self.params.model)

    def cache_key(self, data: Dataset) -> str:
        """Changes when the model is retrained, so cached screens are redone."""
        from ..ml import predict

        try:
            return predict.meta(data, self.params.model)["trained_at"]
        except ValueError:
            return ""


# ---------------------------------------------------------------- insider buying

INSIDER_VALUE_CAP = 0.05  # purchases above 5% of the company are typing errors


@dataclass(frozen=True)
class InsiderBuysParams:
    top_n: int = param(
        30, "Most stocks held. Each gets an equal slot; slots with nothing eligible stay "
            "in T-bills, so a quiet month doesn't concentrate the portfolio.")
    window_months: int = param(
        3, "Count insider purchases filed in the past this many months.", choices=(3, 6))
    min_buyers: int = param(
        2, "Fewest different insiders who must have bought. Two or more buying "
           "independently (a cluster) says more than one person's purchase.")
    officers_only: bool = param(
        True, "Count only officers and directors, leaving out large shareholders who are "
              "neither (funds and activists file the same form).")
    rebalance: str = param("monthly", "How often to rebalance.", choices=("monthly",))
    cost_bps: float = param(
        25.0, "Trading cost per side in basis points of the amount traded. Higher than the "
              "other strategies': small companies have wider spreads.")
    min_price: float = param(2.0, "Minimum share price, USD.")
    min_mcap: float = param(50.0, "Minimum market capitalisation, USD millions.", step=50.0)
    max_mcap: float = param(
        1000.0, "Maximum market capitalisation, USD millions (0 = no limit). Insider buying "
                "has been followed by better returns only in smaller companies.", step=250.0)
    min_adv: float = param(
        0.2, "Minimum average daily dollar volume over 3 months, USD millions.", step=0.1
    )
    max_sector: float = max_sector_param()
    weighting: str = weighting_param()
    max_weight: float = max_weight_param()
    vol_target: float = vol_target_param()


class InsiderBuys:
    name = "insider-buys"
    title = "Insider buying"
    description = (
        "Smaller US companies whose own officers and directors have been buying shares on "
        "the open market, from Form 4 filings as they became public. Holds up to N of those "
        "with enough different buyers, most buyers first, and keeps a holding while it still "
        "qualifies. Offerings where insiders are allocated shares, option exercises, grants "
        "and gifts don't count, and sales are ignored: insiders sell for many reasons but buy "
        "for one. Since 2008, such buying has been followed by better returns in companies "
        "under about $1 billion, and not in larger ones."
    )
    warmup = 3 * MONTH
    uses_stock_panels = True
    uses_snapshots = True
    factor_columns = ("score",)
    display_columns = ("rank", "name", "sector", "price", "marketcap", "buyers",
                       "officer_buyers", "sellers", "bought_share", "score", "warnings")

    def __init__(self, params: InsiderBuysParams | None = None):
        self.params = validate(params or InsiderBuysParams())
        p = self.params
        if p.top_n < 1 or p.min_buyers < 1:
            raise ValueError("top_n and min_buyers must be at least 1")
        if 0 < p.max_mcap <= p.min_mcap:
            raise ValueError("max_mcap must be above min_mcap, or 0 for no limit")
        check_construction(p)

    def extra_symbols(self) -> list[str]:
        return [RISK_FREE]

    def available_from(self, data: Dataset) -> pd.Timestamp:
        first = data.insider_coverage()
        if first is None:
            raise ValueError("the lake has no insiders table: run `cg update`")
        return first + pd.Timedelta(days=31 * self.params.window_months)

    def prices(self, data: Dataset) -> pd.DataFrame:
        return data.stock_prices()

    def returns(self, data: Dataset) -> pd.DataFrame:
        return data.stock_returns()

    def rank(self, data: Dataset, dates) -> dict[pd.Timestamp, pd.DataFrame]:
        p = self.params
        start = self.available_from(data)
        window = f"{p.window_months}m"
        snapshot = data.stock_snapshot(dates)
        activity = dict(iter(data.insider_activity(dates).groupby("date")))
        tables = {}
        for date, s in snapshot.groupby("date"):
            if date < start:
                continue  # not a full window of filings yet
            s = s.set_index("ticker")
            s = s[
                (s["price"] >= p.min_price)
                & (s["marketcap"] >= p.min_mcap)
                & ((s["marketcap"] <= p.max_mcap) if p.max_mcap > 0 else True)
                & (s["adv"] >= p.min_adv * 1e6)
                & (s["adv_days"] >= 50)
                & s["sector"].notna()
            ].copy()
            if s.empty:
                continue
            numbers = ["buyers_3m", "buyers_6m", "officer_buyers_3m", "officer_buyers_6m",
                       "sellers_3m", "sellers_6m", "buy_value_3m", "buy_value_6m"]
            active = activity.get(date)
            active = (active.set_index("ticker")[numbers] if active is not None
                      else pd.DataFrame(columns=numbers))
            active = active.reindex(s.index).fillna(0.0)  # no filings: none traded
            s["buyers"] = active[f"buyers_{window}"].astype(int)
            s["officer_buyers"] = active[f"officer_buyers_{window}"].astype(int)
            s["sellers"] = active[f"sellers_{window}"].astype(int)
            # Share counts in filings include typing errors, hence the cap.
            s["bought_share"] = (active[f"buy_value_{window}"] / (s["marketcap"] * 1e6)).clip(
                upper=INSIDER_VALUE_CAP)
            counted = s["officer_buyers"] if p.officers_only else s["buyers"]
            s["eligible"] = counted >= p.min_buyers
            # Most buyers first; among equals, the larger purchases relative to the company.
            s["score"] = counted + 0.99 * s["bought_share"] / INSIDER_VALUE_CAP
            s["rank"] = s["score"].rank(ascending=False, method="first").astype(int)
            tables[date] = s.sort_values("rank")
        return tables

    def select(self, table: pd.DataFrame, previous: pd.Index) -> pd.Series:
        p = self.params
        eligible = table[table["eligible"]]
        picks = top_with_buffer(eligible["rank"], previous, p.top_n, len(table),
                                eligible.get("sector"), p.max_sector)
        weights = pd.Series(1.0 / p.top_n, index=picks.index)
        cash = 1.0 - weights.sum()
        if cash > 1e-9:
            weights[RISK_FREE] = cash
        return weights


# ---------------------------------------------------------------- core and sleeve

# The portfolios a blend is made of: a strategy and the settings that differ from
# its defaults. etf-rotation-5 is the five-fund, six-month variant, the most robust
# in the full-history sweep.
BLEND_CORES = {
    "etf-rotation-5": (EtfRotation, EtfRotationParams(top_n=5, lookback_months=(6,))),
    "etf-rotation": (EtfRotation, EtfRotationParams()),
}
BLEND_SLEEVES = {
    "stock-factors-veto": (StockFactors, StockFactorParams(avoid_model="xgb")),
    "stock-factors": (StockFactors, StockFactorParams()),
    "ml-stocks": (MlStocks, MlStockParams()),
}


@dataclass(frozen=True)
class BlendParams:
    core: str = param(
        "etf-rotation-5",
        "The larger part. etf-rotation-5: five funds on 6-month momentum. etf-rotation: its "
        "defaults (three funds; 3, 6 and 12 months).",
        choices=tuple(BLEND_CORES),
    )
    sleeve: str = param(
        "stock-factors-veto",
        "The smaller part, in stocks. stock-factors-veto: stock-factors without the stocks "
        "the XGBoost model ranks in its worst fifth. stock-factors and ml-stocks: their "
        "defaults.",
        choices=tuple(BLEND_SLEEVES),
    )
    sleeve_weight: float = param(0.3, "Share of the portfolio in the sleeve.", step=0.1)
    rebalance: str = param("monthly", "Both parts rebalance monthly.", choices=("monthly",))
    cost_bps: float = param(
        8.0, "Trading cost per side in basis points, for funds and stocks alike."
    )
    weighting: str = weighting_param()
    max_weight: float = max_weight_param()
    vol_target: float = vol_target_param()


class Blend:
    name = "blend"
    title = "Core and sleeve"
    description = (
        "Two strategies held side by side: a core of ETF rotation and a smaller sleeve of "
        "stocks, each run as it would be alone and rebalanced together. The parts move "
        "differently, so the mix is steadier than the sleeve alone. Sizing, caps and a "
        "volatility target apply to the combined portfolio."
    )
    uses_stock_panels = True
    factor_columns = ()
    display_columns = ("part", "rank", "name", "sector", "price", "score", "warnings")

    def __init__(self, params: BlendParams | None = None):
        self.params = validate(params or BlendParams())
        p = self.params
        if not 0 < p.sleeve_weight < 1:
            raise ValueError("sleeve_weight must be between 0 and 1")
        check_construction(p)
        core_cls, core_params = BLEND_CORES[p.core]
        sleeve_cls, sleeve_params = BLEND_SLEEVES[p.sleeve]
        self.core, self.sleeve = core_cls(core_params), sleeve_cls(sleeve_params)
        self.warmup = max(self.core.warmup, self.sleeve.warmup)
        self.uses_snapshots = getattr(self.sleeve, "uses_snapshots", False)
        self.uses_model = getattr(self.sleeve, "uses_model", False)

    def extra_symbols(self) -> list[str]:
        return [*self.core.funds, RISK_FREE]

    def available_from(self, data: Dataset) -> pd.Timestamp | None:
        return self.sleeve.available_from(data)

    def status(self, data: Dataset) -> str | None:
        return self.sleeve.status(data) if hasattr(self.sleeve, "status") else None

    def cache_key(self, data: Dataset) -> str:
        return self.sleeve.cache_key(data) if hasattr(self.sleeve, "cache_key") else ""

    def prices(self, data: Dataset) -> pd.DataFrame:
        return data.stock_prices()

    def returns(self, data: Dataset) -> pd.DataFrame:
        return data.stock_returns()

    def rank(self, data: Dataset, dates) -> dict[pd.Timestamp, pd.DataFrame]:
        core, sleeve = self.core.rank(data, dates), self.sleeve.rank(data, dates)
        tables = {}
        for date in dates:
            if date in core and date in sleeve:
                tables[date] = pd.concat([core[date].assign(part="core"),
                                          sleeve[date].assign(part="sleeve")])
        return tables

    def select(self, table: pd.DataFrame, previous: pd.Index) -> pd.Series:
        share = self.params.sleeve_weight
        parts = []
        for strategy, name, weight in ((self.core, "core", 1 - share),
                                       (self.sleeve, "sleeve", share)):
            own = table[table["part"] == name].dropna(axis=1, how="all")
            parts.append(strategy.select(own, previous.intersection(own.index)) * weight)
        return pd.concat(parts).groupby(level=0, sort=False).sum()


# ---------------------------------------------------------------- registry

STRATEGIES = {cls.name: (cls, params) for cls, params in [
    (StockFactors, StockFactorParams),
    (EtfRotation, EtfRotationParams),
    (MlStocks, MlStockParams),
    (InsiderBuys, InsiderBuysParams),
    (Blend, BlendParams),
]}


def make(name: str, overrides: dict[str, str] | None = None):
    """Build a strategy by name, with parameters overridden from text."""
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy {name!r}; known: {', '.join(STRATEGIES)}")
    cls, params_cls = STRATEGIES[name]
    return cls(with_overrides(params_cls(), overrides or {}))


def from_params(name: str, params: dict):
    """Build a strategy from saved parameters (params_dict's output). Parameters added
    to the code since they were saved take their defaults."""
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy {name!r}; known: {', '.join(STRATEGIES)}")
    cls, params_cls = STRATEGIES[name]
    known = {f.name for f in fields(params_cls)}
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in params.items() if k in known}
    return cls(params_cls(**values))


def params_dict(strategy) -> dict:
    return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(strategy.params).items()}
