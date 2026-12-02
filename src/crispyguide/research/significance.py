"""How sure a backtest result is.

One history gives one number. These ask what else the same strategy could
plausibly have produced:

- bootstrap(): reshuffle the daily returns in blocks about a month long, a
  couple of thousand times, keeping each day's strategy, SPY and T-bill returns
  together. The spread of each statistic over the reshuffles is its 95% range,
  and the share of reshuffles in which the strategy beat SPY says how much to
  read into its having done so once.
- alpha(): the return left after allowing for the strategy's exposure to SPY
  (its beta), with a t-statistic that allows for autocorrelation.
- factor_alpha(): the same after allowing for the six standard factors as well
  (size, value, profitability, investment, momentum): is the edge more than a
  lean towards tilts an index fund sells cheaply?
- best_of_many(): for a sweep of variants, the chance that each would look as
  good as it does if none had any edge. The best of hundreds always looks good,
  so each variant is compared with the best that luck alone produces across the
  whole set, in reshuffles that keep the variants' returns together (they are
  highly correlated, which a simple count of trials would ignore).

Blocks rather than single days, because volatility clusters and returns are a
little autocorrelated; block lengths vary (the stationary bootstrap).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252
MIN_FACTOR_DAYS = 252  # under a year of days, factor loadings say nothing useful
FACTOR_NAMES = {"mkt_rf": "market", "smb": "size", "hml": "value", "rmw": "profitability",
                "cma": "investment", "mom": "momentum"}  # the market first
RESAMPLES = 2000
DAILY_BLOCK = 21  # mean block length, in days
MONTHLY_BLOCK = 3  # and in months
LEVEL = 0.95


def blocks(n: int, resamples: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Row numbers for `resamples` reshuffles of n periods: each continues from the
    period before with probability 1 - 1/mean_block, and otherwise jumps to a random
    one, wrapping round the end."""
    jump = rng.random((resamples, n)) < 1.0 / mean_block
    jump[:, 0] = True
    position = np.arange(n)
    last_jump = np.maximum.accumulate(np.where(jump, position, 0), axis=1)
    starts = rng.integers(0, n, size=(resamples, n))
    return (np.take_along_axis(starts, last_jump, axis=1) + position - last_jump) % n


def _chunks(resamples: int, cells_per_resample: int, budget: int = 4_000_000):
    """Split the resamples so no intermediate array has more than about `budget` cells."""
    size = max(1, min(resamples, budget // max(cells_per_resample, 1)))
    for start in range(0, resamples, size):
        yield min(size, resamples - start)


@dataclass
class Confidence:
    resamples: int
    block_days: int
    intervals: dict[str, tuple[float, float]]  # each statistic's 95% range
    beats_spy_return: float  # share of reshuffled histories with a higher return than SPY
    beats_spy_sharpe: float  # and with a higher Sharpe ratio
    alpha: float  # a year, after allowing for beta
    beta: float
    alpha_t: float

    def as_dict(self) -> dict:
        d = asdict(self)
        d["intervals"] = {k: [float(a), float(b)] for k, (a, b) in self.intervals.items()}
        return d


def _regress(design: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares coefficients and their t-statistics, with Newey-West standard
    errors (they allow for autocorrelation and for volatility that clusters)."""
    n = len(y)
    inverse = np.linalg.pinv(design.T @ design)
    coef = inverse @ design.T @ y
    scores = design * (y - design @ coef)[:, None]
    lags = int(4 * (n / 100) ** (2 / 9))
    middle = scores.T @ scores
    for lag in range(1, lags + 1):
        cross = scores[lag:].T @ scores[:-lag]
        middle += (1 - lag / (lags + 1)) * (cross + cross.T)
    variance = np.diag(inverse @ middle @ inverse)
    t = np.array([c / math.sqrt(v) if v > 0 else math.nan for c, v in zip(coef, variance)])
    return coef, t


def alpha(daily: pd.DataFrame) -> tuple[float, float, float]:
    """(alpha a year, beta, alpha's t-statistic) from regressing the strategy's daily
    return over T-bills on SPY's. The t-statistic uses Newey-West standard errors."""
    y = (daily["strategy"] - daily["risk_free"]).to_numpy()
    x = (daily["benchmark"] - daily["risk_free"]).to_numpy()
    coef, t = _regress(np.column_stack([np.ones(len(y)), x]), y)
    return float(coef[0] * TRADING_DAYS), float(coef[1]), float(t[0])


def factor_alpha(daily: pd.DataFrame, factors: pd.DataFrame | None) -> dict | None:
    """What is left of a strategy's return after its lean towards the standard
    factors. `factors` holds each factor's daily return and `rf`, the T-bill's
    (Dataset.factor_returns()).

    Returns alpha a year and its t-statistic, each factor's loading and
    t-statistic, the share of the strategy's daily moves the factors explain,
    and, for a like-for-like comparison, the alpha after the market factor
    alone over the same days. The days are those both have: the factor files
    run a month or two behind. None without a year of them.
    """
    if factors is None:
        return None
    names = [c for c in FACTOR_NAMES if c in factors.columns]
    both = daily[["strategy"]].join(factors, how="inner").dropna()
    if len(both) < MIN_FACTOR_DAYS:
        return None
    y = (both["strategy"] - both["rf"]).to_numpy()
    design = np.column_stack([np.ones(len(y)), both[names].to_numpy()])
    coef, t = _regress(design, y)
    left = y - design @ coef
    market, market_t = _regress(design[:, :2], y)
    return {
        "from": str(both.index[0].date()), "to": str(both.index[-1].date()), "days": len(both),
        "alpha": float(coef[0] * TRADING_DAYS), "alpha_t": float(t[0]),
        "market_alpha": float(market[0] * TRADING_DAYS), "market_alpha_t": float(market_t[0]),
        "loadings": {name: float(c) for name, c in zip(names, coef[1:])},
        "loading_t": {name: float(v) for name, v in zip(names, t[1:])},
        "explained": float(1 - left.var() / y.var()) if y.var() > 0 else math.nan,
    }


def bootstrap(daily: pd.DataFrame, resamples: int = RESAMPLES, block: int = DAILY_BLOCK,
              seed: int = 0) -> Confidence:
    """Ranges for a backtest's headline statistics. `daily` has strategy, benchmark and
    risk_free daily returns, as a backtest result does."""
    s = daily["strategy"].to_numpy()
    b = daily["benchmark"].to_numpy()
    f = daily["risk_free"].to_numpy()
    n = len(s)
    years = max((daily.index[-1] - daily.index[0]).days / 365.25, 1 / TRADING_DAYS)
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("cagr", "sharpe", "drawdown", "excess", "sharpe_gap")}

    def annual(r):
        return np.expm1(np.log1p(r).sum(axis=1) / years)

    def sharpe(r):
        sd = r.std(axis=1, ddof=1)
        return np.divide(r.mean(axis=1), sd, out=np.zeros(len(r)), where=sd > 0) \
            * math.sqrt(TRADING_DAYS)

    for size in _chunks(resamples, n):
        rows = blocks(n, size, block, rng)
        rs, rb, rf = s[rows], b[rows], f[rows]
        equity = np.cumprod(1 + rs, axis=1)
        out["cagr"].append(annual(rs))
        out["sharpe"].append(sharpe(rs - rf))
        out["drawdown"].append((equity / np.maximum.accumulate(equity, axis=1) - 1).min(axis=1))
        out["excess"].append(annual(rs) - annual(rb))
        out["sharpe_gap"].append(sharpe(rs - rf) - sharpe(rb - rf))
    got = {k: np.concatenate(v) for k, v in out.items()}
    tail = (1 - LEVEL) / 2

    def interval(values):
        low, high = np.quantile(values, [tail, 1 - tail])
        return float(low), float(high)

    a, beta, t = alpha(daily)
    return Confidence(
        resamples=resamples, block_days=block,
        intervals={"CAGR": interval(got["cagr"]), "Sharpe ratio": interval(got["sharpe"]),
                   "Max drawdown": interval(got["drawdown"]),
                   "CAGR over SPY": interval(got["excess"]),
                   "Sharpe ratio over SPY": interval(got["sharpe_gap"])},
        beats_spy_return=float((got["excess"] > 0).mean()),
        beats_spy_sharpe=float((got["sharpe_gap"] > 0).mean()),
        alpha=a, beta=beta, alpha_t=t)


def monthly(daily_returns: pd.DataFrame | pd.Series):
    """Compound daily returns into calendar months."""
    return (1 + daily_returns).resample("ME").prod() - 1


def market_adjusted(returns: pd.DataFrame, benchmark: pd.Series,
                    risk_free: pd.Series) -> pd.DataFrame:
    """Each column's return over T-bills, less its beta times SPY's: what's left is
    its alpha plus noise. Its mean is the alpha per period."""
    y = returns.sub(risk_free, axis=0)
    x = benchmark - risk_free
    beta = y.apply(lambda col: col.cov(x)) / x.var()
    return y - np.outer(x.to_numpy(), beta.to_numpy())


def best_of_many(edge: pd.DataFrame, resamples: int = RESAMPLES, block: float = MONTHLY_BLOCK,
                 seed: int = 0) -> pd.DataFrame:
    """For each column of per-period edge (market-adjusted returns, say): its mean, its
    t-statistic, the p-value it would have alone, and its p-value given that it's one
    of many (`adjusted_p`): how often the best of all columns does at least this well
    in reshuffled histories where no column has any edge.
    """
    x = edge.to_numpy(dtype=float)
    periods, columns = x.shape
    mean = x.mean(axis=0)
    sd = x.std(axis=0, ddof=1)
    root = math.sqrt(periods)
    t = np.divide(mean * root, sd, out=np.zeros(columns), where=sd > 0)
    rng = np.random.default_rng(seed)
    best, alone = [], np.zeros(columns)
    for size in _chunks(resamples, periods * columns, budget=30_000_000):
        rows = blocks(periods, size, block, rng)
        sample = x[rows]  # resamples x periods x columns
        sample_sd = sample.std(axis=1, ddof=1)
        # Centred on the observed mean: the reshuffles show what luck does to a column
        # whose true edge is zero.
        shuffled = np.divide((sample.mean(axis=1) - mean) * root, sample_sd,
                             out=np.zeros_like(sample_sd), where=sample_sd > 0)
        best.append(shuffled.max(axis=1))
        alone += (shuffled >= t).sum(axis=0)
    best = np.concatenate(best)
    adjusted = (1 + (best[:, None] >= t[None, :]).sum(axis=0)) / (resamples + 1)
    return pd.DataFrame({"mean": mean, "t": t, "p_alone": (1 + alone) / (resamples + 1),
                         "adjusted_p": adjusted}, index=edge.columns)


def describe(confidence: dict) -> list[str]:
    """A backtest's confidence in plain sentences, for the command line and Ask."""
    i = confidence["intervals"]
    return [
        f"95% ranges from {confidence['resamples']:,} reshuffles of the history in blocks of "
        f"about {confidence['block_days']} days: CAGR {i['CAGR'][0]:.1%} to {i['CAGR'][1]:.1%}, "
        f"Sharpe ratio {i['Sharpe ratio'][0]:.2f} to {i['Sharpe ratio'][1]:.2f}, max drawdown "
        f"{i['Max drawdown'][0]:.0%} to {i['Max drawdown'][1]:.0%}.",
        f"Against SPY: CAGR {i['CAGR over SPY'][0]:+.1%} to {i['CAGR over SPY'][1]:+.1%} a "
        f"year. It beat SPY's return in {confidence['beats_spy_return']:.0%} of the reshuffles "
        f"and its Sharpe ratio in {confidence['beats_spy_sharpe']:.0%}; a dependable edge "
        "would manage 95% or more.",
        f"Alpha, after allowing for its beta of {confidence['beta']:.2f}: "
        f"{confidence['alpha']:+.1%} a year, t-statistic {confidence['alpha_t']:.1f} "
        "(above 2 is conventionally significant).",
        *describe_factors(confidence.get("factors")),
    ]


def describe_factors(factors: dict | None) -> list[str]:
    """The factor attribution in a sentence or two; nothing without one."""
    if not factors:
        return []
    names = [FACTOR_NAMES.get(name, name) for name in factors["loadings"]]
    leans = ", ".join(f"{FACTOR_NAMES.get(name, name)} {value:+.2f}"
                      for name, value in factors["loadings"].items())
    return [
        f"Alpha after the {len(names)} standard factors ({', '.join(names)}), "
        f"{factors['from'][:7]} to {factors['to'][:7]}: {factors['alpha']:+.1%} a year, "
        f"t-statistic {factors['alpha_t']:.1f}; after the market alone over the same days, "
        f"{factors['market_alpha']:+.1%}, t-statistic {factors['market_alpha_t']:.1f}.",
        f"Its leans (the return it picks up per unit of each factor's): {leans}. Together "
        f"they explain {factors['explained']:.0%} of its daily moves.",
    ]
