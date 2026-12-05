"""How stocks are connected, as their prices show it.

Two questions, asked of the stocks the models rank at the latest close:

- What moves together? Each stock's daily returns over the past year, with the
  market's part taken out, are compared with every sector's and with every other
  stock's. That says which sector a stock trades like (not always its own), which
  it traded like a year ago, which stocks are its closest company, and sorts the
  stocks into groups that move as one.
- What responds to what? Each stock's weekly returns over three years are set
  against six things at once: the market, the 10-year Treasury yield, the credit
  spread, oil, gold and the dollar. The answer is how far a typical week's move in
  each has gone with a move in the stock, the others held still.

Built with the panel and kept beside it in <data dir>/observatory/. `bets` answers
the first question for a set of holdings: how many separate bets they amount to.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..filings.trends import kmeans
from ..research.data import BENCHMARK, Dataset
from . import measures

log = logging.getLogger(__name__)

BUILD = 2
LONER = -1  # the group of a stock that moves with none
WINDOW = 252  # trading days of returns that "moves with" is measured over
MIN_DAYS = 200  # of them a stock needs
WEEKS = 156  # weekly returns that "responds to" is measured over
MIN_WEEKS = 100
GROUPS = 40  # groups the stocks are sorted into
MIN_FIT = 0.30  # correlation with a sector below which a stock trades like none
MARGIN = 0.10  # how much closer to another sector than its own, to say it trades unlike it
DRIVERS = {  # name: (title, what a typical week's move is a move of)
    "market": ("The market", "SPY's return"),
    "rates": ("Rates", "the change in the 10-year Treasury yield"),
    "credit": ("Credit spreads", "the change in the Baa bond spread over Treasuries"),
    "oil": ("Oil", "an oil fund's return (USO)"),
    "gold": ("Gold", "a gold fund's return (GLD)"),
    "dollar": ("The dollar", "a dollar fund's return (UUP)"),
}
FUNDS = {"market": BENCHMARK, "oil": "USO", "gold": "GLD", "dollar": "UUP"}


# ---------------------------------------------------------------- moving together


def _left(returns: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    """Each stock's daily returns less the market's part of them (days down, stocks
    across). Stocks with too few days are dropped; a missing day counts as no move."""
    enough = returns.notna().sum() >= min(MIN_DAYS, len(returns) * 0.8)
    r = returns.loc[:, enough]
    m = market.reindex(r.index).fillna(0.0)
    m = m - m.mean()
    centred = r - r.mean()
    beta = centred.mul(m, axis=0).sum() / float((m ** 2).sum() or 1.0)
    left = (centred - pd.DataFrame(np.outer(m, beta), index=r.index, columns=r.columns))
    return left.fillna(0.0)


def residuals(returns: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    """Each stock's daily returns with the market's part taken out, scaled so that the
    product of two rows is their correlation: one row a stock."""
    left = _left(returns, market)
    size = np.sqrt((left ** 2).sum())
    return (left.loc[:, size > 0] / size[size > 0]).T


def sector_fit(z: pd.DataFrame, sectors: pd.Series) -> pd.DataFrame:
    """Each stock's correlation with each sector's average move, the stock itself left
    out of its own sector's."""
    sectors = sectors.reindex(z.index)
    out = {}
    for sector, members in sectors.groupby(sectors).groups.items():
        total = z.loc[members].sum()
        count = len(members)
        fit = pd.Series(np.nan, index=z.index)
        if count >= 2:
            inside = z.index.isin(members)
            # Outside the sector: against its plain average.
            mean = total / count
            norm = float(np.sqrt((mean ** 2).sum())) or 1.0
            fit[~inside] = z.loc[~inside].to_numpy() @ mean.to_numpy() / norm
            # Inside: against the average of the others.
            rest = (total.to_numpy()[None, :] - z.loc[inside].to_numpy()) / (count - 1)
            norms = np.sqrt((rest ** 2).sum(axis=1))
            fit[inside] = (z.loc[inside].to_numpy() * rest).sum(axis=1) / np.where(
                norms > 0, norms, 1.0)
        out[sector] = fit
    return pd.DataFrame(out)


def _likes(fit: pd.DataFrame, sectors: pd.Series) -> pd.DataFrame:
    """Which sector each stock trades like, how well, and how well it fits its own."""
    like = fit.idxmax(axis=1)
    best = fit.max(axis=1)
    own = pd.Series([fit.at[t, s] if s in fit.columns else np.nan
                     for t, s in sectors.reindex(fit.index).items()], index=fit.index)
    return pd.DataFrame({"like": like.where(best >= MIN_FIT), "like_fit": best, "own_fit": own})


# ---------------------------------------------------------------- responding


def drivers(data: Dataset) -> pd.DataFrame:
    """The six things, week by week (weeks ending on Fridays): returns for the funds,
    changes in percentage points for the yield and the spread."""
    calendar = data.calendar
    out = {}
    funds = data.fund_prices(list(FUNDS.values()))
    for name, fund in FUNDS.items():
        if fund in funds and funds[fund].notna().sum() >= MIN_WEEKS * 4:
            out[name] = funds[fund].resample("W-FRI").last().pct_change(fill_method=None)
    rates = data.rates()
    if rates is not None:
        out["rates"] = rates["yield_10y"].resample("W-FRI").last().diff()
    if "macro" in data.version:
        held = set(data.query("SELECT DISTINCT series FROM macro")["series"])
        if "BAA10Y" in held:
            out["credit"] = data.macro("BAA10Y", max_age_days=10).resample("W-FRI").last().diff()
    if not out:
        return pd.DataFrame(index=pd.DatetimeIndex([]))
    frame = pd.DataFrame(out)
    frame = frame[[name for name in DRIVERS if name in frame]]
    return frame[frame.index <= calendar[-1] + pd.Timedelta(days=6)].iloc[-WEEKS:]


def respond(weekly: pd.DataFrame, moves: pd.DataFrame) -> pd.DataFrame:
    """Each column of `weekly` returns regressed on all the drivers at once. One row per
    column and driver: beta, effect (beta times a typical week's move, the driver's
    standard deviation), t and the weeks used."""
    columns = ["name", "driver", "beta", "effect", "t", "weeks"]
    moves = moves.dropna()
    if moves.empty or not len(moves.columns):
        return pd.DataFrame(columns=columns)
    spread = moves.std()
    rows = []
    for name in weekly.columns:
        both = pd.concat([weekly[name].rename("y"), moves], axis=1).dropna()
        if len(both) < MIN_WEEKS or len(both) <= len(moves.columns) + 2:
            continue
        x = np.column_stack([np.ones(len(both)), both[moves.columns].to_numpy()])
        y = both["y"].to_numpy()
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        left = y - x @ coef
        variance = float(left @ left) / (len(y) - x.shape[1])
        try:
            errors = np.sqrt(np.diag(variance * np.linalg.inv(x.T @ x)))
        except np.linalg.LinAlgError:
            continue
        for k, driver in enumerate(moves.columns, start=1):
            rows.append({"name": name, "driver": driver, "beta": float(coef[k]),
                         "effect": float(coef[k] * spread[driver]),
                         "t": float(coef[k] / errors[k]) if errors[k] > 0 else np.nan,
                         "weeks": len(both)})
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------- building


def build(data: Dataset, panel: measures.Panel) -> dict:
    """Everything the page needs, as tables: stocks, groups, what responds, and the
    scaled residual returns (for finding any stock's closest company)."""
    last = panel.dates[-1]
    now = panel.frame(["date", "ticker", "name", "sector", "marketcap"])
    now = now[now["date"] == last].drop(columns="date").set_index("ticker")
    described = data.query("SELECT ticker, any_value(industry) AS industry FROM tickers "
                           "GROUP BY ticker").set_index("ticker")["industry"]
    now["industry"] = described.reindex(now.index)
    prices = data.prices(list(now.index), "closeadj").loc[:last]
    market = data.fund_prices([BENCHMARK])[BENCHMARK].pct_change(fill_method=None)
    daily = prices.pct_change(fill_method=None)

    z = residuals(daily.iloc[-WINDOW:], market)
    likes = _likes(sector_fit(z, now["sector"]), now["sector"])
    stocks = now.join(likes, how="inner")
    if len(daily) >= 2 * WINDOW:
        earlier = residuals(daily.iloc[-2 * WINDOW : -WINDOW], market)
        before = _likes(sector_fit(earlier, now["sector"]), now["sector"])
        stocks["like_before"] = before["like"].reindex(stocks.index)
    else:
        stocks["like_before"] = None
    z = z.loc[stocks.index]
    labels, close, _ = kmeans(z.to_numpy(dtype=np.float32), min(GROUPS, max(len(z) // 8, 1)))
    # A stock too loosely tied to the nearest group's common move is in no group.
    stocks["group"], stocks["group_fit"] = np.where(close >= MIN_FIT, labels, LONER), close
    stocks["unlike"] = (stocks["like"].notna() & (stocks["like"] != stocks["sector"])
                        & (stocks["like_fit"] - stocks["own_fit"].fillna(-1) >= MARGIN))
    stocks["changed"] = (stocks["like"].notna() & stocks["like_before"].notna()
                         & (stocks["like"] != stocks["like_before"]))

    rows = []
    for number, members in stocks[stocks["group"] != LONER].groupby("group"):
        sectors = members["sector"].value_counts(normalize=True)
        industries = members["industry"].value_counts().head(3)
        largest = members.sort_values("marketcap", ascending=False).head(8)
        rows.append({"group": int(number), "stocks": len(members),
                     "sector": sectors.index[0], "sector_share": float(sectors.iloc[0]),
                     "industries": ", ".join(industries.index),
                     "fit": float(members["group_fit"].mean()),
                     "largest": ", ".join(largest.index)})
    groups = pd.DataFrame(rows, columns=["group", "stocks", "sector", "sector_share",
                                         "industries", "fit", "largest"])
    groups = groups.sort_values("fit", ascending=False, ignore_index=True)

    moves = drivers(data)
    weekly = prices.resample("W-FRI").last().pct_change(fill_method=None).reindex(moves.index)
    weekly = weekly.reindex(columns=stocks.index)
    by_stock = respond(weekly, moves).assign(kind="stock")
    by_sector = respond(weekly.T.groupby(stocks["sector"]).mean().T, moves).assign(kind="sector")
    responds = pd.concat([by_sector, by_stock], ignore_index=True)
    typical = {name: float(v) for name, v in moves.std().items()}
    return {"stocks": stocks.reset_index(), "groups": groups, "responds": responds,
            "z": z.to_numpy(dtype=np.float32),
            "meta": {"through": str(last.date()), "typical": typical,
                     "weeks": int(len(moves)), "days": int(min(WINDOW, len(daily)))}}


@dataclass
class Links:
    stocks: pd.DataFrame  # one row a ranked stock, in the order of z's rows
    groups: pd.DataFrame
    responds: pd.DataFrame  # kind (sector or stock), name, driver, beta, effect, t, weeks
    z: np.ndarray  # scaled residual returns: the product of two rows is their correlation
    meta: dict


def _stamp(data: Dataset) -> dict:
    return {"panel": measures.stamp(data), "build": BUILD}


def refresh(data: Dataset, data_dir: Path, force: bool = False) -> bool:
    folder = measures.folder(data_dir)
    meta = folder / "links.json"
    rebuilt = measures.refresh(data, data_dir)
    if not force and not rebuilt and meta.exists():
        try:
            if json.loads(meta.read_text()).get("stamp") == _stamp(data):
                return False
        except (OSError, ValueError):
            pass
    made = build(data, measures.panel(data, data_dir))
    for name in ("stocks", "groups", "responds"):
        tmp = folder / f"links-{name}.{os.getpid()}.tmp"
        made[name].to_parquet(tmp, index=False)
        os.replace(tmp, folder / f"links-{name}.parquet")
    tmp = folder / f"links-z.{os.getpid()}.tmp.npy"
    np.save(tmp, made["z"])
    os.replace(tmp, folder / "links-z.npy")
    meta.write_text(json.dumps({"stamp": _stamp(data), **made["meta"]}, indent=1))
    log.info("observatory links rebuilt: %s stocks in %s groups", len(made["stocks"]),
             len(made["groups"]))
    return True


def ready(data: Dataset, data_dir: Path) -> bool:
    try:
        held = json.loads((measures.folder(data_dir) / "links.json").read_text())
    except (OSError, ValueError):
        return False
    return held.get("stamp") == _stamp(data) and measures.ready(data, data_dir) is not None


def load(data: Dataset, data_dir: Path) -> Links:
    refresh(data, data_dir)
    folder = measures.folder(data_dir)
    return Links(pd.read_parquet(folder / "links-stocks.parquet"),
                 pd.read_parquet(folder / "links-groups.parquet"),
                 pd.read_parquet(folder / "links-responds.parquet"),
                 np.load(folder / "links-z.npy"), json.loads((folder / "links.json").read_text()))


# ---------------------------------------------------------------- reading them


def peers(links: Links, ticker: str, count: int = 10) -> pd.DataFrame:
    """The stocks whose moves, the market's part aside, were most like this one's."""
    stocks = links.stocks
    where = stocks.index[stocks["ticker"] == ticker]
    if not len(where):
        raise ValueError(f"{ticker} isn't among the {len(stocks):,} stocks ranked at "
                         f"{links.meta['through']}")
    close = links.z @ links.z[where[0]]
    order = [k for k in np.argsort(-close) if k != where[0]][:count]
    return stocks.iloc[order][["ticker", "name", "sector", "industry"]].assign(
        correlation=close[order])


def one(links: Links, ticker: str) -> dict:
    """One stock: where it sits, its closest company, and what it responds to."""
    ticker = ticker.upper()
    near = peers(links, ticker)
    row = links.stocks[links.stocks["ticker"] == ticker].iloc[0].to_dict()
    responds = links.responds[(links.responds["kind"] == "stock")
                              & (links.responds["name"] == ticker)]
    group = links.groups[links.groups["group"] == row["group"]]
    return {"row": row, "peers": near, "responds": responds.drop(columns=["kind", "name"]),
            "group": group.iloc[0].to_dict() if len(group) else None}


def sector_responses(links: Links) -> pd.DataFrame:
    """Sectors down the side, the six things across: the move that went with a typical
    week's move in each (and its t, in columns named t_...)."""
    r = links.responds[links.responds["kind"] == "sector"]
    effect = r.pivot(index="name", columns="driver", values="effect")
    t = r.pivot(index="name", columns="driver", values="t").add_prefix("t_")
    order = [d for d in DRIVERS if d in effect.columns]
    return effect[order].join(t[[f"t_{d}" for d in order]]).rename_axis("sector").reset_index()


def most(links: Links, driver: str, count: int = 15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The stocks that have gone most with a driver, and most against it, among those
    whose link to it stands out from chance (a t of 2 or more either way)."""
    if driver not in DRIVERS:
        raise ValueError(f"the drivers are {', '.join(DRIVERS)}")
    r = links.responds[(links.responds["kind"] == "stock") & (links.responds["driver"] == driver)
                       & (links.responds["t"].abs() >= 2)]
    r = r.merge(links.stocks[["ticker", "name", "sector"]], left_on="name", right_on="ticker",
                suffixes=("_", ""))[["ticker", "name", "sector", "effect", "t"]]
    return (r[r["effect"] > 0].sort_values("effect", ascending=False).head(count),
            r[r["effect"] < 0].sort_values("effect").head(count))


def describe(links: Links, ticker: str) -> list[str]:
    """One stock's connections in sentences."""
    found = one(links, ticker)
    row, group = found["row"], found["group"]
    days = links.meta["days"]
    lines = [f"{row['ticker']} ({row['name']}, {row['sector']}): over the past {days} trading "
             f"days, with the market's part taken out, "]
    if isinstance(row["like"], str):
        own = ("its own sector" if row["like"] == row["sector"]
               else f"{row['like']}, not its own sector (correlation {row['like_fit']:.2f} "
                    f"against {row['own_fit']:.2f})")
        lines[0] += f"it has traded most like {own}."
    else:
        lines[0] += "it has traded like no sector in particular."
    before = row.get("like_before")
    if isinstance(before, str) and isinstance(row["like"], str) and before != row["like"]:
        lines.append(f"A year earlier it traded most like {before}.")
    if group is None or group["stocks"] < 2:  # a group of one is the stock alone
        lines.append("It moves with no group of stocks in particular.")
    else:
        lines.append(f"It sits in a group of {group['stocks']} stocks that move together, "
                     f"mostly {group['sector']} ({group['sector_share']:.0%}): "
                     f"{group['industries']}. The largest: {group['largest']}.")
    near = found["peers"].head(5)
    lines.append("Closest company: " + ", ".join(
        f"{r.ticker} ({r.correlation:.2f})" for r in near.itertuples()) + ".")
    told = [f"{DRIVERS[r.driver][0].lower()} {r.effect:+.1%} (t {r.t:.1f})"
            for r in found["responds"].itertuples() if abs(r.t) >= 2 and r.driver != "market"]
    if len(found["responds"]):
        weeks = int(found["responds"]["weeks"].iloc[0])
        lines.append(f"Over {weeks} weeks, a typical week's rise in each has gone with a move "
                     "in the stock of: " + (", ".join(told) if told else "nothing that "
                     "stands out from chance, beyond the market itself") + ".")
    return lines


# ---------------------------------------------------------------- a set of holdings


def bets(data: Dataset, weights: pd.Series, as_of=None) -> dict | None:
    """How many separate bets a set of holdings amounts to, the market's part aside.

    The number is how many unrelated holdings of equal risk would be as diversified:
    the square of the holdings' summed risk over the variance they have together,
    risk being each one's weight times the size of its moves apart from the market.
    Twenty stocks that all move together are one bet; twenty unrelated ones of equal
    risk are twenty. Also returns the sets of holdings whose moves apart from the
    market correlate above 0.5 with another's."""
    weights = weights[weights > 0]
    if len(weights) < 2:
        return None
    prices = data.prices(list(weights.index), "closeadj")
    if as_of is not None:
        prices = prices.loc[:as_of]
    daily = prices.pct_change(fill_method=None).iloc[-WINDOW:]
    market = data.fund_prices([BENCHMARK])[BENCHMARK].pct_change(fill_method=None)
    left = _left(daily, market)
    size = np.sqrt((left ** 2).sum())
    held = [s for s in weights.index if s in left.columns and size[s] > 0]
    if len(held) < 2:
        return None
    z = (left[held] / size[held]).T.to_numpy()
    corr = z @ z.T
    risk = (weights[held] / weights[held].sum()).to_numpy() * left[held].std().to_numpy()
    together = float(risk @ corr @ risk)
    if not together > 0:
        return None
    count = float(risk.sum() ** 2 / together)
    # Holdings joined by a correlation above a half, however long the chain.
    joined = {s: {s} for s in held}
    for a in range(len(held)):
        for b in range(a + 1, len(held)):
            if corr[a, b] >= 0.5:
                merged = joined[held[a]] | joined[held[b]]
                for s in merged:
                    joined[s] = merged
    sets = sorted({frozenset(s) for s in joined.values() if len(s) > 1}, key=len, reverse=True)
    return {"holdings": len(held), "bets": count,
            "together": [sorted(s, key=lambda t: (-weights[t], t)) for s in sets],
            "weight_together": [float(weights[list(s)].sum() / weights[held].sum())
                                for s in sets]}
