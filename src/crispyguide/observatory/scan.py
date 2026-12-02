"""Letting the machine look: does one thing tend to move before another?

Two searches, each with the same rule for what counts as found.

`leads` takes every gauge (its reading, and its change over three months), for the
market and for each sector, and asks whether it has gone before what came next:
the average stock's return over the following 3 and 12 months, a sector's return
against the average stock's, and what each style then paid.

`where` asks where an input pays: the return gap between the best and worst fifth
of stocks on one measure, among the stocks low on a second measure and among those
high on it. "Cheap stocks beat dear ones only where short interest is low" is a
relation of this kind.

The rule: a relation must show in the first half of its months (a t-statistic of
FOUND or more either way) and again, with the same sign, in the second (CONFIRMED
or more). Thousands of pairs are tried, so some pass by luck. How many is measured,
not assumed: the same search is run on scrambled data, each outcome shifted by years
against the things that might lead it, which breaks any real link and keeps every
series as smooth as it was. If the real search finds no more than the scrambled
ones, it found nothing.

The t-statistics allow for returns that overlap and for readings that change
slowly (Newey-West, with extra lags), and they are still too generous for a
reading that drifts for years: the scrambled searches are the honest yardstick.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import gauges as gauges_mod
from . import measures

FOUND = 2.5  # the t-statistic a relation needs in the first half of its months
CONFIRMED = 2.0  # and, with the same sign, in the second
MIN_MONTHS = 96  # months of both series for a pair to be tried
EXTRA_LAGS = 6  # lags allowed for beyond the months two returns share
CHANGE = 3  # months a gauge's change is taken over
SCRAMBLES = 20
WHERE_SCRAMBLES = 5  # each one sorts every stock again, so fewer of them
MIN_SHIFT = 24  # months, at least, that a scrambled outcome is moved by
HORIZONS = (3, 12)
WHERE_ON = ("log_mcap", "vol_3m", "shi_ratio", "mom_12_1", "earnings_yield", "leverage")
FIFTH, THIRD = 0.2, 1 / 3
MIN_STOCKS = 10  # in each corner of a "where" comparison, each month
LEADS = ["leads", "follows", "key", "months", "from", "t_first", "t_second", "t",
         "after_high", "after_low", "passes"]
WHERE = ["input", "split_on", "months", "from", "gap_low", "gap_high", "t_first", "t_second",
         "t", "passes", "what"]


def slope_t(x: np.ndarray, y: np.ndarray, lags: int) -> float:
    """The t-statistic of the slope of y on x, allowing for errors that run on for
    `lags` months (Newey-West)."""
    n = len(x)
    if n < 12:
        return float("nan")
    x = x - x.mean()
    spread = float(x @ x)
    if not spread > 0:
        return float("nan")
    slope = float(x @ (y - y.mean())) / spread
    moment = x * (y - y.mean() - slope * x)
    total = float(moment @ moment)
    for lag in range(1, min(lags, n - 1) + 1):
        total += 2 * (1 - lag / (lags + 1)) * float(moment[lag:] @ moment[:-lag])
    return slope / (np.sqrt(total) / spread) if total > 0 else float("nan")


def halves(x: np.ndarray, y: np.ndarray, lags: int) -> tuple[float, float, float]:
    """The slope's t in the first half of the months, the second, and all of them."""
    middle = len(x) // 2
    return (slope_t(x[:middle], y[:middle], lags), slope_t(x[middle:], y[middle:], lags),
            slope_t(x, y, lags))


def passes(first: float, second: float) -> bool:
    return bool(abs(first) >= FOUND and abs(second) >= CONFIRMED and first * second > 0)


@dataclass
class Series:
    """Something that might lead, or something that might follow."""

    key: str
    label: str
    values: pd.Series
    months: int = 0  # for an outcome: the months of return it is


def _predictors(held: gauges_mod.Gauges) -> list[Series]:
    out = []

    def add(key, label, values):
        values = values.dropna()
        if len(values) >= MIN_MONTHS:
            out.append(Series(key, label, values))
            out.append(Series(f"{key}|change", f"{label}, change over {CHANGE} months",
                              values.diff(CHANGE)))

    for g in gauges_mod.GAUGES:
        add(g.name, g.title, held.market[g.name])
    for sector in sorted(held.sectors.index.get_level_values("sector").unique()):
        part = held.sectors.xs(sector, level="sector")
        for g in gauges_mod.GAUGES:
            if g.sectors and g.name in part:
                add(f"{g.name}@{sector}", f"{g.title}, {sector}", part[g.name])
    return out


def _outcomes(held: gauges_mod.Gauges) -> dict[str, list[Series]]:
    """What might follow, by what it can be led by: "market" outcomes by any market
    gauge, a sector's by that sector's gauges."""
    out: dict[str, list[Series]] = {"market": []}
    for months in HORIZONS:
        span = "year" if months == 12 else f"{months} months"
        out["market"].append(Series(f"ahead_{months}m", f"the average stock over the next {span}",
                                    held.market[f"ahead_{months}m"], months))
        for style in gauges_mod.STYLES:
            title = gauges_mod.BY_NAME[f"paid_{style}_{months}m"].title.split(",")[0].lower()
            # What a style paid over the past n months, read n months later.
            ahead = held.market[f"paid_{style}_{months}m"].shift(-months)
            out["market"].append(Series(f"{style}_{months}m", f"{title} over the next {span}",
                                        ahead, months))
    for sector in sorted(held.sectors.index.get_level_values("sector").unique()):
        part = held.sectors.xs(sector, level="sector")
        out[sector] = [
            Series(f"ahead_{months}m@{sector}",
                   f"{sector} against the average stock over the next "
                   + ("year" if months == 12 else f"{months} months"),
                   part[f"ahead_{months}m"], months) for months in HORIZONS]
    return out


def _pairs(held: gauges_mod.Gauges):
    outcomes = _outcomes(held)
    for x in _predictors(held):
        sector = x.key.split("|")[0].partition("@")[2]
        for y in outcomes.get(sector or "market", []):
            both = pd.concat([x.values.rename("x"), y.values.rename("y")], axis=1).dropna()
            if len(both) >= MIN_MONTHS:
                yield x, y, both


def leads(held: gauges_mod.Gauges, scrambles: int = SCRAMBLES, seed: int = 0) -> dict:
    """Every pair tried, the ones that pass, and how many pass on scrambled data."""
    rng = np.random.default_rng(seed)
    rows, chance = [], np.zeros(scrambles, dtype=int)
    for x, y, both in _pairs(held):
        xs, ys = both["x"].to_numpy(dtype=float), both["y"].to_numpy(dtype=float)
        lags = y.months - 1 + EXTRA_LAGS
        first, second, whole = halves(xs, ys, lags)
        high, low = xs >= np.quantile(xs, 1 - THIRD), xs <= np.quantile(xs, THIRD)
        rows.append({"leads": x.label, "follows": y.label, "key": f"{x.key} > {y.key}",
                     "months": len(both), "from": str(both.index[0].date()),
                     "t_first": first, "t_second": second, "t": whole,
                     "after_high": float(ys[high].mean()), "after_low": float(ys[low].mean()),
                     "passes": passes(first, second)})
        if len(xs) > 2 * MIN_SHIFT:
            for k in range(scrambles):
                shifted = np.roll(ys, int(rng.integers(MIN_SHIFT, len(xs) - MIN_SHIFT)))
                a, b, _ = halves(xs, shifted, lags)
                chance[k] += passes(a, b)
    table = pd.DataFrame(rows, columns=LEADS)
    return {"table": table, "tried": len(table),
            "passed": int(table["passes"].sum()) if len(table) else 0,
            "by_chance": float(chance.mean()) if scrambles else None,
            "by_chance_most": int(chance.max()) if scrambles else None}


# ---------------------------------------------------------------- where an input pays


def where(panel: measures.Panel, inputs: list[str] | None = None, on=WHERE_ON,
          scrambles: int = WHERE_SCRAMBLES, seed: int = 0) -> dict:
    """For each input and each measure to split on: the next month's return of the
    input's best fifth less its worst, among the stocks in the low third of the split
    and among those in the high third, month by month. A relation is the difference
    between the two, found in the first half of the months and confirmed in the second.
    Scrambling here deals the split out afresh among each month's stocks, so that high
    and low on it mean nothing."""
    from ..ml import features

    inputs = [n for n in (inputs or features.production()) if n in panel.names]
    on = [n for n in on if n in panel.names]
    frame = panel.frame(["date", "forward_return", *dict.fromkeys([*inputs, *on])])
    frame = frame[frame["forward_return"].notna()]
    by_date = frame.groupby("date")
    rank = {name: by_date[name].rank(pct=True) for name in dict.fromkeys([*inputs, *on])}
    rng = np.random.default_rng(seed)
    rows, chance = [], np.zeros(scrambles, dtype=int)
    catalogue = measures.catalogue()
    # Each split dealt out afresh within each month, once per scramble.
    order = np.lexsort((rng.random(len(frame)), frame["date"].to_numpy()))
    dealt = {}
    for b in on:
        for k in range(scrambles):
            again = np.lexsort((rng.random(len(frame)), frame["date"].to_numpy()))
            moved = np.empty(len(frame))
            moved[order] = rank[b].to_numpy()[again]
            dealt[b, k] = pd.Series(moved, index=frame.index)

    def gap(best, worst, part):
        a = frame["forward_return"].where(best & part)
        b = frame["forward_return"].where(worst & part)
        counted = (a.groupby(frame["date"]).count() >= MIN_STOCKS) & (
            b.groupby(frame["date"]).count() >= MIN_STOCKS)
        return (a.groupby(frame["date"]).mean() - b.groupby(frame["date"]).mean()).where(counted)

    for a in inputs:
        best, worst = rank[a] > 1 - FIFTH, rank[a] <= FIFTH
        for b in on:
            if a == b:
                continue
            low = gap(best, worst, rank[b] <= THIRD)
            high = gap(best, worst, rank[b] > 1 - THIRD)
            both = pd.concat([low.rename("low"), high.rename("high")], axis=1).dropna()
            if len(both) < MIN_MONTHS:
                continue
            difference = (both["high"] - both["low"]).to_numpy()
            ones = np.ones(len(difference))
            first, second = _mean_t(difference[: len(ones) // 2]), _mean_t(
                difference[len(ones) // 2 :])
            rows.append({
                "input": a, "split_on": b, "months": len(both),
                "from": str(both.index[0].date()),
                "gap_low": float(both["low"].mean() * 12),
                "gap_high": float(both["high"].mean() * 12),
                "t_first": first, "t_second": second, "t": _mean_t(difference),
                "passes": passes(first, second),
                "what": f"{catalogue.get(a, a)}: best fifth less worst, where "
                        f"{catalogue.get(b, b).lower()} is high against where it is low"})
            for k in range(scrambles):
                split = dealt[b, k]
                pair = pd.concat([gap(best, worst, split <= THIRD).rename("low"),
                                  gap(best, worst, split > 1 - THIRD).rename("high")],
                                 axis=1).dropna()
                d = (pair["high"] - pair["low"]).to_numpy()
                chance[k] += passes(_mean_t(d[: len(d) // 2]), _mean_t(d[len(d) // 2 :]))
    table = pd.DataFrame(rows, columns=WHERE)
    return {"table": table, "tried": len(table),
            "passed": int(table["passes"].sum()) if len(table) else 0,
            "by_chance": float(chance.mean()) if scrambles else None,
            "by_chance_most": int(chance.max()) if scrambles else None}


def passed(table: pd.DataFrame) -> pd.DataFrame:
    """The rows of a search that passed, the strongest first."""
    kept = table.loc[table["passes"].astype(bool)]
    return kept.reindex(kept["t"].abs().sort_values(ascending=False).index)


def _mean_t(values: np.ndarray) -> float:
    values = values[~np.isnan(values)]
    if len(values) < 12 or not values.std() > 0:
        return float("nan")
    return float(values.mean() / values.std(ddof=1) * np.sqrt(len(values)))


def shapes(panel: measures.Panel) -> pd.DataFrame:
    """What the model learned about each input alone: the average place it gives stocks
    (0 worst, 1 best) in each tenth of the input, lowest to highest, on its
    out-of-sample rankings."""
    from ..ml import features

    inputs = [n for n in features.production() if n in panel.names]
    frame = panel.frame(["date", "model_score", *inputs])
    frame = frame[frame["model_score"].notna()]
    rows = []
    catalogue = measures.catalogue()
    for name in inputs:
        tenth = np.ceil(frame.groupby("date")[name].rank(pct=True) * 10).clip(1, 10)
        placed = frame.groupby(tenth)["model_score"].mean()
        if len(placed) < 10:
            continue
        row = {"input": name, "what": catalogue.get(name, name),
               **{f"d{int(k)}": float(v) for k, v in placed.items()}}
        row["range"] = float(placed.max() - placed.min())
        row["likes"] = ("high" if placed.idxmax() >= 9 and placed.idxmin() <= 2
                        else "low" if placed.idxmax() <= 2 and placed.idxmin() >= 9
                        else "the middle" if placed.idxmax() not in (1, 10)
                        else "the ends")
        rows.append(row)
    out = pd.DataFrame(rows, columns=["input", "what", *(f"d{k}" for k in range(1, 11)),
                                      "range", "likes"])
    return out.sort_values("range", ascending=False, ignore_index=True)


# ---------------------------------------------------------------- kept on disk


def folder(data_dir: Path) -> Path:
    return measures.folder(data_dir) / "scan"


def run(data, data_dir: Path) -> dict:
    """Both searches and the model's shapes, written to <data dir>/observatory/scan/."""
    held = gauges_mod.load(data, data_dir)
    panel = measures.panel(data, data_dir)
    led = leads(held)
    paid = where(panel)
    learned = shapes(panel)
    out = folder(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    led["table"].to_parquet(out / "leads.parquet", index=False)
    paid["table"].to_parquet(out / "where.parquet", index=False)
    learned.to_parquet(out / "shapes.parquet", index=False)
    summary = {"through": str(held.through.date()),
               "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "rule": {"found": FOUND, "confirmed": CONFIRMED, "scrambles": SCRAMBLES},
               **{name: {k: v for k, v in result.items() if k != "table"}
                  for name, result in (("leads", led), ("where", paid))}}
    (out / "scan.json").write_text(json.dumps(summary, indent=1))
    return summary


def due(data_dir: Path, through: str) -> bool:
    """Whether a month has begun since the last scan: it is run once a month, so that
    "passed in the scans since" counts months of new data, not days."""
    try:
        last = json.loads((folder(data_dir) / "scan.json").read_text())["through"]
    except (OSError, ValueError, KeyError):
        return True
    return last[:7] < through[:7]


def record(data, data_dir: Path) -> tuple[dict, int]:
    """Scan, and keep what passed in the findings record. Returns the summary and how
    many relations are new."""
    from . import findings

    summary = run(data, data_dir)
    held = load(data_dir)
    new = sum(findings.note_relations(data_dir, kind, table, summary[kind], summary["through"])
              for kind, table in (("leads", held.leads), ("where", held.where)))
    return summary, new


@dataclass
class Scan:
    leads: pd.DataFrame
    where: pd.DataFrame
    shapes: pd.DataFrame
    summary: dict


def load(data_dir: Path) -> Scan:
    out = folder(data_dir)
    try:
        summary = json.loads((out / "scan.json").read_text())
    except (OSError, ValueError):
        raise ValueError("the scan hasn't been run yet: `cg scan --run` on the server") from None
    return Scan(pd.read_parquet(out / "leads.parquet"), pd.read_parquet(out / "where.parquet"),
                pd.read_parquet(out / "shapes.parquet"), summary)


def verdict(part: dict, what: str) -> str:
    """Whether a search found more than chance does, in a sentence."""
    passed, chance, most = part["passed"], part["by_chance"], part["by_chance_most"]
    text = (f"Of {part['tried']:,} {what} tried, {passed} passed: found in the first half of "
            f"their months and confirmed in the second.")
    if chance is None:
        return text
    text += (f" The same search on scrambled data passed {chance:.1f} on average, and "
             f"{most} at most.")
    if passed <= most:
        return text + " So this is no more than chance finds: read none of them as real."
    if passed <= 2 * max(chance, 1):
        return text + (" That is more than chance usually finds, but not by much: most of "
                       "them are probably luck.")
    return text + (f" That is well beyond chance, though about {chance:.0f} of them are "
                   "still expected to be luck, and nothing says which.")
