"""What followed when a condition was met.

At each month end, the ranked stocks that meet the condition are set against the
ones that don't, over the 1, 3, 6 and 12 months that follow. Returns are the ones
a person could have had: bought at the close after the month end, as the
backtester trades. Three comparisons, each a monthly series with a t-statistic:

- against the rest: the average return of the stocks that met it, less that of
  those that didn't;
- against comparable stocks: each stock that met it less the stocks of its sector
  and size (a third of that month's stocks) that didn't, so the gap isn't just
  "small companies" or "energy";
- against stocks the model scored alike (the same fifth of its ranking): what the
  condition says that the model's inputs don't already.

A month counts only when at least MIN_STOCKS stocks met the condition and as many
didn't. Returns over several months share months with their neighbours, and the
t-statistics allow for it (Newey-West). The result is also given for each half of
its months and for small, mid-sized and large companies: a pattern worth keeping
shows in more than one of them.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..ml.train import t_stat
from . import expression
from .measures import HORIZONS, Panel, returns_columns

MIN_STOCKS = 5  # meeting the condition, and not, for a month to count
THIN_MONTHS = 24  # fewer months than this is too little to lean on
FIFTHS = 5  # groups of the model's ranking for "scored alike"
THIRDS = 3  # size groups for "comparable"
SIZES = (("under $2bn", 0.0, 2_000.0), ("$2bn to $10bn", 2_000.0, 10_000.0),
         ("$10bn and over", 10_000.0, math.inf))


@dataclass(frozen=True)
class Spec:
    """A question put to the panel."""

    condition: str
    among: str = ""  # keep to stocks meeting this: both those compared and compared with
    entered: bool = False  # count a stock only in the month it starts to meet the condition
    horizon: int = 3  # the months of return the headline, halves and sizes are for
    since: str | None = None  # first and last month ends to use
    until: str | None = None

    def key(self) -> str:
        """The same for every way of asking the same thing, whatever the horizon or dates."""
        among = expression.normalise(self.among) if self.among.strip() else ""
        text = json.dumps([expression.normalise(self.condition), among, bool(self.entered)])
        return hashlib.sha1(text.encode()).hexdigest()[:16]


@dataclass
class Result:
    spec: Spec
    horizons: pd.DataFrame  # one row per horizon
    halves: pd.DataFrame  # the headline horizon, in each half of its months
    sizes: pd.DataFrame  # the headline horizon, by company size
    monthly: pd.DataFrame  # date, met, rest, gap (1-month), comparable
    latest: pd.DataFrame  # the stocks meeting it at the last month end or close
    summary: dict

    def record(self) -> dict:
        """The result as plain data, for the findings record."""
        def rows(frame):
            return json.loads(frame.to_json(orient="records", date_format="iso"))
        return {"spec": asdict(self.spec), "summary": self.summary,
                "horizons": rows(self.horizons), "halves": rows(self.halves),
                "sizes": rows(self.sizes)}


def p_value(t: float | None) -> float | None:
    """How often chance alone gives a t-statistic this far from zero."""
    if t is None or t != t:
        return None
    return math.erfc(abs(t) / math.sqrt(2))


def best_of(p: float | None, looks: int) -> float | None:
    """The chance that the best of `looks` unrelated conditions looks this good. Conditions
    tried one after another are usually related, so this is an upper limit."""
    if p is None:
        return None
    return 1 - (1 - p) ** max(looks, 1)


def _gaps(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Per month: stocks that met the condition and didn't, their returns, and the three
    gaps (missing where too few stocks, or no model score)."""
    f = frame[frame[column].notna()]
    on = f["met"]
    met, rest = f[on], f[~on]
    out = pd.DataFrame({"met": met.groupby("date").size(), "rest": rest.groupby("date").size()})
    out = out.reindex(sorted(f["date"].unique())).fillna(0).astype(int)
    out["met_return"] = met.groupby("date")[column].mean()
    out["rest_return"] = rest.groupby("date")[column].mean()
    enough = (out["met"] >= MIN_STOCKS) & (out["rest"] >= MIN_STOCKS)
    out["gap"] = (out["met_return"] - out["rest_return"]).where(enough)

    cells = rest.groupby(["date", "sector", "third"], observed=True)[column].agg(["mean", "count"])
    joined = met.join(cells, on=["date", "sector", "third"])
    fallback = met["date"].map(out["rest_return"])
    bench = joined["mean"].where(joined["count"] >= MIN_STOCKS, fallback)
    out["comparable"] = (met[column] - bench).groupby(met["date"]).mean().where(enough)

    scored = rest[rest["fifth"].notna()]
    cells = scored.groupby(["date", "fifth"])[column].agg(["mean", "count"])
    known = met[met["fifth"].notna()]
    joined = known.join(cells, on=["date", "fifth"])
    usable = joined["count"] >= MIN_STOCKS
    alike = (known[column] - joined["mean"])[usable].groupby(known.loc[usable, "date"]).mean()
    seen = known[usable].groupby("date").size()
    out["alike"] = alike.where(seen >= MIN_STOCKS).reindex(out.index).where(enough)
    return out.rename_axis("date")


def _stats(gap: pd.Series, months: int) -> dict:
    gap = gap.dropna()
    if gap.empty:
        return {"months": 0, "a_year": None, "t": None, "ahead": None}
    return {"months": len(gap), "a_year": float(gap.mean() * 12 / months),
            "t": t_stat(gap, overlap=months - 1), "ahead": float((gap > 0).mean())}


def _row(gaps: pd.DataFrame, months: int) -> dict:
    counted = gaps[gaps["gap"].notna()]
    plain = _stats(gaps["gap"], months)
    row = {"months": plain["months"]}
    if counted.empty:
        return {**row, "stocks": None, "share": None, "met_return": None, "rest_return": None,
                "gap": None, "t": None, "ahead": None, "comparable": None,
                "comparable_t": None, "alike": None, "alike_t": None, "alike_months": 0}
    comparable, alike = _stats(gaps["comparable"], months), _stats(gaps["alike"], months)
    return {
        **row,
        "stocks": float(counted["met"].mean()),
        "share": float((counted["met"] / (counted["met"] + counted["rest"])).mean()),
        "met_return": float(counted["met_return"].mean() * 12 / months),
        "rest_return": float(counted["rest_return"].mean() * 12 / months),
        "gap": plain["a_year"], "t": plain["t"], "ahead": plain["ahead"],
        "comparable": comparable["a_year"], "comparable_t": comparable["t"],
        "alike": alike["a_year"], "alike_t": alike["t"], "alike_months": alike["months"],
    }


def _day(value) -> str:
    return str(pd.Timestamp(value).date())


def run(panel: Panel, spec: Spec) -> Result:
    """Answer one question. Raises ValueError for a condition that can't be read."""
    if spec.horizon not in HORIZONS:
        raise ValueError(f"the horizon is one of {', '.join(map(str, HORIZONS))} months")
    table = panel.table()
    met = expression.evaluate(spec.condition, table)
    inside = (expression.evaluate(spec.among, table) if spec.among.strip()
              else pd.Series(True, index=met.index))
    if spec.entered:
        # A stock ranked the month before that didn't meet it then: its first month.
        before = expression.earlier(table, met.astype(float), 1)
        met = met & (before == 0)
    columns = returns_columns()
    frame = pd.DataFrame({
        "date": table.date, "ticker": table.ticker, "met": met & inside,
        "sector": panel.column("sector"), "marketcap": panel.column("marketcap"),
        **{column: panel.column(column) for column in columns.values()}})
    score = (panel.column("model_score") if "model_score" in panel.names
             else pd.Series(np.nan, index=frame.index))
    frame["fifth"] = np.ceil(score * FIFTHS).clip(1, FIFTHS)
    frame = frame[inside.to_numpy()]
    if spec.since:
        frame = frame[frame["date"] >= pd.Timestamp(spec.since)]
    if spec.until:
        frame = frame[frame["date"] <= pd.Timestamp(spec.until)]
    if frame.empty:
        raise ValueError("no stock and month is left to study: check the dates"
                         + (" and the 'among' condition" if spec.among.strip() else ""))
    size = frame.groupby("date")["marketcap"].rank(pct=True)
    frame = frame.assign(third=np.ceil(size * THIRDS).clip(1, THIRDS))

    by_horizon = {months: _gaps(frame, column) for months, column in columns.items()}
    horizons = pd.DataFrame([{"horizon": months, **_row(gaps, months)}
                             for months, gaps in by_horizon.items()])
    main = by_horizon[spec.horizon]
    counted = main[main["gap"].notna()]

    halves = []
    if len(counted) >= 4:
        middle = len(counted) // 2
        for label, part in (("First half", counted.iloc[:middle]),
                            ("Second half", counted.iloc[middle:])):
            halves.append({"part": label, "from": _day(part.index[0]), "to": _day(part.index[-1]),
                           **_row(part, spec.horizon)})
    halves = pd.DataFrame(halves, columns=["part", "from", "to", "months", "stocks", "gap", "t",
                                           "comparable", "comparable_t"])

    column = columns[spec.horizon]
    sizes = []
    for label, low, high in SIZES:
        group = frame[(frame["marketcap"] >= low) & (frame["marketcap"] < high)]
        sizes.append({"size": label, **_row(_gaps(group, column), spec.horizon)})
    sizes = pd.DataFrame(sizes)[["size", "months", "stocks", "gap", "t", "alike", "alike_t"]]

    monthly = by_horizon[1][["met", "rest", "gap", "comparable"]].reset_index()

    last = frame["date"].max()
    now = frame[(frame["date"] == last) & frame["met"]]
    named = expression.names(spec.condition) - {"sector", "marketcap"}
    shown = [n for n in panel.measures() if n in named]
    latest = pd.DataFrame({
        "ticker": now["ticker"],
        "name": panel.column("name").reindex(now.index) if "name" in panel.names else "",
        "sector": now["sector"], "marketcap": now["marketcap"],
        **{n: panel.column(n).reindex(now.index) for n in shown}})
    latest = latest.sort_values("marketcap", ascending=False, ignore_index=True)

    head = _row(main, spec.horizon)
    summary = {
        "horizon": spec.horizon, **head,
        "from": _day(counted.index[0]) if len(counted) else None,
        "to": _day(counted.index[-1]) if len(counted) else None,
        "p": p_value(head["t"]),
        "ranked": float((counted["met"] + counted["rest"]).mean()) if len(counted) else None,
        "stock_months": int(counted["met"].sum()),
        "halves": json.loads(halves.to_json(orient="records")),
        "latest": _day(last), "meeting_now": int(len(latest)),
        "through": _day(panel.dates[-1]),
    }
    return Result(spec, horizons, halves, sizes, monthly, latest, summary)


# ---------------------------------------------------------------- in words


def _pct(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None or value != value else f"{abs(value):.{digits}%}"


def t_note(value: float | None) -> str:
    return "" if value is None or value != value else f" (t {value:.1f})"


def _gap(value: float | None, t: float | None, than: str) -> str:
    if value is None or value != value:
        return f"can't be compared with {than}"
    word = "more" if value >= 0 else "less"
    return f"{_pct(value)} a year {word} than {than}{t_note(t)}"


def odds(p: float | None) -> str:
    if p is None:
        return "unknown"
    if p >= 0.2:
        return f"{round(p * 10)} times in 10"
    return f"1 time in {round(1 / p):,}" if p > 0 else "almost never"


def describe(result: Result, looks: int | None = None) -> list[str]:
    """The result in sentences: for the command line, the page's headline and Ask."""
    s, spec = result.summary, result.spec
    over = "month" if spec.horizon == 1 else f"{spec.horizon} months"
    what = ("started to meet the condition" if spec.entered else "met the condition")
    lines = []
    if not s["months"]:
        lines.append(f"In no month did at least {MIN_STOCKS} stocks meet the condition (and "
                     f"{MIN_STOCKS} not) with {over} of returns after it, so there is nothing "
                     "to compare.")
    else:
        lines.append(
            f"From {s['from'][:7]} to {s['to'][:7]} ({s['months']} months), "
            f"{s['stocks']:.0f} stocks a month {what}: {s['share']:.1%} of the "
            f"{s['ranked']:,.0f} " + ("kept by 'among'" if spec.among.strip() else "ranked")
            + f". Over the next {over} they returned {_gap(s['gap'], s['t'], 'the rest')}, "
            f"ahead in {s['ahead']:.0%} of months.")
        extra = [f"Against stocks of the same sector and size that didn't: "
                 f"{_gap(s['comparable'], s['comparable_t'], 'them')}."]
        if s["alike"] is not None:
            extra.append(f"Against stocks the model scored alike: "
                         f"{_gap(s['alike'], s['alike_t'], 'them')} "
                         f"({s['alike_months']} months with a model score).")
        lines.append(" ".join(extra))
        if s["halves"]:
            first, second = s["halves"]
            lines.append(
                f"By halves: {first['from'][:7]} to {first['to'][:7]}, "
                f"{signed(first['gap'])} a year{t_note(first['t'])}; {second['from'][:7]} to "
                f"{second['to'][:7]}, {signed(second['gap'])} a year{t_note(second['t'])}.")
        if s["months"] < THIN_MONTHS:
            lines.append(f"That is only {s['months']} months: too few to lean on.")
        elif s["p"] is not None:
            chance = f"Chance alone gives a t this large {odds(s['p'])}"
            if looks and looks > 1:
                chance += (f"; as the best of the {looks} conditions looked at since the last "
                           f"finding, at most {odds(best_of(s['p'], looks))}")
            lines.append(chance + ".")
    lines.append(f"At {s['latest']}, {s['meeting_now']} "
                 f"stock{'' if s['meeting_now'] == 1 else 's'} "
                 + ("started to meet it." if spec.entered else "met it."))
    return lines


def signed(value: float | None) -> str:
    return "n/a" if value is None or value != value else f"{value:+.1%}"
