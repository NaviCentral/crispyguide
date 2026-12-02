"""Walk-forward training and evaluation.

For every month end, a model is trained from scratch on the months whose returns
were complete by that day, and predicts that month. The month just before is
always left out (its return isn't finished until the day after the signal), so
nothing a model learns from overlaps the period it predicts. A model taught
three-month returns leaves out the three months before, for the same reason.
Those predictions are out of sample, and they are what the backtester replays.
A final model, trained on every complete month, scores dates after training.

Writes <data dir>/ml/<model>/ (the model, its predictions and meta.json) and
<data dir>/ml/report.json (how each model ranked, beside the stock-factors score).
"""

from __future__ import annotations

import json
import math
import shutil
import socket
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..research.data import Dataset, rebalance_dates
from ..research.runs import code_version
from . import features
from .features import INFO, WARMUP, Universe
from .models import MODELS, make, replace_folder, uses_sector

MIN_TRAIN_MONTHS = 24
QUANTILES = 5
SLOW = features.SLOW_MONTHS
HORIZONS = (1, SLOW)  # months of return every model's ranking is scored against
SLOW_EVALUATION = f"evaluation_{SLOW}m"
TOPS = (20, 100)  # how many of a model's top picks are compared between two trainings
KEPT = (*INFO, "mom_12_1", "earnings_yield", "book_to_market", "gross_profitability")


def folder(data_dir: Path) -> Path:
    return data_dir / "ml"


@dataclass
class WalkForward:
    predictions: pd.DataFrame  # date, ticker, prediction
    windows: pd.DataFrame  # per predicted date: months trained on, and the last label used


def walk_forward(frame: pd.DataFrame, known_on: dict, model: str, device: str = "cpu",
                 min_train_months: int = MIN_TRAIN_MONTHS, progress=None,
                 names=None) -> WalkForward:
    """Out-of-sample predictions for every date with enough complete months before it.
    `known_on` is when each date's return, over the model's own holding period,
    was complete. `names` limits the features the models see (default all)."""
    x = features.matrix(frame, sector=uses_sector(model), names=names)
    y = features.target(frame, MODELS[model].horizon)
    labelled = y.notna()
    dates = sorted(pd.Timestamp(d) for d in frame["date"].unique())
    predictions, windows = [], []
    for date in dates:
        known = [d for d in dates if d in known_on and known_on[d] <= date]
        if len(known) < min_train_months:
            continue
        rows = frame["date"].isin(known) & labelled
        fitted = make(model, device).fit(x[rows], y[rows])
        here = frame["date"] == date
        predictions.append(pd.DataFrame({"date": date, "ticker": frame.loc[here, "ticker"],
                                         "prediction": fitted.predict(x[here])}))
        windows.append({"date": date, "months": len(known), "first": known[0],
                        "last": known[-1], "label_through": max(known_on[d] for d in known),
                        "rows": int(rows.sum())})
        if progress:
            progress(f"{model}: {date.date()} from {len(known)} months")
    if not predictions:
        return WalkForward(pd.DataFrame(columns=["date", "ticker", "prediction"]),
                           pd.DataFrame(columns=["date", "months", "first", "last",
                                                 "label_through", "rows"]))
    return WalkForward(pd.concat(predictions, ignore_index=True), pd.DataFrame(windows))


def composite(frame: pd.DataFrame) -> pd.Series:
    """The stock-factors score (momentum, value, quality, equally weighted), for comparison."""
    ranks = frame.groupby("date")[
        ["mom_12_1", "earnings_yield", "book_to_market", "gross_profitability"]].rank(pct=True)
    value = ranks[["earnings_yield", "book_to_market"]].mean(axis=1)
    return pd.concat([ranks["mom_12_1"], value, ranks["gross_profitability"]], axis=1).mean(axis=1)


def t_stat(values: pd.Series, overlap: int = 0) -> float | None:
    """The t-statistic of a monthly series' mean. Returns measured over several
    months share months with their neighbours, so the series moves in runs:
    `overlap` (the months shared) widens the error to allow for it (Newey-West)."""
    x = values.to_numpy(dtype=float)
    n = len(x)
    if n < 2:
        return None
    d = x - x.mean()
    variance = d @ d
    for lag in range(1, min(overlap, n - 1) + 1):
        variance += 2 * (1 - lag / (overlap + 1)) * (d[lag:] @ d[:-lag])
    variance /= n - 1
    return float(x.mean() / math.sqrt(variance / n)) if variance > 0 else None


def evaluate(frame: pd.DataFrame, score: pd.Series, months: int = 1) -> tuple[pd.DataFrame, dict]:
    """How well a score ranked the returns that followed, month by month: over the
    next month, or over the next `months`.

    IC is the rank correlation between score and return. The spreads are the
    best-scored fifth's average return less the worst fifth's, and less the
    average stock's, scaled to a year.
    """
    column = features.label(months)
    df = frame[["date"]].assign(forward=frame[column], score=score).dropna()
    rows = []
    for date, m in df.groupby("date"):
        if len(m) < QUANTILES * 2:
            continue
        fifth = pd.qcut(m["score"].rank(method="first"), QUANTILES, labels=False) + 1
        mean = m["forward"].groupby(fifth).mean()
        rows.append({"date": date, "stocks": len(m),
                     "ic": m["score"].rank().corr(m["forward"].rank()),
                     "top_minus_bottom": mean[QUANTILES] - mean[1],
                     "top_minus_average": mean[QUANTILES] - m["forward"].mean()})
    monthly = pd.DataFrame(rows)
    if monthly.empty:
        return monthly, {"months": 0, "horizon_months": months}
    ic = monthly["ic"]
    a_year = 12 / months
    return monthly, {
        "months": len(monthly),
        "horizon_months": months,
        "first": str(monthly["date"].iloc[0].date()),
        "last": str(monthly["date"].iloc[-1].date()),
        "mean_ic": float(ic.mean()),
        "ic_t_stat": t_stat(ic, months - 1),
        "months_ic_positive": float((ic > 0).mean()),
        "top_minus_bottom_a_year": float(monthly["top_minus_bottom"].mean() * a_year),
        "top_minus_average_a_year": float(monthly["top_minus_average"].mean() * a_year),
    }


def paired(monthly: pd.DataFrame, other: pd.DataFrame, months: int = 1,
           since=None) -> dict | None:
    """Two scores' month-by-month ranking skill over the months both have (from
    `since`). The t-statistic is of the monthly differences, so it allows for
    both having good and bad months together."""
    if monthly.empty or other.empty:
        return None
    both = monthly.merge(other, on="date", suffixes=("", "_without"))
    if since is not None:
        both = both[both["date"] >= since]
    both = both.dropna(subset=["ic", "ic_without"])
    if len(both) < 2:
        return None
    gain = both["ic"] - both["ic_without"]
    a_year = 12 / months
    return {
        "from": str(both["date"].iloc[0].date()), "months": len(both),
        "horizon_months": months,
        "ic_with": float(both["ic"].mean()), "ic_without": float(both["ic_without"].mean()),
        "ic_gain": float(gain.mean()), "gain_t": t_stat(gain, months - 1),
        "spread_with": float(both["top_minus_bottom"].mean() * a_year),
        "spread_without": float(both["top_minus_bottom_without"].mean() * a_year),
    }


def ablation(frame: pd.DataFrame, monthly: pd.DataFrame, without: pd.DataFrame,
             group: str, model: str, months: int = 1) -> dict | None:
    """What a group of features adds: the same model's month-by-month ranking skill
    with (`monthly`) and without them, compared over the months those features
    exist, against returns over `months`."""
    columns = list(features.GROUPS[group])
    exists = frame.loc[frame[columns].notna().any(axis=1), "date"]
    if exists.empty:
        return None
    compared = paired(monthly, without, months, exists.min())
    if compared is None:
        return None
    return {"model": model, "features": columns, "used": group not in features.CANDIDATES,
            **compared}


def stability(old: pd.DataFrame, new: pd.DataFrame) -> dict | None:
    """How far a retraining moved a model's predictions, over the months and stocks
    both trainings predicted: whether they are identical, the rank correlation
    month by month, and the share of the top 20 and top 100 that are the same
    names. On the same data a retraining changes nothing; what moves the
    predictions is the vendor revising the history. None with nothing in common."""
    frames = []
    for frame in (old, new):
        frame = frame[["date", "ticker", "prediction"]].copy()
        frame["date"] = pd.to_datetime(frame["date"]).dt.as_unit("ns")
        frame["ticker"] = frame["ticker"].astype(object)
        frames.append(frame)
    both = frames[0].merge(frames[1], on=["date", "ticker"], suffixes=("_old", "_new"))
    if both.empty:
        return None
    months = both.groupby("date")

    def shared(month: pd.DataFrame, count: int) -> float:
        count = min(count, len(month))
        before = set(month.nlargest(count, "prediction_old")["ticker"])
        return len(before & set(month.nlargest(count, "prediction_new")["ticker"])) / count

    correlation = months.apply(
        lambda m: m["prediction_old"].rank().corr(m["prediction_new"].rank()),
        include_groups=False)
    out = {"months": int(months.ngroups),
           "identical": bool((both["prediction_old"] == both["prediction_new"]).all()),
           "rank_correlation": float(correlation.mean())}
    for count in TOPS:
        out[f"top{count}_shared"] = float(months.apply(
            lambda m, count=count: shared(m, count), include_groups=False).mean())
    return out


def _moved(folder: Path, predictions: pd.DataFrame) -> dict | None:
    """stability() against the training already saved in `folder`, if there is one."""
    try:
        before = pd.read_parquet(folder / "predictions.parquet",
                                 columns=["date", "ticker", "prediction"])
        previous = json.loads((folder / "meta.json").read_text()).get("trained_at")
    except (OSError, ValueError, KeyError):
        return None
    moved = stability(before, predictions)
    return None if moved is None else {"previous": previous, **moved}


def _json(value):
    if isinstance(value, (pd.Timestamp, datetime)):
        return str(value.date())
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(f"can't save {type(value).__name__}")


def train(data: Dataset, data_dir: Path, device: str = "cpu",
          min_train_months: int = MIN_TRAIN_MONTHS, model_names=tuple(MODELS),
          universe: Universe = Universe(), log=print, ablate=tuple(features.GROUPS)) -> dict:
    """Train every model walk-forward, then a final model on everything; save and
    report. The models use features.production(). For each feature group in
    `ablate`, the first model and any slow one are trained once more the other way
    (without a group they use, or with a candidate they don't) to show what the
    group adds. Every model is scored against the next month's return and the
    next three months', and a slow or averaged model is compared with the first
    on both. Where an earlier training is saved, each model's report says how
    far this one moved its predictions (stability())."""
    calendar = data.calendar
    signals = [d for d in rebalance_dates(calendar, "monthly") if calendar.get_loc(d) >= WARMUP]
    log(f"building features for {len(signals)} month ends")
    frame = features.build(data, signals, universe)
    known_on = {}
    for months in HORIZONS:
        labels, known_on[months] = features.forward_returns(data, signals, months)
        labels = labels.rename(columns={"forward_return": features.label(months)})
        frame = frame.merge(labels, on=["date", "ticker"], how="left")
    complete = {months: len(known) for months, known in known_on.items()}
    if complete[1] <= min_train_months:
        raise ValueError(f"{complete[1]} months have complete returns; walk-forward training "
                         f"needs more than min_train_months ({min_train_months})")

    root = folder(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    common = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(), "device": device, "code_version": code_version(),
        "data_version": data.version, "data_through": str(calendar[-1].date()),
        "universe": universe.as_dict(), "features": features.production(),
        "min_train_months": min_train_months, "months": len(signals),
        "months_with_returns": complete[1],
    }
    report = {**common, "models": {}, "ablations": {}}
    scores = {}  # model -> horizon -> its month-by-month evaluation
    for name in model_names:
        horizon = MODELS[name].horizon
        if complete[horizon] <= min_train_months:
            log(f"{name}: skipped, {complete[horizon]} months have complete {horizon}-month "
                f"returns and it needs more than {min_train_months}")
            continue
        log(f"training {name} walk-forward on {device}")
        used = features.production()
        wf = walk_forward(frame, known_on[horizon], name, device, min_train_months, names=used)
        scored = frame.merge(wf.predictions, on=["date", "ticker"], how="left")
        evaluated = {months: evaluate(scored, scored["prediction"], months)
                     for months in HORIZONS}
        scores[name] = {months: e[0] for months, e in evaluated.items()}
        monthly, summary = evaluated[1]
        slow = evaluated[SLOW][1]

        rows = frame[features.label(horizon)].notna()
        final = make(name, device).fit(
            features.matrix(frame, uses_sector(name), names=used)[rows],
            features.target(frame, horizon)[rows])
        meta = {
            **common, "model": name, "title": MODELS[name].title, "horizon_months": horizon,
            "first_prediction": wf.predictions["date"].min(),
            "last_prediction": wf.predictions["date"].max(),
            "final_known_through": max(known_on[horizon].values()),
            "final_rows": int(rows.sum()), "importance": final.importance(),
            "evaluation": summary, SLOW_EVALUATION: slow,
            "windows": wf.windows.to_dict(orient="records"),
        }
        predicted = scored.loc[scored["prediction"].notna(),
                               ["date", "ticker", *KEPT, "prediction"]]
        moved = _moved(root / name, predicted)
        if moved:
            meta["stability"] = moved
        new = root / f"{name}.new"
        shutil.rmtree(new, ignore_errors=True)
        new.mkdir()
        final.save(new)
        predicted.to_parquet(new / "predictions.parquet", index=False)
        monthly.to_parquet(new / "evaluation.parquet", index=False)
        (new / "meta.json").write_text(json.dumps(meta, indent=1, default=_json))
        replace_folder(new, root / name)
        entry = {"title": MODELS[name].title, "horizon_months": horizon, "evaluation": summary,
                 SLOW_EVALUATION: slow,
                 "importance": dict(list(final.importance().items())[:8])}
        if moved:
            entry["stability"] = moved
        report["models"][name] = entry
        log(f"{name}: mean IC {summary.get('mean_ic', float('nan')):.3f} over "
            f"{summary['months']} months")
        leading = name == next(iter(report["models"]))
        own = scores[name][horizon]
        for group in ablate if leading or horizon > 1 else ():
            members = features.GROUPS[group]
            candidate = group in features.CANDIDATES
            log(f"training {name} {'with' if candidate else 'without'} the {group} "
                "features, to compare")
            other = [*used, *members] if candidate else [f for f in used if f not in members]
            again = walk_forward(frame, known_on[horizon], name, device, min_train_months,
                                 names=other)
            again_scored = frame.merge(again.predictions, on=["date", "ticker"], how="left")
            again_monthly = evaluate(again_scored, again_scored["prediction"], horizon)[0]
            compared = (ablation(frame, again_monthly, own, group, name, horizon) if candidate
                        else ablation(frame, own, again_monthly, group, name, horizon))
            if compared:
                (report["ablations"] if leading else entry.setdefault("ablations", {}))[group] \
                    = compared
                log(f"{group}: mean IC {compared['ic_with']:.3f} with, "
                    f"{compared['ic_without']:.3f} without, over {compared['months']} months")

    trained = list(report["models"])
    first = trained[0] if trained else None
    for name in trained[1:]:
        if (MODELS[name].horizon == MODELS[first].horizon
                and getattr(MODELS[name], "members", 1) == 1):
            continue
        # The same months, the same returns: only how each was trained differs.
        against = {f"{months}m": paired(scores[name][months], scores[first][months], months)
                   for months in HORIZONS}
        against = {key: compared for key, compared in against.items() if compared}
        if against:
            report["models"][name]["against"] = {"model": first, **against}
    predicted = frame["date"].isin(set(scores[first][1].get("date", [])) if first else set())
    for months, key in ((1, "evaluation"), (SLOW, SLOW_EVALUATION)):
        _, summary = evaluate(frame[predicted], composite(frame)[predicted], months)
        report["models"].setdefault("stock-factors", {
            "title": "Stock-factors score (no training)"})[key] = summary
    (root / "report.json").write_text(json.dumps(report, indent=1, default=_json))
    return report


def report(data_dir: Path) -> dict | None:
    file = folder(data_dir) / "report.json"
    return json.loads(file.read_text()) if file.exists() else None
