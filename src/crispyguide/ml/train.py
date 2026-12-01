"""Walk-forward training and evaluation.

For every month end, a model is trained from scratch on the months whose returns
were complete by that day, and predicts that month. The month just before is
always left out (its return isn't finished until the day after the signal), so
nothing a model learns from overlaps the period it predicts. Those predictions
are out of sample, and they are what the backtester replays. A final model,
trained on every complete month, scores dates after training.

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
    `names` limits the features the models see (default all)."""
    x = features.matrix(frame, sector=uses_sector(model), names=names)
    y = features.target(frame)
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


def evaluate(frame: pd.DataFrame, score: pd.Series) -> tuple[pd.DataFrame, dict]:
    """How well a score ranked the following month's returns, month by month.

    IC is the rank correlation between score and return. The spreads are the
    best-scored fifth's average return less the worst fifth's, and less the
    average stock's, summed over a year of months.
    """
    df = frame[["date", "forward_return"]].assign(score=score).dropna()
    rows = []
    for date, m in df.groupby("date"):
        if len(m) < QUANTILES * 2:
            continue
        fifth = pd.qcut(m["score"].rank(method="first"), QUANTILES, labels=False) + 1
        mean = m["forward_return"].groupby(fifth).mean()
        rows.append({"date": date, "stocks": len(m),
                     "ic": m["score"].rank().corr(m["forward_return"].rank()),
                     "top_minus_bottom": mean[QUANTILES] - mean[1],
                     "top_minus_average": mean[QUANTILES] - m["forward_return"].mean()})
    monthly = pd.DataFrame(rows)
    if monthly.empty:
        return monthly, {"months": 0}
    ic = monthly["ic"]
    return monthly, {
        "months": len(monthly),
        "first": str(monthly["date"].iloc[0].date()),
        "last": str(monthly["date"].iloc[-1].date()),
        "mean_ic": float(ic.mean()),
        "ic_t_stat": float(ic.mean() / ic.std() * math.sqrt(len(ic))) if ic.std() > 0 else None,
        "months_ic_positive": float((ic > 0).mean()),
        "top_minus_bottom_a_year": float(monthly["top_minus_bottom"].mean() * 12),
        "top_minus_average_a_year": float(monthly["top_minus_average"].mean() * 12),
    }


def ablation(frame: pd.DataFrame, monthly: pd.DataFrame, without: pd.DataFrame,
             group: str, model: str) -> dict | None:
    """What a group of features adds: the same model's month-by-month ranking skill
    with (`monthly`) and without them, compared over the months those features
    exist. The t-statistic is of the monthly differences, so it allows for both
    versions having good and bad months together."""
    columns = list(features.GROUPS[group])
    exists = frame.loc[frame[columns].notna().any(axis=1), "date"]
    if exists.empty:
        return None
    both = monthly.merge(without, on="date", suffixes=("", "_without"))
    both = both[both["date"] >= exists.min()].dropna(subset=["ic", "ic_without"])
    if len(both) < 2:
        return None
    gain = both["ic"] - both["ic_without"]
    return {
        "model": model, "features": columns, "from": str(both["date"].iloc[0].date()),
        "months": len(both), "used": group not in features.CANDIDATES,
        "ic_with": float(both["ic"].mean()), "ic_without": float(both["ic_without"].mean()),
        "ic_gain": float(gain.mean()),
        "gain_t": float(gain.mean() / gain.std() * math.sqrt(len(gain))) if gain.std() > 0
        else None,
        "spread_with": float(both["top_minus_bottom"].mean() * 12),
        "spread_without": float(both["top_minus_bottom_without"].mean() * 12),
    }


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
    `ablate`, the first model is trained once more the other way (without a group
    it uses, or with a candidate it doesn't) to show what the group adds."""
    calendar = data.calendar
    signals = [d for d in rebalance_dates(calendar, "monthly") if calendar.get_loc(d) >= WARMUP]
    log(f"building features for {len(signals)} month ends")
    frame = features.build(data, signals, universe)
    labels, known_on = features.forward_returns(data, signals)
    frame = frame.merge(labels, on=["date", "ticker"], how="left")
    complete = sum(1 for d in known_on if known_on[d] <= calendar[-1])
    if complete <= min_train_months:
        raise ValueError(f"{complete} months have complete returns; walk-forward training needs "
                         f"more than min_train_months ({min_train_months})")

    root = folder(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    common = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(), "device": device, "code_version": code_version(),
        "data_version": data.version, "data_through": str(calendar[-1].date()),
        "universe": universe.as_dict(), "features": features.production(),
        "min_train_months": min_train_months, "months": len(signals),
        "months_with_returns": complete,
    }
    report = {**common, "models": {}, "ablations": {}}
    predicted_dates = None
    for name in model_names:
        log(f"training {name} walk-forward on {device}")
        used = features.production()
        wf = walk_forward(frame, known_on, name, device, min_train_months, names=used)
        scored = frame.merge(wf.predictions, on=["date", "ticker"], how="left")
        monthly, summary = evaluate(scored, scored["prediction"])
        predicted_dates = set(wf.predictions["date"])

        rows = frame["forward_return"].notna()
        final = make(name, device).fit(
            features.matrix(frame, uses_sector(name), names=used)[rows],
            features.target(frame)[rows])
        meta = {
            **common, "model": name, "title": MODELS[name].title,
            "first_prediction": wf.predictions["date"].min(),
            "last_prediction": wf.predictions["date"].max(),
            "final_known_through": max(known_on.values()),
            "final_rows": int(rows.sum()), "importance": final.importance(),
            "evaluation": summary,
            "windows": wf.windows.to_dict(orient="records"),
        }
        new = root / f"{name}.new"
        shutil.rmtree(new, ignore_errors=True)
        new.mkdir()
        final.save(new)
        scored.loc[scored["prediction"].notna(), ["date", "ticker", *KEPT, "prediction"]] \
            .to_parquet(new / "predictions.parquet", index=False)
        monthly.to_parquet(new / "evaluation.parquet", index=False)
        (new / "meta.json").write_text(json.dumps(meta, indent=1, default=_json))
        replace_folder(new, root / name)
        report["models"][name] = {"title": MODELS[name].title, "evaluation": summary,
                                  "importance": dict(list(final.importance().items())[:8])}
        log(f"{name}: mean IC {summary.get('mean_ic', float('nan')):.3f} over "
            f"{summary['months']} months")
        for group in ablate if name == model_names[0] else ():
            members = features.GROUPS[group]
            candidate = group in features.CANDIDATES
            log(f"training {name} {'with' if candidate else 'without'} the {group} "
                "features, to compare")
            other = [*used, *members] if candidate else [f for f in used if f not in members]
            again = walk_forward(frame, known_on, name, device, min_train_months, names=other)
            again_scored = frame.merge(again.predictions, on=["date", "ticker"], how="left")
            again_monthly = evaluate(again_scored, again_scored["prediction"])[0]
            compared = (ablation(frame, again_monthly, monthly, group, name) if candidate
                        else ablation(frame, monthly, again_monthly, group, name))
            if compared:
                report["ablations"][group] = compared
                log(f"{group}: mean IC {compared['ic_with']:.3f} with, "
                    f"{compared['ic_without']:.3f} without, over {compared['months']} months")

    on_same_months = frame["date"].isin(predicted_dates or set())
    _, summary = evaluate(frame[on_same_months], composite(frame)[on_same_months])
    report["models"]["stock-factors"] = {"title": "Stock-factors score (no training)",
                                         "evaluation": summary}
    (root / "report.json").write_text(json.dumps(report, indent=1, default=_json))
    return report


def report(data_dir: Path) -> dict | None:
    file = folder(data_dir) / "report.json"
    return json.loads(file.read_text()) if file.exists() else None
