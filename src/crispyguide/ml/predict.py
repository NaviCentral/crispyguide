"""Ranking with a trained model: what the ml-stocks strategy calls.

Dates the walk-forward predicted come from its saved, out-of-sample predictions.
Later dates (the screener's latest close, months since training) are scored by
the final model, which only learned from returns complete before them. Earlier
dates have no honest prediction, so they get none.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..research.data import Dataset
from . import features
from .features import Universe
from .models import MODELS, uses_sector


def model_folder(data: Dataset, model: str) -> Path:
    return data.lake.parent / "ml" / model  # the lake is <data dir>/lake


def meta(data: Dataset, model: str) -> dict:
    file = model_folder(data, model) / "meta.json"
    if not file.exists():
        raise ValueError(f"no trained {model} model yet: train one with `python scripts/ml.py "
                         "train` on the dev machine, or `cg ml train`")
    return json.loads(file.read_text())


def ranked(data: Dataset, model: str, dates) -> dict[pd.Timestamp, pd.DataFrame]:
    """For each date that can be scored, the universe best first: columns rank and score
    (the prediction's percentile, 1 = best) beside the stock's details."""
    info = meta(data, model)
    folder = model_folder(data, model)
    stored = pd.read_parquet(folder / "predictions.parquet")
    stored["date"] = pd.to_datetime(stored["date"]).dt.as_unit("ns")
    have = set(stored["date"])
    live_from = pd.Timestamp(info["final_known_through"])
    wanted = [pd.Timestamp(d) for d in dates]
    later = [d for d in wanted if d not in have and d >= live_from]

    frames = [stored[stored["date"].isin(wanted)]]
    if later:
        universe = Universe(**{**info["universe"],
                               "exclude_sectors": tuple(info["universe"]["exclude_sectors"])})
        fresh = features.build(data, later, universe)
        if not fresh.empty:
            fitted = MODELS[model].load(folder)
            # Given the features it was trained on, which may be fewer than exist now.
            fresh["prediction"] = fitted.predict(
                features.matrix(fresh, uses_sector(model), names=info.get("features")))
            frames.append(fresh)
    tables = {}
    for date, t in pd.concat(frames, ignore_index=True).groupby("date"):
        t = t.drop(columns="date").set_index("ticker")
        t["score"] = t["prediction"].rank(pct=True)
        t["rank"] = t["prediction"].rank(ascending=False, method="first").astype(int)
        tables[pd.Timestamp(date)] = t.sort_values("rank")
    return tables


def status(data: Dataset, model: str) -> str:
    """One line on where the model came from, for the screener."""
    info = meta(data, model)
    trained = pd.Timestamp(info["trained_at"]).tz_convert("America/New_York")
    ev = info.get("evaluation", {})
    line = (f"{info['title']} trained {trained:%Y-%m-%d} on {info['host']} ({info['device']}) "
            f"with data through {info['data_through']}.")
    if ev.get("months"):
        spread = ev["top_minus_bottom_a_year"]
        line += (f" Out of sample from {ev['first']} to {ev['last']} ({ev['months']} months): "
                 f"mean IC {ev['mean_ic']:.3f}; its best-scored fifth "
                 f"{'beat' if spread >= 0 else 'trailed'} its worst by {abs(spread):.1%} a year.")
        if ev["ic_t_stat"] is None or ev["mean_ic"] <= 0 or ev["ic_t_stat"] < 2:
            line += (" That's within what chance alone produces, so treat its picks as "
                     "untested.")
    return line
