"""What a condition can refer to, and the panel conditions are evaluated on.

The panel has one row for every stock the models rank at every month end (and at
the latest close): the model's inputs and the signals on trial, in their own
units, as they were known that day (ml/features.py), where the averaged model
ranked the stock, and the returns that followed over 1, 3, 6 and 12 months.

Building it takes a minute or two, so it is kept on disk under
<data dir>/observatory/ and rebuilt when the data, the model or the list of
measures changes: by the scheduler each morning, or by whoever asks first.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from ..ml import features, predict
from ..ml.models import MODELS, uses_sector
from ..research.data import Dataset, rebalance_dates
from .expression import Table

log = logging.getLogger(__name__)

MODEL = "xgb_avg"  # whose ranking model_score is
HORIZONS = (1, 3, 6, 12)  # months of return after each month end
BUILD = 1  # raise when the panel's contents change in a way its measures' names don't show
INFO = {
    "sector": 'The company\'s sector, a name: compare with ==, as in sector == "Energy"',
    "marketcap": "Market capitalisation, USD millions",
    "price": "Share price, USD",
}
SCORE = {
    "model_score": "Where the averaged tree model ranked the stock that month, from 0 (worst) "
                   "to 1 (best), on predictions made without knowing what followed",
}
TEXT = ("sector",)
# The measures in the order a person would look for them.
SECTIONS = {
    "The company": tuple(INFO),
    "Price": ("mom_12_1", "mom_6_1", "rev_1m", "high_52w", "vol_3m", "beta_1y", "max_1m"),
    "Size and trading": ("log_mcap", "log_adv", "turnover"),
    "Value": ("earnings_yield", "book_to_market", "sales_to_price", "fcf_yield",
              "net_earnings_yield"),
    "Quality": ("gross_profitability", "roe", "accruals", "leverage"),
    "Growth": ("revenue_growth", "asset_growth"),
    "Insiders": features.GROUPS["insider"],
    "Annual report": features.GROUPS["filings"],
    "Earnings": features.GROUPS["earnings"],
    "Share issuance": features.GROUPS["issuance"],
    "Short interest": features.GROUPS["short"],
    "Red flags": features.GROUPS["flags"],
    "Customers": features.GROUPS["customers"],
    "The model": tuple(SCORE),
}


def catalogue() -> dict[str, str]:
    """Every measure a condition can use, and what it is."""
    described = {**INFO, **features.FEATURES, **SCORE}
    return {name: described[name] for names in SECTIONS.values() for name in names}


def returns_columns() -> dict[int, str]:
    return {months: features.label(months) for months in HORIZONS}


# ---------------------------------------------------------------- building


def _model_scores(data: Dataset, frame: pd.DataFrame) -> pd.Series:
    """The model's out-of-sample ranking of each row, missing where it has none."""
    nothing = pd.Series(np.nan, index=frame.index)
    try:
        info = predict.meta(data, MODEL)
        folder = predict.model_folder(data, MODEL)
        stored = pd.read_parquet(folder / "predictions.parquet",
                                 columns=["date", "ticker", "prediction"])
    except (ValueError, FileNotFoundError, OSError):
        return nothing
    stored["date"] = pd.to_datetime(stored["date"]).dt.as_unit("ns")
    stored["ticker"] = stored["ticker"].astype(frame["ticker"].dtype)
    prediction = frame[["date", "ticker"]].merge(stored, on=["date", "ticker"], how="left")
    prediction = pd.Series(prediction["prediction"].to_numpy(), index=frame.index)
    # Months since the walk-forward ended are scored by the final model, which only
    # learned from returns complete before them.
    later = (~frame["date"].isin(set(stored["date"]))
             & (frame["date"] >= pd.Timestamp(info["final_known_through"])))
    if later.any():
        fitted = MODELS[MODEL].load(folder)
        rows = frame[later]
        prediction[later] = fitted.predict(
            features.matrix(rows, uses_sector(MODEL), names=info.get("features")))
    return prediction.groupby(frame["date"]).rank(pct=True)


def build(data: Dataset) -> pd.DataFrame:
    """The panel, from the lake: slow, so see panel() for the copy kept on disk."""
    calendar = data.calendar
    signals = [d for d in rebalance_dates(calendar, "monthly")
               if calendar.get_loc(d) >= features.WARMUP]
    frame = features.build(data, signals)
    for months, column in returns_columns().items():
        returns, _ = features.forward_returns(data, signals, months)
        returns = returns.rename(columns={"forward_return": column})
        returns["ticker"] = returns["ticker"].astype(frame["ticker"].dtype)
        frame = frame.merge(returns, on=["date", "ticker"], how="left")
    frame["model_score"] = _model_scores(data, frame)
    frame["ticker"] = frame["ticker"].astype(str)
    return frame.sort_values(["date", "ticker"], ignore_index=True)


def stamp(data: Dataset) -> dict:
    """What the panel on disk was built from; a different stamp means rebuild."""
    try:
        trained = predict.meta(data, MODEL).get("trained_at")
    except ValueError:
        trained = None
    return {"data": data.version, "through": str(data.calendar[-1].date()), "model": trained,
            "measures": list(catalogue()), "horizons": list(HORIZONS), "build": BUILD}


# ---------------------------------------------------------------- the panel


class Panel:
    """The panel, loaded a column at a time: a study reads only what its condition names."""

    def __init__(self, file: Path | None = None, frame: pd.DataFrame | None = None,
                 meta: dict | None = None):
        if (file is None) == (frame is None):
            raise ValueError("a panel comes from a file or from a frame")
        self.file, self.meta = file, meta or {}
        self._lock = threading.Lock()
        self._held: dict[str, pd.Series] = {}
        if frame is not None:
            frame = frame.reset_index(drop=True)
            self._held = {name: frame[name] for name in frame.columns}
            self.names = list(frame.columns)
        else:
            import pyarrow.parquet as pq

            self.names = list(pq.read_schema(file).names)
        self._table = None

    def column(self, name: str) -> pd.Series:
        with self._lock:
            if name not in self._held:
                if name not in self.names:
                    raise ValueError(f"the panel has no column {name!r}")
                held = pd.read_parquet(self.file, columns=[name])[name]
                if name == "date":
                    held = pd.to_datetime(held).dt.as_unit("ns")
                self._held[name] = held
            return self._held[name]

    def frame(self, names) -> pd.DataFrame:
        return pd.DataFrame({name: self.column(name) for name in names})

    def measures(self) -> list[str]:
        """The measures this panel holds, in the catalogue's order."""
        return [name for name in catalogue() if name in self.names]

    def table(self) -> Table:
        if self._table is None:
            self._table = Table(self.column("date"), self.column("ticker"), self.column,
                                self.measures(), TEXT)
        return self._table

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(sorted(self.column("date").unique()))

    def coverage(self) -> dict[str, str]:
        """The first month each measure has a value for any stock."""
        if "coverage" not in self.meta:
            date = self.column("date")
            self.meta["coverage"] = {
                name: str(date[self.column(name).notna()].min().date())
                for name in self.measures() if self.column(name).notna().any()}
        return self.meta["coverage"]


def folder(data_dir: Path) -> Path:
    return data_dir / "observatory"


def _current(data: Dataset, data_dir: Path) -> dict | None:
    """The stamp of the panel on disk, if it is still what would be built now."""
    meta = folder(data_dir) / "panel.json"
    if not meta.exists() or not (folder(data_dir) / "panel.parquet").exists():
        return None
    try:
        held = json.loads(meta.read_text())
    except (OSError, ValueError):
        return None
    return held if held.get("stamp") == stamp(data) else None


def ready(data: Dataset, data_dir: Path) -> dict | None:
    """Each measure's first month, if the panel on disk is current; None if it would
    have to be built first."""
    held = _current(data, data_dir)
    return None if held is None else held.get("coverage", {})


def refresh(data: Dataset, data_dir: Path, force: bool = False) -> bool:
    """Rebuild the panel on disk if the data, model or measures changed. True if rebuilt."""
    if not force and _current(data, data_dir) is not None:
        return False
    out = folder(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame = build(data)
    if frame.empty:
        raise ValueError("no month end has a year of prices before it yet, so there is "
                         "nothing to study")
    date = frame["date"]
    held = {"stamp": stamp(data), "rows": len(frame), "months": int(date.nunique()),
            "from": str(date.min().date()), "to": str(date.max().date()),
            "coverage": {name: str(date[frame[name].notna()].min().date())
                         for name in catalogue() if frame[name].notna().any()}}
    # Written beside and swapped in, so a reader never sees half a file.
    tmp = out / f"panel.{os.getpid()}.tmp"
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, out / "panel.parquet")
    (out / "panel.json").write_text(json.dumps(held, indent=1))
    log.info("observatory panel rebuilt: %s rows, %s months to %s", f"{len(frame):,}",
             held["months"], held["to"])
    return True


def panel(data: Dataset, data_dir: Path) -> Panel:
    """The panel for the lake as it stands, built first if the copy on disk is stale."""
    refresh(data, data_dir)
    out = folder(data_dir)
    return Panel(out / "panel.parquet", meta=json.loads((out / "panel.json").read_text()))


def run(settings) -> None:
    """The scheduler's step: have the panel ready before anyone opens the Study tab."""
    refresh(Dataset(settings.lake), settings.data_dir)
