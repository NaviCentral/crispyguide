"""The models: gradient-boosted trees, and a linear baseline to beat.

Both learn from features.matrix() (each feature's percentile rank that month) to
predict features.target() (the forward return's percentile rank). Settings are
fixed and deliberately conservative, not tuned: with a few years of months,
tuning would mostly fit noise. A third model is the same trees taught to rank
the return over the next three months, not one.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd



class Ridge:
    """Linear regression with a small ridge penalty. Missing features count as average."""

    name = "ridge"
    title = "Linear (ridge regression)"
    file = "ridge.json"
    horizon = 1  # months of return it learns to rank
    strength = 0.05  # the penalty, as a fraction of each feature's own variance

    def __init__(self, coef: dict[str, float] | None = None, intercept: float = 0.0):
        self.coef, self.intercept = coef or {}, intercept

    def fit(self, x: pd.DataFrame, y: pd.Series) -> Ridge:
        names = [c for c in x.columns if c != "sector"]  # whatever it was given
        a = x[names].fillna(0.0).to_numpy()
        a = np.column_stack([np.ones(len(a)), a])
        penalty = np.eye(a.shape[1]) * self.strength * len(a) / 12  # a rank's variance is 1/12
        penalty[0, 0] = 0.0  # the intercept isn't shrunk
        w = np.linalg.solve(a.T @ a + penalty, a.T @ y.to_numpy())
        self.intercept, self.coef = float(w[0]), dict(zip(names, map(float, w[1:])))
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        names = list(self.coef)  # the features it was trained on
        return self.intercept + x[names].fillna(0.0).to_numpy() @ np.array(
            [self.coef[n] for n in names])

    def importance(self) -> dict[str, float]:
        """Coefficients: the change in predicted rank from the lowest to the highest feature rank."""
        return dict(sorted(self.coef.items(), key=lambda kv: -abs(kv[1])))

    def save(self, folder: Path) -> None:
        (folder / self.file).write_text(json.dumps(
            {"intercept": self.intercept, "coef": self.coef}, indent=1))

    @classmethod
    def load(cls, folder: Path, device: str = "cpu") -> Ridge:
        saved = json.loads((folder / cls.file).read_text())
        return cls(saved["coef"], saved["intercept"])


class Trees:
    """Gradient-boosted trees (XGBoost), which can pick up interactions and bends a
    linear model can't. Uses the GPU when trained with device="cuda"."""

    name = "xgb"
    title = "Gradient-boosted trees (XGBoost)"
    file = "xgb.json"
    horizon = 1
    rounds = 300
    params = {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "max_depth": 3,
        "eta": 0.05,
        "subsample": 0.7,
        "colsample_bytree": 0.7,
        "lambda": 1.0,
        "seed": 0,
    }

    def __init__(self, device: str = "cpu", booster=None):
        self.device, self.booster = device, booster

    @staticmethod
    def _xgb():
        try:
            import xgboost
        except ImportError:
            raise ValueError("XGBoost isn't installed; install crispyguide with the ml extra") \
                from None
        return xgboost

    def _matrix(self, x: pd.DataFrame, y: pd.Series | None = None):
        # Trained on whatever columns it is given; afterwards, on the same ones.
        names = self.booster.feature_names if self.booster is not None else list(x.columns)
        return self._xgb().DMatrix(x[names], label=y, enable_categorical=True)

    leaf_share = 0.004  # each leaf holds at least 0.4% of the stock-months: returns are noisy

    def fit(self, x: pd.DataFrame, y: pd.Series) -> Trees:
        params = {**self.params, "device": self.device,
                  "min_child_weight": max(10.0, self.leaf_share * len(x))}
        self.booster = None
        self.booster = self._xgb().train(params, self._matrix(x, y), self.rounds)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        self.booster.set_param({"device": "cpu"})  # scoring a month is quick anywhere
        return self.booster.predict(self._matrix(x))

    def importance(self) -> dict[str, float]:
        """Share of the total gain from splits on each feature."""
        gain = self.booster.get_score(importance_type="total_gain")
        total = sum(gain.values()) or 1.0
        return dict(sorted(((k, v / total) for k, v in gain.items()), key=lambda kv: -kv[1]))

    def save(self, folder: Path) -> None:
        self.booster.save_model(str(folder / self.file))

    @classmethod
    def load(cls, folder: Path, device: str = "cpu") -> Trees:
        booster = cls._xgb().Booster()
        booster.load_model(str(folder / cls.file))
        return cls(device, booster)


class SlowTrees(Trees):
    """The same trees, taught to rank the return over the next three months. A
    holding period of weeks to months is closer to that than to one month, and
    a ranking that changes less from month to month needs fewer trades."""

    name = "xgb_3m"
    title = "Trees, three-month returns"
    horizon = 3


MODELS = {cls.name: cls for cls in (Trees, Ridge, SlowTrees)}


def make(name: str, device: str = "cpu"):
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; known: {', '.join(MODELS)}")
    return MODELS[name](device) if uses_sector(name) else MODELS[name]()


def uses_sector(name: str) -> bool:
    return issubclass(MODELS[name], Trees)


def replace_folder(new: Path, final: Path) -> None:
    """Swap a freshly written folder into place, so readers never see half of one."""
    old = final.with_name(final.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if final.exists():
        final.rename(old)
    new.rename(final)
    shutil.rmtree(old, ignore_errors=True)
