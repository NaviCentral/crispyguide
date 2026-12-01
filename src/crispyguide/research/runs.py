"""Run log: every backtest is saved with what is needed to reproduce it.

Each run is a directory under <data dir>/runs/<run id>/ holding run.json
(strategy, parameters, code commit, data versions, summary statistics) and
Parquet files with the daily returns, rebalances, holdings and quintile analysis.
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .backtest import BacktestResult

RUN_ID = re.compile(r"^\d{8}-\d{6}-[a-z0-9-]+$")
FRAMES = ("daily", "rebalances", "holdings", "quantiles", "quantile_summary", "ic_summary")
REPO = Path(__file__).resolve().parents[3]


def runs_dir(data_dir: Path) -> Path:
    return data_dir / "runs"


def code_version(repo: Path = REPO) -> str:
    """The git commit the code came from, with +dirty if it has uncommitted changes."""
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        return commit + ("+dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        pass
    # No usable git binary (a service's PATH, say): read the commit from .git directly.
    try:
        head = (repo / ".git" / "HEAD").read_text().strip()
        if head.startswith("ref: "):
            head = (repo / ".git" / head[5:]).read_text().strip()
        return head[:12]
    except OSError:
        return "unknown"


def save(result: BacktestResult, data_dir: Path, data_version: dict[str, str]) -> str:
    created = datetime.now(timezone.utc)
    base = f"{created:%Y%m%d-%H%M%S}-{result.strategy}"
    root = runs_dir(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    run_id, n = base, 1
    while (root / run_id).exists():
        n += 1
        run_id = f"{base}-{n}"
    path = root / run_id
    path.mkdir()

    daily = result.daily
    meta = {
        "id": run_id,
        "strategy": result.strategy,
        "title": result.title,
        "created_at": created.isoformat(timespec="seconds"),
        "start": str(daily.index[0].date()),
        "end": str(daily.index[-1].date()),
        "params": result.params,
        "code": code_version(),
        "data": data_version,
        "stats": {
            metric: {k: (None if pd.isna(v) else float(v)) for k, v in row.items()}
            for metric, row in result.stats.to_dict(orient="index").items()
        },
        "confidence": result.confidence,
    }
    for name in FRAMES:
        frame = getattr(result, name)
        if frame is not None:
            frame.to_parquet(path / f"{name}.parquet")
    (path / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return run_id


def list_runs(data_dir: Path) -> list[dict]:
    """Saved runs, newest first."""
    root = runs_dir(data_dir)
    if not root.exists():
        return []
    runs = []
    for path in sorted(root.iterdir(), reverse=True):
        meta_file = path / "run.json"
        if RUN_ID.match(path.name) and meta_file.exists():
            runs.append(json.loads(meta_file.read_text(encoding="utf-8")))
    return runs


def load(data_dir: Path, run_id: str) -> tuple[dict, dict[str, pd.DataFrame]]:
    if not RUN_ID.match(run_id):
        raise ValueError(f"not a run id: {run_id!r}")
    path = runs_dir(data_dir) / run_id
    meta = json.loads((path / "run.json").read_text(encoding="utf-8"))
    frames = {
        name: pd.read_parquet(path / f"{name}.parquet")
        for name in FRAMES
        if (path / f"{name}.parquet").exists()
    }
    return meta, frames
