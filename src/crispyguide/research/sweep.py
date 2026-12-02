"""Parameter sweeps: one strategy run under many settings, and what that says.

A single backtest's settings were chosen by someone who had seen the history. A
sweep runs the whole neighbourhood of settings and answers two questions:

- Robustness: is the result typical of its neighbours, or a lucky peak? A sound
  strategy does about as well holding 30 stocks as 20.
- Luck: the best of hundreds of variants always looks good. Each variant's alpha
  is compared with the best that luck alone produces across the whole sweep
  (significance.best_of_many), so trying more settings raises the bar.

Variants run in parallel worker processes. The stock panels and snapshots are
written to disk once and memory-mapped by every worker, so the workers share one
copy however many there are.

Saved under <data dir>/sweeps/<id>/: sweep.json (what was run, and the summary),
variants.parquet (one row per variant), returns.parquet (each variant's daily
returns) and benchmark.parquet.
"""

from __future__ import annotations

import itertools
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest, significance, strategies
from .data import BENCHMARK, RISK_FREE, Dataset, data_version, to_returns
from .runs import code_version

SWEEP_ID = re.compile(r"^\d{8}-\d{6}-[a-z0-9-]+$")
MAX_VARIANTS = 20_000
STALE_SECONDS = 900  # a sweep whose progress hasn't moved for this long has died
# The neighbourhood of each strategy's defaults. "2x" for keep_rank means twice top_n.
DEFAULT_GRIDS = {
    "stock-factors": {
        "top_n": ["10", "20", "30", "50"],
        "keep_rank": ["1x", "2x"],
        "momentum_weight": ["0", "1"],
        "value_weight": ["0", "1"],
        "quality_weight": ["0", "1"],
        "sector_neutral": ["false", "true"],
        "min_mcap": ["300", "1000", "3000"],
    },
    "etf-rotation": {
        "universe": ["assets", "sectors"],
        "top_n": ["1", "2", "3", "4", "5"],
        "lookback_months": ["1,3,6", "3,6,12", "1,3,6,12", "6,12", "3", "6", "12"],
        "cash_filter": ["true", "false"],
        "rebalance": ["monthly", "weekly"],
    },
    "ml-stocks": {
        "model": ["xgb_avg", "xgb", "ridge"],
        "top_n": ["10", "20", "30", "50", "100"],
        "keep_rank": ["1x", "2x"],
    },
    "insider-buys": {
        "window_months": ["3", "6"],
        "min_buyers": ["1", "2", "3"],
        "officers_only": ["true", "false"],
        "min_mcap": ["50", "300"],
        "max_mcap": ["1000", "0"],
        "top_n": ["20", "50"],
    },
}


# How each strategy's picks are turned into a portfolio: the veto, sector limits,
# sizing by risk and a volatility target, around a couple of portfolio sizes.
CONSTRUCTION_GRIDS = {
    "stock-factors": {
        "top_n": ["20", "30"],
        "keep_rank": ["2x"],
        "avoid_model": ["none", "xgb"],
        "max_sector": ["1", "0.3"],
        "weighting": ["equal", "inverse_vol"],
        "vol_target": ["0", "0.15", "0.2"],
    },
    "etf-rotation": {
        "top_n": ["3", "5"],
        "lookback_months": ["6", "3,6,12"],
        "weighting": ["equal", "inverse_vol"],
        "max_weight": ["1", "0.25"],
        "vol_target": ["0", "0.08", "0.1", "0.12"],
    },
    "ml-stocks": {
        "top_n": ["20", "50"],
        "keep_rank": ["2x"],
        "max_sector": ["1", "0.3"],
        "weighting": ["equal", "inverse_vol"],
        "vol_target": ["0", "0.15", "0.2"],
    },
    "blend": {
        "core": ["etf-rotation-5", "etf-rotation"],
        "sleeve": ["stock-factors-veto", "stock-factors", "ml-stocks"],
        "sleeve_weight": ["0.2", "0.3", "0.5"],
        "weighting": ["equal", "inverse_vol"],
        "vol_target": ["0", "0.1", "0.12"],
    },
}
# What Treasury yields add to the rotation, around the sizes and lookbacks that did
# best in the standard sweep.
RATES_GRIDS = {
    "etf-rotation": {
        "top_n": ["3", "4", "5"],
        "lookback_months": ["3,6,12", "6", "6,12"],
        "carry": ["0", "1", "2", "4"],
        "curve_filter": ["false", "true"],
    },
}
# What the economic filters add, around the same sizes and lookbacks. The thresholds
# were chosen by how often each filter is on, before any backtest: credit at 0.5,
# 0.75 and 1 point for 28%, 14% and 7% of days since 1999; jobs at 0.3, 0.5 (the
# Sahm rule) and 0.7 for 26%, 17% and 15%.
MACRO_GRIDS = {
    "etf-rotation": {
        "top_n": ["3", "4", "5"],
        "lookback_months": ["3,6,12", "6", "6,12"],
        "credit_filter": ["0", "0.5", "0.75", "1"],
        "jobs_filter": ["0", "0.3", "0.5", "0.7"],
    },
}
GRIDS = {"standard": DEFAULT_GRIDS, "construction": CONSTRUCTION_GRIDS, "rates": RATES_GRIDS,
         "macro": MACRO_GRIDS}


def grid_for(strategy: str, preset: str = "standard") -> dict[str, list[str]] | None:
    if preset not in GRIDS:
        raise ValueError(f"unknown preset {preset!r}; known: {', '.join(GRIDS)}")
    return GRIDS[preset].get(strategy)


def sweeps_dir(data_dir: Path) -> Path:
    return data_dir / "sweeps"


def parse_grid(pairs) -> dict[str, list[str]]:
    """From the command line: each item is a parameter name followed by its values."""
    grid = {}
    for pair in pairs:
        if len(pair) < 2:
            raise ValueError(f"--grid needs a name and at least one value, not {pair!r}")
        grid[pair[0]] = list(pair[1:])
    return grid


def _show(value) -> str:
    return ",".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)


def format_p(p: float) -> str:
    """A p-value to three places; the reshuffles can't resolve below 1 in 1,000."""
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def expand(strategy: str, grid: dict[str, list[str]]) -> tuple[list[dict], int]:
    """Every valid, distinct combination as full parameter sets, and how many
    combinations were invalid (keep_rank below top_n, all factor weights zero...)."""
    if strategy not in strategies.STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; known: {', '.join(strategies.STRATEGIES)}")
    defaults = strategies.params_dict(strategies.make(strategy))
    unknown = [n for n in grid if n not in defaults]
    if unknown:
        raise ValueError(f"unknown parameter {unknown[0]!r}; known: {', '.join(defaults)}")
    names = list(grid)
    seen, variants, invalid = set(), [], 0
    for combo in itertools.product(*(grid[n] for n in names)):
        overrides = dict(zip(names, combo))
        relative = overrides.get("keep_rank", "")
        if relative.endswith("x"):
            top = int(overrides.get("top_n", defaults.get("top_n", 0)))
            overrides["keep_rank"] = str(round(float(relative[:-1]) * top))
        try:
            params = strategies.params_dict(strategies.make(strategy, overrides))
        except ValueError:
            invalid += 1
            continue
        key = json.dumps(params, sort_keys=True)
        if key not in seen:
            seen.add(key)
            variants.append(params)
    return variants, invalid


def default_workers(uses_model: bool) -> int:
    cores = os.cpu_count() or 2
    # A variant that uses a model may need fresh features for months since it was
    # trained, a heavy query in every worker; so fewer of them.
    return max(1, min(cores - 2, 4 if uses_model else 12))


# ---------------------------------------------------------------- workers

_WORKER: dict = {}


def _start_worker(lake: str, shared: str | None, start, end) -> None:
    _WORKER["data"] = Dataset(Path(lake), memoize=True, shared=Path(shared) if shared else None)
    _WORKER["range"] = (start, end)


def _run_variant(job):
    number, name, params = job
    start, end = _WORKER["range"]
    try:
        result = backtest.run(strategies.from_params(name, params), _WORKER["data"],
                              start=start, end=end, analyse=False)
    except ValueError as exc:
        return number, None, str(exc)
    daily, stats = result.daily["strategy"], result.stats["strategy"]
    return number, {
        "first": daily.index[0], "returns": daily.to_numpy(dtype=np.float32),
        "turnover": float(stats["Turnover per year"]), "costs": float(stats["Costs per year"]),
        "positions": float(stats["Average positions"]), "rebalances": len(result.rebalances),
        "trades": float(stats.get("Trades per rebalance", float("nan"))),
    }, None


# ---------------------------------------------------------------- running


def run(lake: Path, data_dir: Path, strategy: str, grid: dict[str, list[str]] | None = None,
        start=None, end=None, workers: int | None = None, progress=None,
        preset: str = "standard") -> str:
    """Run every variant in the grid (by default the strategy's grid for `preset`) over
    one common period, analyse them, save, and return the sweep's id."""
    grid = grid or grid_for(strategy, preset)
    if not grid:
        raise ValueError(f"no {preset} grid for {strategy!r}; give one with --grid")
    variants, invalid = expand(strategy, grid)
    if not variants:
        raise ValueError("no valid combination in that grid")
    if len(variants) > MAX_VARIANTS:
        raise ValueError(f"{len(variants):,} variants is over the limit of {MAX_VARIANTS:,}")
    began = time.monotonic()
    data = Dataset(lake)
    calendar = data.calendar
    made = [strategies.from_params(strategy, v) for v in variants]
    # One start for all, so they are compared over the same years: the latest any
    # needs, whether for its warm-up or for a model's first prediction.
    earliest = calendar[min(max(m.warmup for m in made), len(calendar) - 1)]
    floors = [m.available_from(data) for m in made if hasattr(m, "available_from")]
    earliest = max([earliest, *[f for f in floors if f is not None]])
    start = max(pd.Timestamp(start), earliest) if start else earliest
    uses_model = any(getattr(m, "uses_model", False) for m in made)
    workers = max(1, workers or default_workers(uses_model))
    workers = min(workers, len(variants))

    created = datetime.now(timezone.utc)
    root = sweeps_dir(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    sweep_id, n = f"{created:%Y%m%d-%H%M%S}-{strategy}", 1
    while (root / sweep_id).exists():
        n += 1
        sweep_id = f"{created:%Y%m%d-%H%M%S}-{strategy}-{n}"
    folder = root / sweep_id
    folder.mkdir()

    def report(done: int, stage: str) -> None:
        (folder / "progress.json").write_text(json.dumps({
            "id": sweep_id, "strategy": strategy, "done": done, "total": len(variants),
            "stage": stage, "started_at": created.isoformat(timespec="seconds")}))
        if progress:
            progress(done, len(variants), stage)

    report(0, "preparing")
    shared = None
    try:
        if workers > 1 and any(getattr(m, "uses_stock_panels", False) for m in made):
            shared = folder / "shared"
            dates = {}
            for m in made:  # one snapshot per distinct list of signal dates
                if getattr(m, "uses_snapshots", False):
                    signals = backtest.signal_dates(m, data, start, end)[0]
                    dates[tuple(signals)] = list(signals)
            data.export_shared(shared, dates.values())
        jobs = [(k, strategy, params) for k, params in enumerate(variants)]
        got, failed, last = {}, {}, 0.0
        if workers == 1:
            _start_worker(str(lake), None, start, end)
            results = map(_run_variant, jobs)
            pool = None
        else:
            pool = ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=_start_worker,
                initargs=(str(lake), str(shared) if shared else None, start, end))
            results = (f.result() for f in as_completed([pool.submit(_run_variant, j)
                                                         for j in jobs]))
        try:
            for number, outcome, error in results:
                if outcome is None:
                    failed[number] = error
                else:
                    got[number] = outcome
                if time.monotonic() - last > 1:
                    report(len(got) + len(failed), "running")
                    last = time.monotonic()
        finally:
            if pool is not None:
                pool.shutdown()
            _WORKER.clear()
        if not got:
            raise ValueError("every variant failed: " + next(iter(failed.values())))
        report(len(variants), "analysing")
        meta = _assemble(data, folder, strategy, grid, variants, got, failed, invalid, start,
                         end, workers, time.monotonic() - began, created, preset)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    finally:
        if shared is not None:
            shutil.rmtree(shared, ignore_errors=True)
    (folder / "progress.json").unlink(missing_ok=True)
    return meta["id"]


def _assemble(data, folder, strategy, grid, variants, got, failed, invalid, start, end,
              workers, seconds, created, preset="standard") -> dict:
    calendar = data.calendar
    stop = calendar[-1] if end is None else calendar[calendar <= pd.Timestamp(end)][-1]
    first = min(g["first"] for g in got.values())
    index = calendar[(calendar >= first) & (calendar <= stop)]
    numbers = sorted(got)
    ids = [f"v{k:05d}" for k in numbers]
    matrix = np.zeros((len(index), len(numbers)), dtype=np.float32)
    for column, k in enumerate(numbers):  # cash until a variant's first trade
        at = index.get_loc(got[k]["first"])
        matrix[at : at + len(got[k]["returns"]), column] = got[k]["returns"]
    returns = pd.DataFrame(matrix, index=index, columns=ids)
    funds = to_returns(data.fund_prices([BENCHMARK, RISK_FREE])).reindex(index).fillna(0.0)
    funds.iloc[0] = 0.0  # bought at the first close
    bench, risk_free = funds[BENCHMARK], funds[RISK_FREE]

    default = strategies.params_dict(strategies.make(strategy))
    # keep_rank given as multiples of top_n is shown that way, so its effect isn't
    # mixed up with the effect of portfolio size.
    relative = "keep_rank" in grid and all(v.endswith("x") for v in grid["keep_rank"])

    def shown(name, params):
        if name == "keep_rank" and relative:
            return f"{params['keep_rank'] / params['top_n']:g}x"
        return _show(params[name])

    rows = []
    for column, k in zip(ids, numbers):
        m = backtest.metrics(returns[column].astype("float64"), risk_free, bench)
        rows.append({
            "id": column, **{name: shown(name, variants[k]) for name in grid},
            "CAGR": m["CAGR"], "Volatility": m["Volatility"], "Sharpe ratio": m["Sharpe ratio"],
            "Max drawdown": m["Max drawdown"], "Beta to SPY": m["Beta to SPY"],
            "Turnover per year": got[k]["turnover"], "Costs per year": got[k]["costs"],
            "Trades per rebalance": got[k]["trades"],
            "is_default": variants[k] == default, "params": json.dumps(variants[k]),
        })
    table = pd.DataFrame(rows).set_index("id")
    monthly = significance.monthly(returns.astype("float64"))
    edge = significance.market_adjusted(monthly, significance.monthly(bench),
                                        significance.monthly(risk_free))
    tests = significance.best_of_many(edge)
    table["alpha"] = tests["mean"] * 12
    table["alpha_t"] = tests["t"]
    table["p_alone"] = tests["p_alone"]
    table["adjusted_p"] = tests["adjusted_p"]

    spy = backtest.metrics(bench, risk_free, bench)
    meta = {
        "id": folder.name, "strategy": strategy, "preset": preset,
        "title": strategies.STRATEGIES[strategy][0].title,
        "created_at": created.isoformat(timespec="seconds"),
        "start": str(index[0].date()), "end": str(index[-1].date()),
        "signals_from": str(pd.Timestamp(start).date()),  # the first signal date allowed
        "grid": grid, "variants": len(table), "invalid": invalid, "failed": len(failed),
        "workers": workers, "seconds": round(seconds, 1),
        "code": code_version(), "data": data_version(data.lake),
        "summary": summarise(table, grid, spy),
    }
    table.reset_index().to_parquet(folder / "variants.parquet", index=False)
    returns.to_parquet(folder / "returns.parquet")
    funds.rename(columns={BENCHMARK: "benchmark", RISK_FREE: "risk_free"}).to_parquet(
        folder / "benchmark.parquet")
    (folder / "sweep.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


# ---------------------------------------------------------------- analysis


def _clean(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return value.item() if isinstance(value, np.generic) else value


def summarise(table: pd.DataFrame, grid: dict, spy: dict) -> dict:
    """What the sweep shows: where the variants sit against SPY, how the default
    compares with its neighbours, whether the best is more than luck, and which
    settings matter."""
    sharpe = table["Sharpe ratio"]
    best = table["alpha_t"].idxmax()
    summary = {
        "spy": {k: _clean(spy[k]) for k in ("CAGR", "Sharpe ratio", "Max drawdown")},
        "beat_spy_sharpe": float((sharpe > spy["Sharpe ratio"]).mean()),
        "beat_spy_cagr": float((table["CAGR"] > spy["CAGR"]).mean()),
        "sharpe": {q: float(sharpe.quantile(p)) for q, p in
                   (("min", 0), ("q25", 0.25), ("median", 0.5), ("q75", 0.75), ("max", 1))},
        "cagr": {q: float(table["CAGR"].quantile(p)) for q, p in
                 (("min", 0), ("q25", 0.25), ("median", 0.5), ("q75", 0.75), ("max", 1))},
        "significant": int((table["adjusted_p"] < 0.05).sum()),
        "significant_alone": int((table["p_alone"] < 0.05).sum()),
        "best": {"id": best, **{name: table.loc[best, name] for name in grid},
                 **{k: _clean(table.loc[best, k]) for k in (
                     "CAGR", "Sharpe ratio", "Max drawdown", "alpha", "alpha_t", "p_alone",
                     "adjusted_p")}},
        "default": None,
        "effects": {},
    }
    if table["is_default"].any():
        d = table.index[table["is_default"]][0]
        summary["default"] = {
            "id": d, "sharpe_rank": int((sharpe > sharpe[d]).sum()) + 1,
            **{k: _clean(table.loc[d, k]) for k in (
                "CAGR", "Sharpe ratio", "Max drawdown", "alpha", "alpha_t", "p_alone",
                "adjusted_p")}}
    for name in grid:
        if table[name].nunique() < 2:
            continue
        g = table.groupby(name, sort=False)
        summary["effects"][name] = [
            {"value": value, "variants": int(len(rows)),
             "median_sharpe": float(rows["Sharpe ratio"].median()),
             "median_cagr": float(rows["CAGR"].median()),
             "median_alpha": float(rows["alpha"].median()),
             "beat_spy_sharpe": float((rows["Sharpe ratio"] > spy["Sharpe ratio"]).mean())}
            for value, rows in g]
    return summary


def describe(meta: dict) -> list[str]:
    """A sweep's summary in plain sentences, for the command line and Ask."""
    s, n = meta["summary"], meta["variants"]
    best, default = s["best"], s["default"]
    lines = [
        f"{meta['title']}: {n:,} variants, {meta['start']} to {meta['end']}"
        + (f" ({meta['invalid']} invalid combinations left out)" if meta["invalid"] else "")
        + f". SPY: CAGR {s['spy']['CAGR']:.1%}, Sharpe ratio {s['spy']['Sharpe ratio']:.2f}.",
        f"Sharpe ratio across variants: median {s['sharpe']['median']:.2f}, middle half "
        f"{s['sharpe']['q25']:.2f} to {s['sharpe']['q75']:.2f}, range {s['sharpe']['min']:.2f} to "
        f"{s['sharpe']['max']:.2f}. {s['beat_spy_sharpe']:.0%} beat SPY's Sharpe ratio and "
        f"{s['beat_spy_cagr']:.0%} its return.",
    ]
    if default:
        lines.append(
            f"The default settings rank {default['sharpe_rank']:,} of {n:,} by Sharpe ratio "
            f"({default['Sharpe ratio']:.2f}); alpha {default['alpha']:+.1%} a year, "
            f"t {default['alpha_t']:.1f}, p-value {format_p(default['p_alone'])} alone and "
            f"{format_p(default['adjusted_p'])} as one of {n:,}.")
    settings = ", ".join(f"{k}={best[k]}" for k in meta["grid"])
    lines.append(
        f"Best by alpha t-statistic: {settings}. Alpha {best['alpha']:+.1%} a year, t "
        f"{best['alpha_t']:.1f}, Sharpe ratio {best['Sharpe ratio']:.2f}. Tested alone its "
        f"p-value is {format_p(best['p_alone'])}; as the best of {n:,} tries it is "
        f"{format_p(best['adjusted_p'])}.")
    lines.append(
        f"{s['significant']:,} of {n:,} variants have alpha that is significant at 5% after "
        f"allowing for the number tried ({s['significant_alone']:,} would look significant "
        "taken one at a time).")
    for name, rows in s["effects"].items():
        lines.append(f"Median Sharpe ratio by {name}: " + ", ".join(
            f"{r['value']} {r['median_sharpe']:.2f}" for r in rows))
    return lines


# ---------------------------------------------------------------- stored sweeps


def list_sweeps(data_dir: Path) -> list[dict]:
    """Finished sweeps, newest first."""
    root = sweeps_dir(data_dir)
    if not root.exists():
        return []
    found = []
    for folder in sorted(root.iterdir(), reverse=True):
        file = folder / "sweep.json"
        if SWEEP_ID.match(folder.name) and file.exists():
            found.append(json.loads(file.read_text(encoding="utf-8")))
    return found


def running(data_dir: Path) -> list[dict]:
    """Sweeps under way: their progress, from the file each one keeps updating."""
    root = sweeps_dir(data_dir)
    if not root.exists():
        return []
    found = []
    for folder in sorted(root.iterdir(), reverse=True):
        file = folder / "progress.json"
        if file.exists() and time.time() - file.stat().st_mtime < STALE_SECONDS:
            try:
                found.append(json.loads(file.read_text()))
            except ValueError:  # caught mid-write
                pass
    return found


def load(data_dir: Path, sweep_id: str) -> tuple[dict, pd.DataFrame]:
    if not SWEEP_ID.match(sweep_id):
        raise ValueError(f"not a sweep id: {sweep_id!r}")
    folder = sweeps_dir(data_dir) / sweep_id
    if not (folder / "sweep.json").exists():
        raise ValueError(f"no sweep {sweep_id!r}")
    meta = json.loads((folder / "sweep.json").read_text(encoding="utf-8"))
    return meta, pd.read_parquet(folder / "variants.parquet").set_index("id")


def launch(data_dir: Path, strategy: str, preset: str = "standard") -> None:
    """Start one of the strategy's preset sweeps as a separate process (from the web
    app), logging to <data dir>/sweeps/launch.log."""
    root = sweeps_dir(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    log = open(root / "launch.log", "ab")
    detach = {"start_new_session": True} if os.name == "posix" else {
        "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    subprocess.Popen([sys.executable, "-m", "crispyguide.cli", "sweep", "run", strategy,
                      "--preset", preset],
                     stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **detach)
