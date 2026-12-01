from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from crispyguide import store
from crispyguide.research import backtest, runs, strategies
from crispyguide.research.data import Dataset, rebalance_dates, to_returns
from crispyguide.research.strategies import ETF_UNIVERSES, StockFactorParams

DATES = pd.bdate_range("2020-01-01", periods=420)
SECTORS = ["Technology", "Healthcare", "Industrials", "Financial Services"]


def write_table(lake, name, frame):
    lake.mkdir(parents=True, exist_ok=True)
    frame = frame.copy()
    for column in ("date", "calendardate"):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column]).dt.date  # DuckDB sees DATE
    frame.to_parquet(lake / f"{name}.parquet", index=False)
    manifest = store.read_manifest(lake)
    manifest["tables"][name] = {
        "file": f"{name}.parquet",
        "size": (lake / f"{name}.parquet").stat().st_size,
        "rows": len(frame),
        "version": "test",
        "source": "test",
        "primary_key": [],
        "synced_at": datetime.now(timezone.utc).isoformat(),
    }
    store.write_manifest(lake, manifest)


def price_frame(ticker, closes, dates=DATES, volume=1e6):
    return pd.DataFrame(
        {"ticker": ticker, "date": dates, "close": closes, "closeadj": closes,
         "closeunadj": closes, "volume": volume}
    )


def synthetic_tables(fund_drift=0.0004):
    """Funds (SPY, BIL, the asset ETFs) and 40 stocks, one of which delists."""
    rng = np.random.default_rng(7)
    funds = []
    for ticker in sorted({*ETF_UNIVERSES["assets"], "BIL"}):
        if ticker == "BIL":
            r = np.full(len(DATES), 0.0001)
        else:
            r = fund_drift + rng.normal(0, 0.003, len(DATES)) + rng.normal(0, 0.0004)
        funds.append(price_frame(ticker, 100 * np.cumprod(1 + r)))
    funds = pd.concat(funds)

    stocks, daily, fundamentals, tickers = [], [], [], []
    quarter_ends = pd.date_range("2019-09-30", DATES[-1], freq="QE")
    for k in range(40):
        ticker = f"S{k:02d}"
        closes = 20 * np.cumprod(1 + rng.normal(0.0002 * (k % 5), 0.02, len(DATES)))
        dates = DATES[:300] if ticker == "S39" else DATES  # S39 delists on day 300
        closes = closes[: len(dates)]
        stocks.append(price_frame(ticker, closes, dates))
        daily.append(pd.DataFrame({"ticker": ticker, "date": dates, "marketcap": closes * 50.0}))
        for q in quarter_ends:
            fundamentals.append(
                {"ticker": ticker, "dimension": "ART", "calendardate": q,
                 "date": q + pd.Timedelta(days=40), "ebit": rng.uniform(1e7, 2e8),
                 "debt": 2e8, "cashneq": 1e8, "equity": rng.uniform(2e8, 1e9),
                 "gp": rng.uniform(1e8, 5e8), "assets": 1e9}
            )
        tickers.append({"table": "stocks", "ticker": ticker, "name": f"Stock {k}",
                        "exchange": "NYSE", "category": "Domestic Common Stock",
                        "sector": SECTORS[k % 4], "industry": "Things"})
    for ticker in funds["ticker"].unique():
        tickers.append({"table": "funds", "ticker": ticker, "name": f"Fund {ticker}",
                        "exchange": "NYSEARCA", "category": "ETF", "sector": None,
                        "industry": None})
    return {
        "funds": funds,
        "stocks": pd.concat(stocks),
        "daily": pd.concat(daily),
        "fundamentals": pd.DataFrame(fundamentals),
        "tickers": pd.DataFrame(tickers),
    }


def build_lake(path, tables):
    for name, frame in tables.items():
        write_table(path, name, frame)
    return Dataset(path)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return build_lake(tmp_path_factory.mktemp("lake"), synthetic_tables())


def test_rebalance_dates_are_last_trading_days():
    calendar = pd.DatetimeIndex(["2024-01-30", "2024-01-31", "2024-02-28", "2024-02-29",
                                 "2024-03-01"])
    assert rebalance_dates(calendar, "monthly").strftime("%m-%d").tolist() == [
        "01-31", "02-29", "03-01"]


def test_simulate_matches_hand_calculation():
    dates = pd.bdate_range("2024-01-01", periods=5)
    returns = pd.DataFrame({"A": [0, 0.10, 0.0, -0.10, 0.05], "B": [0, 0, 0.20, 0, 0]},
                           index=dates)
    schedule = [(dates[0], pd.Series({"A": 0.5, "B": 0.5})), (dates[2], pd.Series({"A": 1.0}))]
    daily, trades = backtest.simulate(returns, schedule, cost_bps=10, stop=dates[-1])

    # Day 0 buys from cash: 100% traded at 10 bps.
    # Day 2 before trading: A = 0.55, B = 0.60 of the start; drifted weights 0.478 / 0.522.
    traded = abs(1 - 0.55 / 1.15) + 0.60 / 1.15
    expected = [-0.001, 0.05, (1.15 / 1.05) * (1 - traded / 1e3) - 1, -0.10, 0.05]
    assert daily.to_numpy() == pytest.approx(expected)
    assert trades["turnover"].tolist() == pytest.approx([0.5, traded / 2])


def test_delisted_holding_turns_to_cash():
    dates = pd.bdate_range("2024-01-01", periods=4)
    prices = pd.DataFrame({"X": [10, 11, np.nan, np.nan], "Y": [10, 10, 10, 10.0]}, index=dates)
    daily, _ = backtest.simulate(
        to_returns(prices), [(dates[0], pd.Series({"X": 1.0}))], cost_bps=0, stop=dates[-1]
    )
    assert daily.to_numpy() == pytest.approx([0, 0.10, 0, 0])


def test_keep_rank_buffer_keeps_holdings_that_slip_a_little():
    strategy = strategies.StockFactors(StockFactorParams(top_n=3, keep_rank=40))
    table = pd.DataFrame({"rank": range(1, 51)}, index=[f"T{i}" for i in range(1, 51)])
    weights = strategy.select(table, pd.Index(["T35", "T50", "T2", "GONE"]))
    assert sorted(weights.index) == ["T1", "T2", "T35"]
    assert weights.sum() == pytest.approx(1.0)


def test_stock_ranks_ignore_everything_after_the_signal_date(tmp_path, dataset):
    signal = dataset.calendar[300]
    strategy = strategies.make("stock-factors", {"exclude_sectors": ""})
    before = strategy.rank(dataset, [signal])[signal]

    # Rewrite the future: prices after the signal triple, and a filing made the day
    # after the signal gives every stock enormous profits.
    tables = synthetic_tables()
    for name in ("stocks", "daily"):
        frame = tables[name]
        later = frame["date"] > signal
        for column in ("close", "closeadj", "closeunadj", "marketcap"):
            if column in frame:
                frame.loc[later, column] *= 3
    late = tables["fundamentals"].groupby("ticker").tail(1).copy()
    late["calendardate"] = signal
    late["date"] = signal + pd.Timedelta(days=1)
    late["ebit"] = late["gp"] = 1e12
    tables["fundamentals"] = pd.concat([tables["fundamentals"], late])
    after = strategy.rank(build_lake(tmp_path / "rewritten", tables), [signal])[signal]

    assert len(before) > 20
    pd.testing.assert_frame_equal(before, after)


def test_etf_rotation_goes_to_cash_when_nothing_beats_tbills(tmp_path):
    falling = build_lake(tmp_path / "lake", synthetic_tables(fund_drift=-0.001))
    strategy = strategies.make("etf-rotation")
    date = falling.calendar[-1]
    table = strategy.rank(falling, [date])[date]
    assert not table["beats_cash"].any()
    assert strategy.select(table, pd.Index([])).to_dict() == {"BIL": pytest.approx(1.0)}


@pytest.mark.parametrize("name", ["stock-factors", "etf-rotation"])
def test_backtest_runs_end_to_end_and_saves(tmp_path, dataset, name):
    strategy = strategies.make(name, {"exclude_sectors": ""} if name == "stock-factors" else {})
    result = backtest.run(strategy, dataset)

    first_trade = result.rebalances["trade_date"].iloc[0]
    assert result.daily.index[0] == first_trade
    assert result.daily.iloc[0][["benchmark", "risk_free"]].tolist() == [0, 0]
    assert result.rebalances["signal_date"].iloc[0] >= dataset.calendar[strategy.warmup]
    assert result.holdings.groupby("trade_date")["weight"].sum().to_numpy() == pytest.approx(1.0)
    assert np.isfinite(result.stats.loc["CAGR", "strategy"])
    if name == "stock-factors":
        assert "S39" not in set(result.holdings.loc[result.holdings.trade_date > DATES[299],
                                                    "ticker"])
        assert result.quantile_summary is not None

    run_id = runs.save(result, tmp_path, dataset.version)
    assert [m["id"] for m in runs.list_runs(tmp_path)] == [run_id]
    meta, frames = runs.load(tmp_path, run_id)
    assert meta["params"] == result.params
    pd.testing.assert_frame_equal(frames["daily"], result.daily, check_freq=False)
    with pytest.raises(ValueError):
        runs.load(tmp_path, "../../etc")


def test_bad_parameters_are_reported_by_name():
    with pytest.raises(ValueError, match="top_n must be int"):
        strategies.make("stock-factors", {"top_n": "lots"})
    with pytest.raises(ValueError, match="universe must be from"):
        strategies.make("etf-rotation", {"universe": "crypto"})
    with pytest.raises(ValueError, match="unknown parameter"):
        strategies.make("etf-rotation", {"nope": "1"})
