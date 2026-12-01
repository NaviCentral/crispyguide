import numpy as np
import pandas as pd
import pytest
from synthetic import DATES, build_lake, synthetic_tables

from crispyguide.research import backtest, runs, strategies
from crispyguide.research.data import rebalance_dates, to_returns
from crispyguide.research.strategies import StockFactorParams


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return build_lake(tmp_path_factory.mktemp("lake"))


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
    fundamentals = tables["fundamentals"]
    late = fundamentals[fundamentals["dimension"] == "ART"].groupby("ticker").tail(1).copy()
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


def test_price_panels_hold_exactly_the_rows(tmp_path):
    tables = synthetic_tables()
    stocks = tables["stocks"]
    stocks.loc[stocks.index[5], "closeadj"] = None  # a missing price stays missing
    data = build_lake(tmp_path / "lake", tables)
    long = data.query("SELECT ticker, date, closeadj FROM stocks")
    long["date"] = pd.to_datetime(long["date"]).dt.as_unit("ns")
    expected = long.pivot(index="date", columns="ticker", values="closeadj").reindex(data.calendar)
    expected.columns.name = None
    got = data._wide("SELECT ticker, date, closeadj FROM stocks", {})
    pd.testing.assert_frame_equal(got, expected, check_index_type=False, check_column_type=False,
                                  check_freq=False)
    assert got.isna().sum().sum() == expected.isna().sum().sum() > 0


def test_etf_rotation_before_the_tbill_fund_existed(tmp_path):
    tables = synthetic_tables()
    funds = tables["funds"]
    tables["funds"] = funds[~((funds["ticker"] == "BIL") & (funds["date"] < DATES[330]))]
    data = build_lake(tmp_path / "lake", tables)
    strategy = strategies.make("etf-rotation")
    date = data.calendar[300]  # BIL has no prices yet
    table = strategy.rank(data, [date])[date]
    # Cash counts as earning nothing, so funds with positive momentum are held.
    assert table["beats_cash"].equals(table["score"] > 0) and table["beats_cash"].any()
