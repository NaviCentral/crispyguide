"""Portfolio construction: sizing by risk, caps, the volatility target, the sector
limit, the model's veto and the blend, on inputs where the right answer is known,
and the same weights whoever asks for them."""

import numpy as np
import pandas as pd
import pytest
from synthetic import DATES, build_lake, synthetic_tables

from crispyguide.research import backtest, construction, strategies, sweep, track
from crispyguide.research.data import RISK_FREE, rebalance_dates

DAYS = pd.bdate_range("2024-01-01", periods=63)


def test_a_cap_shares_the_excess_among_the_rest():
    capped = construction.cap(pd.Series({"A": 0.5, "B": 0.3, "C": 0.2}), 0.4)
    assert capped.to_dict() == pytest.approx({"A": 0.4, "B": 0.36, "C": 0.24})
    # Once everything is at the cap, the rest is left over (it becomes T-bills).
    assert construction.cap(pd.Series({"A": 0.5, "B": 0.5}), 0.3).sum() == pytest.approx(0.6)


def test_sizing_by_risk_and_a_volatility_target():
    rng = np.random.default_rng(0)
    calm, wild = rng.normal(0, 0.01, 63), rng.normal(0, 0.02, 63)
    history = pd.DataFrame({"CALM": calm, "WILD": wild}, index=DAYS)
    equal = pd.Series({"CALM": 0.5, "WILD": 0.5})

    sized = construction.construct(equal, history, weighting="inverse_vol")
    ratio = history["WILD"].std() / history["CALM"].std()
    assert sized["CALM"] / sized["WILD"] == pytest.approx(ratio) and sized.sum() == pytest.approx(1)

    expected = history.mul(equal).sum(axis=1).std() * np.sqrt(252)
    targeted = construction.construct(equal, history, vol_target=expected / 2)
    assert targeted[RISK_FREE] == pytest.approx(0.5)  # half the risk: half in T-bills
    assert targeted["CALM"] == pytest.approx(0.25) and targeted.sum() == pytest.approx(1)
    untouched = construction.construct(equal, history, vol_target=expected * 2)
    assert untouched.to_dict() == pytest.approx(equal.to_dict())  # it never gears up

    # T-bills already in the picks are cash: they pass through and absorb the rest.
    with_cash = pd.Series({"CALM": 0.25, "WILD": 0.25, RISK_FREE: 0.5})
    out = construction.construct(with_cash, history, weighting="inverse_vol", max_weight=0.2)
    assert out.drop(RISK_FREE).max() <= 0.2 + 1e-12 and out.sum() == pytest.approx(1)
    assert out[RISK_FREE] > 0.5


def test_a_sector_limit_takes_the_next_best_from_elsewhere():
    ranks = pd.Series(range(1, 9), index=list("ABCDEFGH"))
    sectors = pd.Series(["Tech"] * 5 + ["Energy", "Health", "Energy"], index=list("ABCDEFGH"))
    free = strategies.top_with_buffer(ranks, pd.Index([]), 4, 4)
    assert list(free.index) == ["A", "B", "C", "D"]
    limited = strategies.top_with_buffer(ranks, pd.Index([]), 4, 4, sectors, 0.5)
    assert list(limited.index) == ["A", "B", "F", "G"]  # two from Tech, then the next best
    # A holding kept by the buffer counts toward its sector too.
    kept = strategies.top_with_buffer(ranks, pd.Index(["E"]), 4, 8, sectors, 0.5)
    assert list(kept.index) == ["E", "A", "F", "G"]
    with pytest.raises(ValueError, match="max_sector"):
        strategies.make("stock-factors", {"max_sector": "0"})


def test_cash_parked_by_a_volatility_target_earns_tbills(tmp_path):
    data = build_lake(tmp_path / "lake")
    nearly_all_cash = strategies.make("stock-factors", {"vol_target": "0.0001"})
    result = backtest.run(nearly_all_cash, data)
    held = result.holdings.groupby("signal_date")["weight"].sum()
    assert held.to_numpy() == pytest.approx(1.0)  # stocks plus T-bills: fully accounted for
    cash = result.holdings[result.holdings["ticker"] == RISK_FREE]["weight"]
    assert len(cash) == len(result.rebalances) and cash.min() > 0.99
    # The synthetic T-bill fund pays 0.01% a day, and so does this portfolio.
    assert result.daily["strategy"].iloc[5:].mean() == pytest.approx(0.0001, abs=2e-5)
    assert "Trades per rebalance" in result.stats.index


def test_the_models_veto_drops_its_worst_fifth(tmp_path):
    from crispyguide.ml import predict, train

    data = build_lake(tmp_path / "lake")
    plain = strategies.make("stock-factors")
    vetoed = strategies.make("stock-factors", {"avoid_model": "ridge"})
    with pytest.raises(ValueError, match="scripts/ml.py train"):
        backtest.screen(vetoed, data)
    train.train(data, tmp_path, min_train_months=3, model_names=("ridge",), log=lambda m: None)

    date, table, _ = backtest.screen(vetoed, data)
    scores = predict.ranked(data, "ridge", [date])[date]["score"]
    worst = set(scores.index[scores <= 0.2])
    everyone = set(backtest.screen(plain, data)[1].index)
    assert worst & everyone and not worst & set(table.index)
    assert set(table.index) == everyone - worst and table["model_score"].min() > 0.2

    first = pd.Timestamp(predict.meta(data, "ridge")["first_prediction"])
    assert vetoed.available_from(data) == first and plain.available_from(data) is None
    assert backtest.run(vetoed, data).rebalances["signal_date"].min() == first
    assert "Veto by" in vetoed.status(data) and plain.status(data) is None


def test_a_blend_holds_both_parts_in_their_shares(tmp_path):
    from crispyguide.portfolio import db, holdings, trades

    data = build_lake(tmp_path / "lake")
    blend = strategies.make("blend", {"sleeve": "stock-factors", "core": "etf-rotation",
                                      "sleeve_weight": "0.3"})
    date, table, weights = backtest.screen(blend, data)
    stocks = weights[weights.index.isin(table.index[table["part"] == "sleeve"])]
    assert weights.sum() == pytest.approx(1.0) and stocks.sum() == pytest.approx(0.3)
    assert len(stocks) == 20 and len(weights) > 20

    result = backtest.run(blend, data)
    alone = backtest.run(strategies.make("stock-factors"), data,
                         start=result.rebalances["signal_date"].min())
    assert result.daily["strategy"].std() < alone.daily["strategy"].std()  # steadier than stocks
    assert result.holdings.groupby("signal_date")["weight"].sum().to_numpy() == pytest.approx(1)

    # A trade list for it buys funds and stocks alike.
    account = db.create_account(tmp_path, "Test")
    db.save_snapshot(tmp_path, account, data.calendar[-1],
                     pd.DataFrame(columns=["symbol", "quantity"]), cash=100_000.0)
    listed = trades.trade_list(blend, data, holdings.holdings(data, tmp_path, account), 100_000)
    assert set(weights.index) >= set(listed.orders["symbol"]) and len(listed.orders) > 20


def test_tracking_and_backtesting_size_positions_identically(tmp_path):
    signals = [d for d in rebalance_dates(DATES, "monthly") if DATES.get_loc(d) >= 252][1:4]
    params = {"weighting": "inverse_vol", "vol_target": 0.05, "max_weight": 0.3}
    track.add(tmp_path, "sized", "etf-rotation", params)
    tables = synthetic_tables()
    for k, signal in enumerate(signals[:2]):
        day = DATES[DATES.get_loc(signal) + 1]
        lake = build_lake(tmp_path / f"lake{k}", {
            name: t[t["date"] <= day] if "date" in t else t for name, t in tables.items()})
        assert [o.status for o in track.record_due(lake, tmp_path)] == ["recorded"]

    end = DATES[DATES.get_loc(signals[2])]  # before a third month would trade
    data = build_lake(tmp_path / "now", {
        name: t[t["date"] <= end] if "date" in t else t for name, t in tables.items()})
    record = track.performance(data, tmp_path, "sized")
    tested = backtest.run(strategies.from_params("etf-rotation", params), data, start=signals[0])
    pd.testing.assert_series_equal(record.daily["strategy"], tested.daily["strategy"])
    picks = track.picks(tmp_path, track.track(tmp_path, "sized")["id"])
    assert RISK_FREE in set(picks["ticker"])  # the target parked some of it in T-bills
    assert picks.groupby("signal_date")["weight"].sum().to_numpy() == pytest.approx(1.0)


def test_construction_sweeps_run_and_report_trades(tmp_path):
    build_lake(tmp_path / "lake")
    grid = {"top_n": ["3"], "weighting": ["equal", "inverse_vol"], "vol_target": ["0", "0.01"]}
    sweep_id = sweep.run(tmp_path / "lake", tmp_path, "etf-rotation", grid, workers=1)
    meta, table = sweep.load(tmp_path, sweep_id)
    assert len(table) == 4 and table["Trades per rebalance"].notna().all()
    # A volatility target halves risk or thereabouts: it shows in the results.
    by_target = table.groupby("vol_target")["Volatility"].mean()
    assert by_target["0.01"] < by_target["0.0"]
    assert sweep.grid_for("blend", "standard") is None
    assert set(sweep.grid_for("blend", "construction")) >= {"core", "sleeve", "sleeve_weight"}


@pytest.mark.parametrize("preset", ["standard", "construction"])
def test_every_built_in_grid_is_fully_valid_or_says_why(preset):
    # A grid that silently loses half its variants (keep_rank below top_n, say) tests
    # less than it claims. Only stock-factors' all-weights-zero combinations may drop.
    for name, grid in sweep.GRIDS[preset].items():
        variants, invalid = sweep.expand(name, grid)
        allowed = 48 if (name, preset) == ("stock-factors", "standard") else 0
        assert invalid == allowed and len(variants) > 1, (name, preset, invalid)
