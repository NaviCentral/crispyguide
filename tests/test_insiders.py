"""Insider filings on the synthetic lake, where the right counts are known: what
counts as open-market buying, only what was public on the date, and how the
strategy, the models and the sweep use it."""

import numpy as np
import pandas as pd
import pytest
from synthetic import DATES, INSIDERS_FROM, build_lake, synthetic_tables

from crispyguide.ml import features, models, train
from crispyguide.research import backtest, strategies, sweep
from crispyguide.research.data import RISK_FREE, rebalance_dates


def at(data, day):
    return data.insider_activity([DATES[day]]).set_index("ticker")


def test_only_open_market_trades_in_shares_public_by_the_date_are_counted(tmp_path):
    data = build_lake(tmp_path / "lake")
    assert data.insider_coverage() == DATES[INSIDERS_FROM]
    a = at(data, 300)
    assert a.loc["S00", ["buyers_3m", "buyers_6m", "officer_buyers_6m"]].tolist() == [3, 3, 3]
    # A director and a large shareholder bought: two buyers, one of them an insider proper.
    assert a.loc["S04", ["buyers_6m", "officer_buyers_6m", "sellers_6m"]].tolist() == [2, 1, 0]
    assert a.loc["S12", ["buyers_6m", "sellers_6m"]].tolist() == [0, 2]
    assert a.loc["S12", "sell_value_6m"] > 0  # sales are filed with negative share counts
    # An option purchase, a grant and a restated filing are not trades.
    assert "S20" not in a.index
    # Nor are these decisions to buy in the market: a price nowhere near the day's,
    # purchases weeks after listing, and five insiders at one price on one day.
    assert not {"S16", "S28", "S32"} & set(a.index)
    # Filed on day 300: public that day, not the day before.
    assert a.loc["S36", "buyers_6m"] == 1 and "S36" not in at(data, 299).index
    # Three months on, the purchase has left the 3-month window but not the 6-month one.
    later = at(data, 380)
    assert later.loc["S36", ["buyers_3m", "buyers_6m"]].tolist() == [0, 1]


def test_a_lake_without_insider_filings_says_so(tmp_path):
    tables = synthetic_tables()
    del tables["insiders"]
    data = build_lake(tmp_path / "lake", tables)
    assert data.insider_coverage() is None and data.insider_activity([DATES[300]]).empty
    frame = features.build(data, [DATES[300]])
    assert frame[list(features.GROUPS["insider"])].isna().all().all()  # unknown, not zero
    with pytest.raises(ValueError, match="no insiders table"):
        backtest.screen(strategies.make("insider-buys"), data)


def test_insider_features_are_zero_when_nobody_traded_and_missing_before_filings_begin(tmp_path):
    data = build_lake(tmp_path / "lake")
    frame = features.build(data, [DATES[300]]).set_index("ticker")
    insider = list(features.GROUPS["insider"])
    assert frame[insider].notna().all().all()
    assert frame.loc["S00", "ins_buyers_6m"] == 3 and frame.loc["S01", "ins_buyers_6m"] == 0
    assert frame.loc["S12", "ins_sellers_6m"] == 2
    # Fifty million shares "bought": capped at 5% of the company.
    assert frame.loc["S36", "ins_buy_value_6m"] == features.INSIDER_VALUE_CAP

    tables = synthetic_tables()
    late = tables["insiders"]
    tables["insiders"] = late[late["date"] >= DATES[280]]
    recent = build_lake(tmp_path / "recent", tables)
    # Filings on record for only a few weeks: six months of activity can't be known.
    assert features.build(recent, [DATES[300]])[insider].isna().all().all()


def test_the_strategy_holds_clusters_and_keeps_empty_slots_in_tbills(tmp_path):
    data = build_lake(tmp_path / "lake")
    wide = {"top_n": "4", "window_months": "6", "max_mcap": "0"}  # any size of company
    strategy = strategies.make("insider-buys", {**wide, "officers_only": "false"})
    date, table, weights = backtest.screen(strategy, data)
    assert weights.to_dict() == pytest.approx({"S00": 0.25, "S04": 0.25, RISK_FREE: 0.5})
    assert table.index[0] == "S00" and table.loc["S36", "bought_share"] == 0.05
    # Officers and directors only (the default): S04's large shareholder doesn't count.
    assert backtest.screen(strategies.make("insider-buys", wide), data)[2].to_dict() == \
        pytest.approx({"S00": 0.25, RISK_FREE: 0.75})
    one = strategies.make("insider-buys", {**wide, "min_buyers": "1"})
    assert set(backtest.screen(one, data)[2].index) == {"S00", "S04", "S36", "S08"}
    # A size limit leaves out the companies above it.
    small = strategies.make("insider-buys", {**wide, "min_buyers": "1", "max_mcap": "900"})
    cap = backtest.screen(small, data)[1]["marketcap"]
    assert cap.max() <= 900 and len(cap) < len(table)
    with pytest.raises(ValueError, match="max_mcap"):
        strategies.make("insider-buys", {"min_mcap": "500", "max_mcap": "400"})

    result = backtest.run(strategy, data)
    assert result.rebalances["signal_date"].min() >= strategy.available_from(data)
    assert result.holdings.groupby("signal_date")["weight"].sum().to_numpy() == pytest.approx(1)


def test_insider_rankings_ignore_filings_made_after_the_date(tmp_path):
    data = build_lake(tmp_path / "lake")
    signal = [d for d in rebalance_dates(DATES, "monthly") if DATES.get_loc(d) >= 252][3]
    strategy = strategies.make("insider-buys", {"max_mcap": "0"})
    before = strategy.rank(data, [signal])[signal]

    tables = synthetic_tables()
    rush = pd.DataFrame([{
        "ticker": "S24", "date": signal + pd.Timedelta(days=1), "formtype": "4",
        "ownername": f"Late Buyer {k}", "isdirector": "N", "isofficer": "Y",
        "istenpercentowner": "N", "transactiondate": signal - pd.Timedelta(days=k),
        "securityadcode": "NA", "transactioncode": "P", "transactionshares": 1000,
        "transactionpricepershare": None, "transactionvalue": 20_000, "rownum": 9000 + k}
        for k in range(3)])
    tables["insiders"] = pd.concat([tables["insiders"], rush])
    after = strategy.rank(build_lake(tmp_path / "rewritten", tables), [signal])[signal]
    pd.testing.assert_frame_equal(before, after)
    assert before.loc["S24", "buyers"] == 0


def test_a_model_keeps_predicting_from_the_features_it_was_trained_on(tmp_path):
    data = build_lake(tmp_path / "lake")
    frame = features.build(data, [DATES[300], DATES[320]])
    frame["forward_return"] = np.linspace(-0.1, 0.1, len(frame))
    older = [name for name in features.FEATURES if name not in features.GROUPS["insider"]]
    y = features.target(frame)
    fitted = models.Ridge().fit(features.matrix(frame, names=older), y)
    assert set(fitted.coef) == set(older)
    # Given every feature that exists now, it uses only its own.
    everything = list(features.FEATURES)
    np.testing.assert_allclose(fitted.predict(features.matrix(frame, names=everything)),
                               fitted.predict(features.matrix(frame, names=older)))
    pytest.importorskip("xgboost")
    trees = models.Trees().fit(features.matrix(frame, sector=True, names=older), y)
    assert set(trees.booster.feature_names) == {*older, "sector"}
    np.testing.assert_allclose(
        trees.predict(features.matrix(frame, sector=True, names=everything)),
        trees.predict(features.matrix(frame, sector=True, names=older)))


def test_training_reports_what_the_insider_features_add(tmp_path):
    data = build_lake(tmp_path / "lake")
    report = train.train(data, tmp_path, min_train_months=3, model_names=("ridge",),
                         log=lambda m: None)
    added = report["ablations"]["insider"]
    assert added["model"] == "ridge" and added["months"] >= 2
    # On trial: tested every run, but the models that rank stocks don't use them.
    assert added["used"] is False and not set(added["features"]) & set(report["features"])
    assert set(report["features"]) == set(features.production())
    assert set(added["features"]) == set(features.GROUPS["insider"])
    assert added["ic_gain"] == pytest.approx(added["ic_with"] - added["ic_without"])
    # Asked not to, it skips the extra training.
    quick = train.train(data, tmp_path, min_train_months=3, model_names=("ridge",),
                        log=lambda m: None, ablate=())
    assert quick["ablations"] == {}


def test_an_insider_sweep_shares_the_filings_between_workers(tmp_path):
    build_lake(tmp_path / "lake")
    grid = {"min_buyers": ["1", "2"], "top_n": ["4"], "max_mcap": ["0"],
            "window_months": ["6"]}
    one = sweep.run(tmp_path / "lake", tmp_path, "insider-buys", grid, workers=1)
    two = sweep.run(tmp_path / "lake", tmp_path, "insider-buys", grid, workers=2)
    a = pd.read_parquet(tmp_path / "sweeps" / one / "returns.parquet")
    b = pd.read_parquet(tmp_path / "sweeps" / two / "returns.parquet")
    pd.testing.assert_frame_equal(a, b)
    assert a.abs().sum().sum() > 0
    assert sweep.expand("insider-buys", sweep.DEFAULT_GRIDS["insider-buys"])[1] == 0
