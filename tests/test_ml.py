"""The ML pipeline on the synthetic lake: features use only what was public, labels
are the next holding period, training never learns from a month before its returns
are complete, and trained models plug into the backtester and the screener."""

import shutil

import numpy as np
import pandas as pd
import pytest
from synthetic import DATES, build_lake, synthetic_tables

from crispyguide.ml import features, predict, train
from crispyguide.research import backtest, strategies
from crispyguide.research.data import rebalance_dates

MIN = 3  # months before the first prediction: the synthetic lake has about nine


def signals(data):
    return [d for d in rebalance_dates(data.calendar, "monthly")
            if data.calendar.get_loc(d) >= features.WARMUP]


def quiet(message):
    pass


def rewrite_after(tables, cutoff):
    """Change every price after the cutoff, differently for different stocks, and add a
    filing the day after with enormous profits."""
    for name in ("stocks", "daily", "funds"):
        frame = tables[name]
        later = frame["date"] > cutoff
        odd = frame["ticker"].str[-1].isin(list("13579"))
        for column in ("close", "closeadj", "closeunadj", "marketcap"):
            if column in frame:
                frame.loc[later & odd, column] *= 3
                frame.loc[later & ~odd, column] *= 0.5
    fundamentals = tables["fundamentals"]
    late = fundamentals[fundamentals["dimension"] == "ART"].groupby("ticker").tail(1).copy()
    late["calendardate"] = cutoff
    late["date"] = cutoff + pd.Timedelta(days=1)
    for column in ("ebit", "gp", "revenue", "netinc", "ncfo", "fcf", "equity"):
        late[column] = 1e12
    # And a quarter filed the day after, with profits as large.
    quarter = fundamentals[fundamentals["dimension"] == "ARQ"].groupby("ticker").tail(1).copy()
    quarter["calendardate"] = quarter["calendardate"] + pd.offsets.QuarterEnd(1)
    quarter["date"] = cutoff + pd.Timedelta(days=1)
    quarter["netinccmnusd"] = 1e12
    tables["fundamentals"] = pd.concat([fundamentals, late, quarter])
    # Every company announces results on the day itself (its reaction isn't complete
    # until the day after) and the day after.
    events = tables["events"]
    companies = events["ticker"].drop_duplicates()
    extra = [pd.DataFrame({"ticker": companies, "date": cutoff + pd.Timedelta(days=days),
                           "eventcodes": "22"}) for days in (0, 1)]
    tables["events"] = pd.concat([events, *extra]).drop_duplicates(["ticker", "date"],
                                                                   keep="last")
    # And every company files a rewritten annual report: on the day itself (which
    # may be after the close) and the day after.
    reports = tables["filing_changes"]
    for days, tag in ((0, "8"), (1, "9")):
        new = reports.copy()
        new["filed"] = cutoff + pd.Timedelta(days=days)
        new["accession"] = new["accession"].str[:-1] + tag
        new["risk_cosine"], new["risk_new_share"] = 0.2, 0.9 - new["cik"] / 1e5
        tables["filing_changes"] = pd.concat([tables["filing_changes"], new])
    # Short interest for the last few settlement dates, which FINRA hadn't published
    # by the cutoff, comes out ten times higher; so does one for the cutoff itself.
    shorts = tables["short_interest"].copy()
    unpublished = shorts["settlement"] > cutoff - pd.Timedelta(days=9)
    shorts.loc[unpublished, "short_interest"] *= 10
    today = shorts[shorts["settlement"] == shorts["settlement"].max()].assign(settlement=cutoff)
    tables["short_interest"] = pd.concat([shorts, today]).drop_duplicates(
        ["settlement", "symbol"], keep="last")
    return tables


def test_features_use_only_what_was_public_on_the_date(tmp_path):
    data = build_lake(tmp_path / "lake")
    signal = signals(data)[3]
    before = features.build(data, [signal])
    rewritten = build_lake(tmp_path / "rewritten", rewrite_after(synthetic_tables(), signal))
    after = features.build(rewritten, [signal])
    # Every signal has values here, bar the one that needs three years of history and the
    # customers' (no report here names one: test_customers.py).
    shown = [name for name in features.FEATURES
             if name != "iss_shares_3y" and name not in features.GROUPS["customers"]]
    assert len(before) > 20 and before[shown].notna().mean().min() > 0.5
    pd.testing.assert_frame_equal(before, after)


def test_filings_signals_are_built_but_on_trial(tmp_path):
    data = build_lake(tmp_path / "lake")
    signal = signals(data)[3]
    frame = features.build(data, [signal]).set_index("ticker")
    # The latest report's measures, as filed before the date: S02's risk factors are
    # 0.002 less similar than S00's.
    assert frame.loc["S00", "fil_risk_same"] == pytest.approx(0.99)
    assert frame.loc["S02", "fil_risk_same"] == pytest.approx(0.988)
    assert frame.loc["S14", "fil_risk_new"] == pytest.approx(0.05)
    assert frame.loc["S06", "fil_risk_new"] == pytest.approx(0.11)
    assert frame.loc["S00", "fil_report_same"] == pytest.approx(0.995)
    assert frame.loc["S04", "fil_report_same"] == pytest.approx(0.991)
    assert features.GROUPS["filings"] == ("fil_report_same", "fil_risk_same", "fil_risk_new")
    assert "filings" in features.CANDIDATES
    assert not set(features.GROUPS["filings"]) & set(features.production())
    # Without the table the signals are missing, and everything else is unchanged.
    plain = {k: v for k, v in synthetic_tables().items() if k != "filing_changes"}
    bare = features.build(build_lake(tmp_path / "plain", plain), [signal]).set_index("ticker")
    assert bare[list(features.GROUPS["filings"])].isna().all().all()
    used = features.production()
    pd.testing.assert_frame_equal(bare[used], frame[used])


def test_labels_are_the_next_holding_period(tmp_path):
    data = build_lake(tmp_path / "lake")
    dates = signals(data)
    labels, known_on = features.forward_returns(data, dates)
    calendar, prices = data.calendar, data.stock_prices()
    start = calendar[calendar.get_loc(dates[0]) + 1]  # bought at the next day's close
    end = calendar[calendar.get_loc(dates[1]) + 1]  # sold at the next rebalance's trade
    got = labels[labels["date"] == dates[0]].set_index("ticker")["forward_return"]
    assert got["S03"] == pytest.approx(prices.loc[end, "S03"] / prices.loc[start, "S03"] - 1)
    assert known_on[dates[0]] == end and dates[-1] not in known_on
    after_delisting = [d for d in known_on if d > DATES[300]][0]
    held_as_cash = labels[(labels["date"] == after_delisting) & (labels["ticker"] == "S39")]
    assert held_as_cash["forward_return"].iloc[0] == 0.0


def test_walk_forward_only_learns_from_months_already_complete(tmp_path):
    data = build_lake(tmp_path / "lake")
    dates = signals(data)
    frame = features.build(data, dates)
    labels, known_on = features.forward_returns(data, dates)
    frame = frame.merge(labels, on=["date", "ticker"], how="left")
    wf = train.walk_forward(frame, known_on, "ridge", min_train_months=MIN)
    assert len(wf.windows) >= 3 and wf.windows["months"].iloc[0] == MIN
    for w in wf.windows.itertuples():
        assert w.label_through <= w.date  # every return learned from had finished
        assert w.last <= dates[dates.index(w.date) - 2]  # so the month before never counts
    assert set(wf.predictions["date"]) == set(wf.windows["date"])


def test_predictions_dont_change_when_the_future_does(tmp_path):
    data = build_lake(tmp_path / "a" / "lake")
    cutoff = signals(data)[-3]
    train.train(data, tmp_path / "a", min_train_months=MIN, model_names=("ridge",), log=quiet)
    rewritten = build_lake(tmp_path / "b" / "lake", rewrite_after(synthetic_tables(), cutoff))
    train.train(rewritten, tmp_path / "b", min_train_months=MIN, model_names=("ridge",),
                log=quiet)

    def up_to_cutoff(folder):
        p = pd.read_parquet(folder / "ml" / "ridge" / "predictions.parquet")
        return p[p["date"] <= cutoff].reset_index(drop=True)

    before, after = up_to_cutoff(tmp_path / "a"), up_to_cutoff(tmp_path / "b")
    assert before["date"].nunique() >= 2
    pd.testing.assert_frame_equal(before, after)
    # And the rewrite did change what came after, so the test can tell.
    later = pd.read_parquet(tmp_path / "b" / "ml" / "ridge" / "predictions.parquet")
    assert len(later) > len(after)


@pytest.mark.parametrize("model", ["ridge", "xgb"])
def test_a_trained_model_ranks_for_the_backtester_and_screener(tmp_path, model):
    if model == "xgb":
        pytest.importorskip("xgboost")
    data = build_lake(tmp_path / "lake")
    report = train.train(data, tmp_path, min_train_months=MIN, model_names=(model,), log=quiet)
    evaluation = report["models"][model]["evaluation"]
    assert evaluation["months"] >= 3 and -1 <= evaluation["mean_ic"] <= 1
    assert report["models"]["stock-factors"]["evaluation"]["months"] == evaluation["months"]

    strategy = strategies.make("ml-stocks", {"model": model, "top_n": "5", "keep_rank": "10"})
    result = backtest.run(strategy, data)
    meta = predict.meta(data, model)
    assert str(result.rebalances["signal_date"].min().date()) == meta["first_prediction"]
    assert result.ic_summary is not None and (result.holdings["weight"] > 0).all()
    date, table, weights = backtest.screen(strategy, data)
    assert len(weights) == 5 and table["rank"].iloc[0] == 1
    assert "trained" in strategy.status(data) and strategy.cache_key(data)


def test_dates_after_training_are_scored_by_the_final_model(tmp_path):
    cut = DATES[-45]
    full = synthetic_tables()
    short = {name: t[t["date"] <= cut] if "date" in t else t for name, t in full.items()}
    trained = build_lake(tmp_path / "then" / "lake", short)
    train.train(trained, tmp_path / "then", min_train_months=MIN, model_names=("ridge",),
                log=quiet)
    now = build_lake(tmp_path / "now" / "lake", full)
    shutil.copytree(tmp_path / "then" / "ml", tmp_path / "now" / "ml")

    dates = signals(now)
    since = [d for d in dates if d > cut]
    tables = predict.ranked(now, "ridge", dates)
    assert since and set(since) <= set(tables)  # scored by the final model
    assert dates[0] not in tables  # before any honest prediction: none
    stored = pd.read_parquet(tmp_path / "now" / "ml" / "ridge" / "predictions.parquet")
    assert set(tables) == (set(stored["date"]) & set(dates)) | set(since)


def test_without_a_trained_model_the_strategy_says_how_to_train_one(tmp_path):
    data = build_lake(tmp_path / "lake")
    with pytest.raises(ValueError, match="scripts/ml.py train"):
        backtest.screen(strategies.make("ml-stocks"), data)


def test_the_command_line_trains_and_reports(tmp_path, monkeypatch, capsys):
    pytest.importorskip("xgboost")
    from crispyguide import cli

    build_lake(tmp_path / "lake")
    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    assert cli.main(["ml", "status"]) == 1
    assert cli.main(["ml", "train", "--device", "cpu", "--min-train-months", str(MIN)]) == 0
    capsys.readouterr()
    assert cli.main(["ml", "status"]) == 0
    out = capsys.readouterr().out
    for title in ("Gradient-boosted trees", "Linear (ridge regression)", "Stock-factors score"):
        assert title in out
    assert cli.main(["ml", "train", "--device", "cpu", "--min-train-months", "50"]) == 2


def test_slow_labels_span_three_holding_periods(tmp_path):
    data = build_lake(tmp_path / "lake")
    dates = signals(data)
    labels, known_on = features.forward_returns(data, dates, months=3)
    calendar, prices = data.calendar, data.stock_prices()
    start = calendar[calendar.get_loc(dates[0]) + 1]
    end = calendar[calendar.get_loc(dates[3]) + 1]  # the trade three rebalances on
    got = labels[labels["date"] == dates[0]].set_index("ticker")["forward_return"]
    assert got["S03"] == pytest.approx(prices.loc[end, "S03"] / prices.loc[start, "S03"] - 1)
    assert known_on[dates[0]] == end
    assert not set(dates[-3:]) & set(known_on)  # no three months after them yet
    assert features.label(1) == "forward_return" and features.label(3) == "forward_return_3m"


def test_the_slow_model_leaves_out_returns_still_running(tmp_path):
    pytest.importorskip("xgboost")
    data = build_lake(tmp_path / "lake")
    dates = signals(data)
    frame = features.build(data, dates)
    labels, known_on = features.forward_returns(data, dates, months=3)
    frame = frame.merge(labels.rename(columns={"forward_return": features.label(3)}),
                        on=["date", "ticker"], how="left")
    wf = train.walk_forward(frame, known_on, "xgb_3m", min_train_months=2)
    assert len(wf.windows) >= 2 and wf.windows["months"].iloc[0] == 2
    for w in wf.windows.itertuples():
        assert w.label_through <= w.date  # every return learned from had finished
        assert w.last <= dates[dates.index(w.date) - 4]  # so the three months before don't count


def test_the_slow_model_is_scored_on_both_horizons_and_against_the_first(
        tmp_path, capsys, monkeypatch):
    pytest.importorskip("xgboost")
    from crispyguide import cli
    from crispyguide.ml import models

    # Two months stand in for three: the synthetic lake has nine month ends, too few
    # for returns over three months to be scored more than once.
    monkeypatch.setattr(models.SlowTrees, "horizon", 2)
    monkeypatch.setattr(train, "SLOW", 2)
    monkeypatch.setattr(train, "HORIZONS", (1, 2))
    monkeypatch.setattr(train, "SLOW_EVALUATION", "evaluation_2m")
    data = build_lake(tmp_path / "lake")
    report = train.train(data, tmp_path, min_train_months=1, model_names=("xgb", "xgb_3m"),
                         log=quiet, ablate=("filings",))
    fast, slow = report["models"]["xgb"], report["models"]["xgb_3m"]
    assert (fast["horizon_months"], slow["horizon_months"]) == (1, 2)
    for model in (fast, slow, report["models"]["stock-factors"]):
        assert model["evaluation"]["horizon_months"] == 1
        assert model["evaluation_2m"]["horizon_months"] == 2
    # It starts later (two months of returns must finish, not one) and is compared
    # with the first model on the months both ranked, against each kind of return.
    assert predict.meta(data, "xgb_3m")["first_prediction"] > \
        predict.meta(data, "xgb")["first_prediction"]
    against = slow["against"]
    assert against["model"] == "xgb"
    for key, months in (("1m", 1), ("2m", 2)):
        compared = against[key]
        assert compared["months"] >= 2 and compared["horizon_months"] == months
        assert compared["ic_gain"] == pytest.approx(compared["ic_with"] - compared["ic_without"])
    # Each is retrained with the signals on trial, against its own kind of return.
    assert report["ablations"]["filings"]["horizon_months"] == 1
    assert slow["ablations"]["filings"]["horizon_months"] == 2
    assert slow["ablations"]["filings"]["model"] == "xgb_3m"

    cli._print_ml_report(report)
    out = capsys.readouterr().out
    assert "Trees, three-month returns against Gradient-boosted trees" in out
    assert "Ranking the next 2 months' returns" in out
    assert "to xgb_3m ranking 2-month returns" in out
    assert "The same scores against the return over the next 2 months" in out

    strategy = strategies.make("ml-stocks", {"model": "xgb_3m", "top_n": "5", "keep_rank": "10",
                                             "rebalance": "quarterly"})
    result = backtest.run(strategy, data)
    quarter_ends = set(rebalance_dates(data.calendar, "quarterly"))
    assert set(result.rebalances["signal_date"]) <= quarter_ends
    assert "three-month" in strategy.status(data)
    veto = strategies.make("stock-factors", {"avoid_model": "xgb_3m", "top_n": "5",
                                             "keep_rank": "10"})
    assert len(backtest.screen(veto, data)[2]) == 5


def test_overlapping_returns_widen_the_error(tmp_path):
    steady = pd.Series([0.02, 0.03, 0.01, 0.04, 0.02, 0.03, 0.01, 0.04])
    assert train.t_stat(steady) == pytest.approx(
        steady.mean() / steady.std() * len(steady) ** 0.5)
    runs = pd.Series([0.05, 0.05, 0.05, 0.05, -0.01, -0.01, -0.01, -0.01])
    assert 0 < train.t_stat(runs, overlap=2) < train.t_stat(runs)
    assert train.t_stat(pd.Series([0.1])) is None


def test_the_averaged_model_is_the_mean_of_its_members(tmp_path):
    pytest.importorskip("xgboost")
    from crispyguide.ml import models

    data = build_lake(tmp_path / "lake")
    dates = signals(data)
    frame = features.build(data, dates)
    labels, _ = features.forward_returns(data, dates)
    frame = frame.merge(labels, on=["date", "ticker"], how="left")
    frame = frame.dropna(subset=["forward_return"])
    x, y = features.matrix(frame, sector=True), features.target(frame)
    members = models.AveragedTrees.members
    averaged = models.AveragedTrees().fit(x, y)
    alone = [models.Trees(seed=seed).fit(x, y).predict(x) for seed in range(members)]
    assert len(averaged.models) == members
    np.testing.assert_allclose(averaged.predict(x), np.mean(alone, axis=0), rtol=1e-5, atol=1e-7)
    # Its first member is the plain model; the others drew different samples.
    np.testing.assert_allclose(alone[0], models.Trees().fit(x, y).predict(x), rtol=1e-6)
    assert not np.allclose(alone[0], alone[1])
    assert sum(averaged.importance().values()) == pytest.approx(1.0)
    averaged.save(tmp_path)
    assert len(list(tmp_path.glob("xgb-*.json"))) == members
    again = models.AveragedTrees.load(tmp_path)
    np.testing.assert_allclose(again.predict(x), averaged.predict(x), rtol=1e-6)
    assert models.uses_sector("xgb_avg") and not models.uses_sector("ridge")


def test_training_reports_how_far_it_moved_each_models_picks(tmp_path, capsys):
    pytest.importorskip("xgboost")
    from crispyguide import cli

    names = ("xgb", "xgb_avg")
    data = build_lake(tmp_path / "lake")
    first = train.train(data, tmp_path, min_train_months=MIN, model_names=names, log=quiet,
                        ablate=())
    assert "stability" not in first["models"]["xgb"]  # no earlier training to compare with
    # The average is compared with the single model on the months both ranked.
    assert first["models"]["xgb_avg"]["against"]["model"] == "xgb"
    assert first["models"]["xgb_avg"]["against"]["1m"]["months"] >= 2

    # Trained again on the same data: the same predictions.
    second = train.train(data, tmp_path, min_train_months=MIN, model_names=names, log=quiet,
                         ablate=())
    for name in names:
        same = second["models"][name]["stability"]
        assert same["identical"] and same["top20_shared"] == 1.0
        assert same["previous"] == first["trained_at"] and same["months"] >= 3
        assert predict.meta(data, name)["stability"] == same
    cli._print_ml_report(second)
    assert "unchanged since" in capsys.readouterr().out

    # The vendor revises some companies' history: the picks move, and the report says so.
    revised = synthetic_tables()
    restated = revised["fundamentals"]["ticker"].str[-1].isin(list("02468"))
    revised["fundamentals"].loc[restated, ["gp", "ebit"]] *= 1.8
    third = train.train(build_lake(tmp_path / "revised", revised), tmp_path,
                        min_train_months=MIN, model_names=names, log=quiet, ablate=())
    moved = third["models"]["xgb"]["stability"]
    assert not moved["identical"] and moved["rank_correlation"] < 1
    assert 0 < moved["top20_shared"] <= 1 and moved["previous"] == second["trained_at"]
    cli._print_ml_report(third)
    assert "of its top 20" in capsys.readouterr().out

    strategy = strategies.make("ml-stocks", {"model": "xgb_avg", "top_n": "5", "keep_rank": "10"})
    assert len(backtest.screen(strategy, data)[2]) == 5
    assert "average of" in strategy.status(data)
