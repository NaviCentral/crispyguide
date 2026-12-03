"""Forward tracking on the synthetic lake: a month is recorded once, only while its
trade is fresh, its picks are never recomputed, and replaying them gives exactly
what the backtester gets from the same month ends."""

import json

import pandas as pd
import pytest
from synthetic import DATES, RENAME, build_lake, synthetic_tables

from crispyguide.ask.tools import Toolbox
from crispyguide.research import backtest, strategies, track
from crispyguide.research.data import rebalance_dates

SIGNALS = [d for d in rebalance_dates(DATES, "monthly") if DATES.get_loc(d) >= 252][:-1]


def trade_after(signal):
    return DATES[DATES.get_loc(signal) + 1]


def lake_until(path, day, tables=None):
    """The lake as the scheduler saw it on the morning after `day`'s close."""
    tables = tables or synthetic_tables()
    return build_lake(path, {name: t[t["date"] <= day] if "date" in t else t
                             for name, t in tables.items()})


def statuses(outcomes):
    return {o.track: o.status for o in outcomes}


def test_a_month_end_is_final_once_the_next_close_is_in():
    signal = SIGNALS[1]
    assert track.month_end(DATES[: DATES.get_loc(signal) + 1])[0] == SIGNALS[0]
    assert track.month_end(DATES[: DATES.get_loc(signal) + 2]) == (signal, trade_after(signal))
    # On the first trading day of a month, before its close, the month has closed too.
    upto = DATES[: DATES.get_loc(signal) + 1]
    assert track.month_closed(upto, trade_after(signal)) == signal
    assert track.month_closed(upto, signal) == SIGNALS[0]  # still in the month
    assert track.month_closed(upto, signal + pd.Timedelta(days=30)) == SIGNALS[0]  # stale data


def test_a_month_is_recorded_once_while_its_trade_is_fresh(tmp_path):
    signal = SIGNALS[1]
    data = lake_until(tmp_path / "lake", trade_after(signal))
    track.ensure_defaults(tmp_path)
    assert statuses(track.record_due(data, tmp_path)) == {
        "stock-factors": "recorded", "etf-rotation": "recorded",
        "ml-stocks xgb_avg": "failed", "ml-stocks xgb": "failed",
        "ml-stocks ridge": "failed"}  # no model trained here
    assert set(statuses(track.record_due(data, tmp_path)).values()) >= {"already"}

    t = track.track(tmp_path, "stock-factors")
    picked = track.picks(tmp_path, t["id"])
    assert len(picked) == 20 and picked["weight"].sum() == pytest.approx(1.0)
    (entry,) = track.entries(tmp_path, t["id"]).itertuples()
    assert (entry.signal_date, entry.trade_date, entry.days_late) == (
        signal, trade_after(signal), 0)

    later = lake_until(tmp_path / "later", DATES[DATES.get_loc(trade_after(SIGNALS[2])) + 4])
    assert set(statuses(track.record_due(later, tmp_path)).values()) == {"late"}
    assert len(track.entries(tmp_path, t["id"])) == 1  # four closes on: not recorded


def test_recorded_picks_are_never_recomputed(tmp_path):
    signal = SIGNALS[1]
    track.add(tmp_path, "rotation", "etf-rotation")
    track.record_due(lake_until(tmp_path / "a", trade_after(signal)), tmp_path)
    before = track.picks(tmp_path, track.track(tmp_path, "rotation")["id"])

    rewritten = synthetic_tables()
    funds = rewritten["funds"]
    past = (funds["date"] <= signal) & funds["ticker"].isin(["TLT", "GLD", "DBC"])
    funds["closeadj"] = funds["closeadj"].where(~past, funds["closeadj"] * 2)  # a different past
    again = lake_until(tmp_path / "b", trade_after(signal), rewritten)
    assert statuses(track.record_due(again, tmp_path)) == {"rotation": "already"}
    pd.testing.assert_frame_equal(before, track.picks(tmp_path, track.track(
        tmp_path, "rotation")["id"]))


@pytest.mark.parametrize("name", ["stock-factors", "etf-rotation"])
def test_the_record_replays_exactly_as_the_backtester_does(tmp_path, name):
    first, second, third = SIGNALS[1], SIGNALS[2], SIGNALS[3]
    track.add(tmp_path, name, name)
    for k, signal in enumerate((first, second)):
        data = lake_until(tmp_path / f"lake{k}", trade_after(signal))
        assert statuses(track.record_due(data, tmp_path)) == {name: "recorded"}

    end = DATES[DATES.get_loc(trade_after(third)) - 1]  # before a third month would trade
    data = lake_until(tmp_path / "now", end)
    record = track.performance(data, tmp_path, name)
    tested = backtest.run(strategies.make(name), data, start=first)
    assert list(tested.rebalances["signal_date"]) == [first, second]
    pd.testing.assert_series_equal(record.daily["strategy"], tested.daily["strategy"])
    assert record.stats["total_return"] == pytest.approx(
        tested.stats.loc["Total return", "strategy"])
    assert record.stats["months"] == 2 and len(record.forward_ic) == 1


def test_a_ticker_renamed_after_its_pick_keeps_its_prices(tmp_path):
    old, new, renamed_on = RENAME
    data = build_lake(tmp_path / "lake")
    tid = track.add(tmp_path, "manual", "stock-factors")
    signal = [d for d in rebalance_dates(DATES, "monthly") if d < renamed_on][-2]
    trade = trade_after(signal)
    with track.connect(tmp_path) as con:  # a pick recorded under the ticker of the time
        con.execute("INSERT INTO entries VALUES (?, ?, ?, ?, 0, NULL, NULL)",
                    (tid, str(signal.date()), str(trade.date()), "2020-01-01T00:00:00+00:00"))
        con.execute("INSERT INTO picks VALUES (?, ?, ?, 1.0)", (tid, str(signal.date()), old))
    record = track.performance(data, tmp_path, "manual")
    prices = data.prices([new])[new]
    expected = prices.iloc[-1] / prices.loc[trade] * (1 - 10 / 1e4) - 1
    assert record.stats["total_return"] == pytest.approx(expected)
    assert list(record.holdings["ticker"]) == [new]


def test_a_model_track_records_once_a_model_is_trained(tmp_path):
    from crispyguide.ml import train

    signal = SIGNALS[-1]
    data = lake_until(tmp_path / "lake", trade_after(signal))
    train.train(data, tmp_path, min_train_months=3, model_names=("ridge",), log=lambda m: None)
    track.add(tmp_path, "ridge", "ml-stocks", {"model": "ridge"})
    assert statuses(track.record_due(data, tmp_path)) == {"ridge": "recorded"}
    (entry,) = track.entries(tmp_path, track.track(tmp_path, "ridge")["id"]).itertuples()
    assert entry.model  # when the model it used was trained


def test_ask_reads_the_track_record(tmp_path):
    signal = SIGNALS[1]
    data = lake_until(tmp_path / "lake", trade_after(signal))
    track.ensure_defaults(tmp_path)
    track.record_due(data, tmp_path)
    box = Toolbox(data, tmp_path)
    out = box.run("track_record", {})
    assert not out.is_error and "stock-factors" in out.text
    out = box.run("track_record", {"track": "etf-rotation"})
    assert not out.is_error and len(out.tables) == 2
    assert box.run("track_record", {"track": "nope"}).is_error


def test_the_command_line_lists_records_adds_and_stops(tmp_path, monkeypatch, capsys):
    from crispyguide import cli

    lake_until(tmp_path / "lake", trade_after(SIGNALS[1]))
    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    assert cli.main(["track", "add", "top2", "etf-rotation", "--set", "top_n=2"]) == 0
    assert track.track(tmp_path, "top2")["params"]["top_n"] == 2
    assert cli.main(["track", "record"]) == 0  # only tracks added: no defaults yet
    assert cli.main(["track", "list"]) == 0
    assert "top2" in capsys.readouterr().out
    assert cli.main(["track", "show", "top2"]) == 0
    assert "latest picks" in capsys.readouterr().out
    assert cli.main(["track", "stop", "top2"]) == 0
    assert not track.track(tmp_path, "top2")["active"]
    assert cli.main(["track", "add", "top2", "etf-rotation"]) == 2  # the name is taken


def test_the_portfolio_says_when_a_rebalance_is_due(tmp_path):
    from crispyguide.portfolio import db
    from crispyguide.web import portfolio_views

    signal = SIGNALS[1]
    data = lake_until(tmp_path / "lake", signal)
    account = db.create_account(tmp_path, "Webull")
    first_day = trade_after(signal)
    assert portfolio_views._rebalance_due(data, tmp_path, account, first_day) == signal
    assert portfolio_views._rebalance_due(data, tmp_path, account,
                                          first_day + pd.Timedelta(days=20)) is None
    db.save_plan(tmp_path, account, "etf-rotation", {}, signal, 1000.0,
                 pd.DataFrame(columns=["symbol", "side", "quantity", "price"]))
    assert portfolio_views._rebalance_due(data, tmp_path, account, first_day) is None


def test_the_track_record_tab_shows_recorded_months(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from test_web import APP

    track.ensure_defaults(tmp_path)
    for k, signal in enumerate(SIGNALS[1:3]):
        track.record_due(lake_until(tmp_path / f"then{k}", trade_after(signal)), tmp_path)
    build_lake(tmp_path / "lake")
    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    monkeypatch.setenv("CG_WEB_PASSWORD", "")
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    table = next(t.value for t in at.dataframe if "forward_ic" in t.value.columns)
    assert set(table.loc[table["months"] == 2, "track"]) == {"stock-factors", "etf-rotation"}
    specs = [json.loads(c.proto.spec) for c in at.get("vega_lite_chart")]
    assert any("Value of $1" in json.dumps(s) for s in specs)
    assert any(e.label.startswith("stock-factors") for e in at.expander)

    # More tracks than colours: the chart shows as many as there are colours, chosen.
    from crispyguide.web import charts

    monkeypatch.setattr(charts, "MAX_SERIES", 1)
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    picker = at.multiselect(key="track.shown")
    assert picker.value == ["stock-factors"] and set(picker.options) == {
        "stock-factors", "etf-rotation"}
    picker.set_value(["etf-rotation"]).run()
    assert not at.exception
    specs = [json.dumps(json.loads(c.proto.spec)) for c in at.get("vega_lite_chart")]
    chart = next(s for s in specs if "Value of $1" in s)
    assert "etf-rotation" in chart and "stock-factors" not in chart
