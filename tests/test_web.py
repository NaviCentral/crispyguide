"""Runs the web app headlessly against a synthetic lake: every tab renders,
backtests run from the UI, saved runs can be compared, the portfolio pages
work, and the charts are valid Vega-Lite."""

import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from synthetic import build_lake

from crispyguide.portfolio import db
from crispyguide.research import runs

APP = Path(__file__).resolve().parents[1] / "src" / "crispyguide" / "web" / "app.py"


@pytest.fixture
def start(tmp_path, monkeypatch):
    """Returns a function that starts the app; set up the data directory first."""
    build_lake(tmp_path / "lake")
    # Environment variables win over any .env file on the machine running the tests.
    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    monkeypatch.setenv("CG_WEB_PASSWORD", "")

    def run(password: str = ""):
        monkeypatch.setenv("CG_WEB_PASSWORD", password)
        at = AppTest.from_file(str(APP), default_timeout=120)
        at.run()
        return at

    return run, tmp_path


def by_label(widgets, label):
    return next(w for w in widgets if w.label == label)


def chart_specs(at) -> list[dict]:
    return [json.loads(chart.proto.spec) for chart in at.get("vega_lite_chart")]


def test_app_renders_every_tab(start):
    run, _ = start
    at = run()
    assert not at.exception
    top = ["Market", "Study", "Reports", "Connections", "Portfolio", "Ask", "Screener",
           "Backtest", "Track record", "Company", "SQL", "Data health"]
    labels = [t.label for t in at.tabs]  # tabs within a tab are listed too
    assert [label for label in labels if label in top] == top
    assert {"Study a condition", "Findings", "What a condition can use"} <= set(labels)
    assert any("ANTHROPIC_API_KEY" in i.value for i in at.info)  # Ask, before a key is set
    assert any("as of the close on" in s.value for s in at.subheader)  # Screener
    assert any("No backtests yet" in i.value for i in at.info)  # Backtest
    assert any("No accounts yet" in i.value for i in at.info)  # Portfolio


def test_backtests_run_from_the_ui_and_can_be_compared(start):
    run, data_dir = start
    at = run()

    by_label(at.button, "Run backtest").click().run()
    assert not at.exception
    assert [m.label for m in at.metric] == [
        "CAGR", "Sharpe ratio", "Max drawdown", "Turnover per year"]
    # Value of $1, drawdown, and the quintile bars for the stock strategy.
    specs = chart_specs(at)
    assert len(specs) >= 3
    assert all("layer" in spec for spec in specs)

    by_label(at.sidebar.selectbox, "Strategy").set_value("etf-rotation").run()
    by_label(at.button, "Run backtest").click().run()
    assert not at.exception
    saved = runs.list_runs(data_dir)
    assert sorted(m["strategy"] for m in saved) == ["etf-rotation", "stock-factors"]

    charts_before = len(chart_specs(at))
    compare = by_label(at.multiselect, "Compare runs")
    compare.set_value([m["id"] for m in saved]).run()
    assert not at.exception
    assert len(chart_specs(at)) == charts_before + 1


def test_bad_parameters_show_an_error_instead_of_crashing(start):
    run, _ = start
    at = run()
    by_label(at.sidebar.number_input, "Keep rank").set_value(5).run()  # below top_n
    assert not at.exception
    assert any("keep_rank" in e.value for e in at.error)
    assert any("Fix the strategy parameters" in i.value for i in at.info)


def test_portfolio_pages_build_and_save_a_plan(start):
    run, data_dir = start
    account = db.create_account(data_dir, "Webull")
    calendar = build_lake(data_dir / "lake").calendar
    db.save_snapshot(data_dir, account, calendar[-60], pd.DataFrame(
        {"symbol": ["SPY", "S03", "S04"], "quantity": [10, 50, 40],
         "cost_basis": [90.0, 15.0, None]}))
    at = run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert {"Market value", "Unrealised profit", "Beta to SPY", "Volatility"} <= set(labels)
    assert len(chart_specs(at)) >= 1  # performance against SPY

    by_label(at.button, "Build trade list").click().run()
    assert not at.exception
    assert "Estimated cost" in [m.label for m in at.metric]
    by_label(at.button, "Save as plan").click().run()
    assert not at.exception
    assert any("Saved as plan" in s.value for s in at.success)
    assert len(db.plans(data_dir, account)) == 1
    assert "Not in plan" in [m.label for m in at.metric]  # the journal shows the plan


def test_an_all_cash_account_shows_its_cash(start):
    run, data_dir = start
    account = db.create_account(data_dir, "Webull cash 6187", "webull")
    calendar = build_lake(data_dir / "lake").calendar
    db.save_snapshot(data_dir, account, calendar[-1],
                     pd.DataFrame(columns=["symbol", "quantity"]), cash=100.0)
    at = run()
    assert not at.exception
    assert ("Cash", "$100") in [(m.label, m.value) for m in at.metric]
    assert any("no risk to measure" in i.value for i in at.info)


def test_broker_sync_from_the_portfolio_tab(start, monkeypatch):
    from crispyguide.portfolio import sync

    run, data_dir = start
    monkeypatch.setenv("WEBULL_APP_KEY", "test-key")
    monkeypatch.setenv("WEBULL_APP_SECRET", "test-secret")

    def fake_sync(data_dir_, broker, wait_seconds=10, days=None):
        account = db.create_account(data_dir_, "Webull margin 1234", "webull")
        db.link_account(data_dir_, account, "webull", "A1")
        db.save_snapshot(data_dir_, account, "2026-11-30",
                         pd.DataFrame({"symbol": ["SPY"], "quantity": [5]}), cash=100.0)
        db.set_broker_status(data_dir_, broker, True, "Webull margin 1234: 1 positions")
        return [sync.SyncResult("Webull margin 1234", 1, 100.0, 0, 0,
                                pd.Timestamp("2026-11-30"), {})]

    monkeypatch.setattr(sync, "sync_broker", fake_sync)
    at = run()
    assert any("not synced yet" in c.value for c in at.caption)
    by_label(at.button, "Sync Webull now").click().run()
    assert not at.exception
    assert any("Synced." in s.value for s in at.success)
    assert by_label(at.selectbox, "Account").value == "Webull margin 1234"
    assert any("CSV imports are turned off" in c.value for c in at.caption)


def test_ask_tab_answers_and_shows_its_working(start, monkeypatch):
    from test_ask import SQL_CALL, FakeStream, fake_client, idle, message, usage

    from crispyguide.ask import session

    run, _ = start
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(session, "client_from_env", lambda: fake_client([FakeStream([
        SQL_CALL, idle("i1", "requires_action"), message("m1", "There are **11,900** rows."),
        usage("s1", 4), idle("i2", "end_turn"),
    ])]))
    at = run()
    at.chat_input[0].set_value("How many rows are in stocks?").run()
    assert not at.exception
    assert any("11,900" in m.value for m in at.markdown)
    assert any(e.label.startswith("Running SQL: 1 rows") for e in at.expander)
    assert any("$0.04" in c.value for c in at.caption)


def test_ask_favourites_and_history(start, monkeypatch):
    from test_ask import SQL_CALL, FakeStream, fake_client, idle, message, usage

    from crispyguide.ask import history, session

    run, data_dir = start
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    asked = []

    def new_client():  # a fresh conversation's events for every question
        asked.append(1)
        return fake_client([FakeStream([
            SQL_CALL, idle("i1", "requires_action"), message("m1", f"Answer {len(asked)}."),
            usage("s1", 4), idle("i2", "end_turn")])])

    monkeypatch.setattr(session, "client_from_env", new_client)
    at = run()
    at.chat_input[0].set_value("Which sector ETF led over 6 months?").run()
    at.button(key="ask.star.0").click().run()
    assert not at.exception
    assert [f["question"] for f in history.favorites(data_dir)] == [
        "Which sector ETF led over 6 months?"]
    assert at.button(key="ask.star.0").disabled  # starred

    fid = history.favorites(data_dir)[0]["id"]
    at.selectbox(key=f"ask.fav.when.{fid}").set_value("mon")
    at.button(key=f"ask.fav.save.{fid}").click().run()
    assert not at.exception
    assert history.favorites(data_dir)[0]["schedule"] == "mon"
    assert any("Scheduled: every Monday" in c.value for c in at.caption)

    at.button(key=f"ask.fav.run.{fid}").click().run()
    assert not at.exception
    assert any("Answer 2." in m.value for m in at.markdown)
    assert len(history.entries(data_dir)) == 2

    at.button(key="ask.hist.continue").click().run()
    assert not at.exception
    assert any("Loaded into the Conversation tab" in s.value for s in at.success)


def _quarters(at) -> tuple[pd.DataFrame, dict]:
    """The Company tab's quarterly table and its column settings, by column name."""
    for table in at.dataframe:
        columns = json.loads(table.proto.columns or "{}")
        if "fiscalperiod" in columns:
            return table.value, columns
    raise AssertionError("no quarterly results table")


@pytest.mark.parametrize("symbol, unit, revenue, note", [
    ("S00", "USD M", 10_000, False),  # $10 billion a quarter, in millions
    ("S05", "USD K", 100_000, True),  # reports at 30 to the dollar; $100 million, in thousands
])
def test_company_tab_names_units_and_separates_thousands(start, symbol, unit, revenue, note):
    run, _ = start
    at = run()
    by_label(at.text_input, "Ticker").set_value(symbol).run()
    assert not at.exception
    frame, columns = _quarters(at)
    assert columns["revenue"]["label"] == f"Revenue ({unit})"
    assert columns["revenue"]["type_config"]["format"] == "%,.0f"
    assert columns["eps"]["label"] == "EPS (USD)"
    assert columns["fxusd"]["hidden"] is True
    assert frame["revenue"].iloc[0] == pytest.approx(revenue)
    assert frame["eps"].iloc[0] == pytest.approx(1.25)  # converted to dollars
    assert any(f"{unit} is" in c.value for c in at.caption)
    assert any("another currency" in c.value for c in at.caption) == note
    assert any(layer.get("encoding", {}).get("y", {}).get("axis", {}).get("format") == "$,.2~f"
               for spec in chart_specs(at) for layer in spec.get("layer", []))  # the price


def _table_with(at, column: str) -> tuple[pd.DataFrame, dict]:
    for table in at.dataframe:
        columns = json.loads(table.proto.columns or "{}")
        if column in columns:
            return table.value, columns
    raise AssertionError(f"no table with a {column} column")


def test_company_page_shows_results_valuation_and_returns(start, monkeypatch):
    run, _ = start
    at = run()
    by_label(at.text_input, "Ticker").set_value("S00").run()
    assert not at.exception
    assert any(s.value == "Stock 0 (S00)" for s in at.subheader)
    tiles = {m.label: m.value for m in at.metric}
    assert {"Past year", "Market value", "P/E", "Revenue, year to 2020-12"} <= set(tiles)
    assert tiles["Revenue, year to 2020-12"] == "$70.9bn"

    years, columns = _table_with(at, "revenue_growth")
    assert columns["revenue"]["label"] == "Revenue (USD M)"
    assert years["revenue"].iloc[0] == pytest.approx(4e10 * 1.1 ** 6 / 1e6)
    assert years["revenue_growth"].iloc[0] == pytest.approx(0.1)
    assert columns["shares"]["hidden"] is True
    summary, columns = _table_with(at, "own")
    assert list(summary["label"]) == ["P/E", "EV/EBITDA", "EV/EBIT", "P/S", "P/B"]
    assert columns["own"]["label"] == "Higher than on"
    returns, _ = _table_with(at, "difference")
    assert list(returns["period"]) == ["1 month", "3 months", "1 year"]
    assert any("Each year as first reported" in c.value for c in at.caption)
    # The signals and the connections need what the scheduler prepares, and the reports
    # are indexed on the server: this page builds none of them, and says so.
    headed = [s.value for s in at.subheader]
    order = ["Valuation against its own history", "What the price assumes", "Against its peers",
             "What the signals say", "What its reports newly say", "Whom it is connected to",
             "Quarterly results, as reported"]
    assert [headed.index(h) for h in order] == sorted(headed.index(h) for h in order)
    # What the price assumes: the growth it needs at each cash margin and discount rate.
    needs, columns = _table_with(at, "margin")
    assert columns["margin"]["label"] == "Cash margin"
    assert [m for m in needs["margin"] if m.endswith("its usual")] == ["10.8%  its usual"]
    assert any(m.value.startswith("Its cash margin, free cash flow before interest")
               for m in at.markdown)
    assert any(m.value.startswith("Its peers come from the reports that read like its own")
               for m in at.markdown)
    said = " ".join(c.value for c in at.caption)
    assert "aren't prepared yet" in said and "aren't indexed here" in said
    assert "isn't worked out from today's data yet" in said
    assert "hasn't been worked out yet" in said  # who reads alike
    assert "customers reports name haven't been worked out yet" in said

    # Against SPY: two lines, each growing from $100.
    at.radio(key="company.view").set_value("Against SPY").run()
    assert not at.exception
    assert any("Growth of $100" in m.value for m in at.markdown)

    # A loss-maker's P/E isn't meaningful; a fund has no results; an unknown symbol says so.
    by_label(at.text_input, "Ticker").set_value("S03").run()
    assert {m.label: m.value for m in at.metric}["P/E"] == "n/m"
    by_label(at.text_input, "Ticker").set_value("SPY").run()
    assert not at.exception
    assert not any(s.value == "Ten years of results" for s in at.subheader)
    by_label(at.text_input, "Ticker").set_value("XYZ").run()
    assert any("No XYZ in the lake" in w.value for w in at.warning)

    # Once the scheduler has prepared them, set against the other ranked stocks.
    from crispyguide.observatory import links
    from crispyguide.research.data import Dataset

    _, data_dir = start
    links.refresh(Dataset(data_dir / "lake"), data_dir)  # the measures first, then the links
    by_label(at.text_input, "Ticker").set_value("S00").run()
    assert not at.exception
    assert any(m.value.startswith("Closest company: ") for m in at.markdown)
    peers, columns = _table_with(at, "correlation")
    assert len(peers) == 10 and "S00" not in set(peers["ticker"])
    signals, columns = _table_with(at, "rank_before")
    assert columns["rank"]["label"] == "Higher than" and columns["what"]["label"] == "Measure"
    assert {"mom_12_1", "flg_warnings", "model_score"} <= set(signals["measure"])
    assert signals["rank"].dropna().between(0, 1).all() and signals["rank"].notna().any()
    assert not any("aren't prepared yet" in c.value for c in at.caption)

    # Its peers, from what reads alike, sells to whom and moves alike (made up here: the
    # sample lake has no reports), each with the company's own figures.
    from test_company import peer_sources

    from crispyguide.web import company_views

    kin, cust, moves = peer_sources()
    monkeypatch.setattr(company_views, "_peer_sources",
                        lambda data, data_dir: (kin, cust, moves, "made up"))
    by_label(at.text_input, "Ticker").set_value("S00").run()
    assert not at.exception
    assert any(m.value.startswith("Its peers, by what it is rather than a sector code: S01")
               for m in at.markdown)
    tables = [t for t in at.dataframe if "why" in json.loads(t.proto.columns)]
    peers, chain = (t.value for t in tables)
    assert peers["ticker"].tolist() == ["S00", "", "S01", "S02", "S04", "S11"]
    assert peers["why"].iloc[:2].tolist() == ["this company", "of 4"]
    assert peers["pe"].iloc[1] == pytest.approx(peers["pe"].iloc[2:].median())
    assert chain["ticker"].tolist() == ["S09", "S10", "S05", "S06"]
    columns = json.loads(tables[0].proto.columns)
    assert columns["marketcap"]["label"] == "Market value ($bn)"


def test_screener_ranks_with_a_trained_model(start):
    pytest.importorskip("xgboost")
    from crispyguide.ml import train

    run, data_dir = start
    at = run()
    by_label(at.sidebar.selectbox, "Strategy").set_value("ml-stocks").run()
    assert any("scripts/ml.py train" in e.value for e in at.error)  # nothing trained yet

    train.train(build_lake(data_dir / "lake"), data_dir, min_train_months=3, log=lambda m: None)
    at = run()
    by_label(at.sidebar.selectbox, "Strategy").set_value("ml-stocks").run()
    assert not at.exception and not any("ml.py" in e.value for e in at.error)
    assert any("Trees, average of 5 trained" in c.value for c in at.caption)
    by_label(at.button, "Run backtest").click().run()
    assert not at.exception
    assert "CAGR" in [m.label for m in at.metric]


def test_password_gate(start):
    run, _ = start
    at = run(password="correct horse")
    assert not at.exception and not at.tabs
    by_label(at.text_input, "Password").input("wrong").run()
    assert any("Wrong password" in e.value for e in at.error) and not at.tabs
    by_label(at.text_input, "Password").input("correct horse").run()
    assert not at.exception and len(at.tabs) >= 6


def test_holdings_the_model_ranks_worst_are_flagged(start):
    pytest.importorskip("xgboost")
    from crispyguide.ml import predict, train

    run, data_dir = start
    data = build_lake(data_dir / "lake")
    train.train(data, data_dir, min_train_months=3, log=lambda m: None)
    date = data.calendar[-1]
    scores = predict.ranked(data, "xgb", [date])[date]["score"]
    worst, best = scores.idxmin(), scores.idxmax()
    account = db.create_account(data_dir, "Webull")
    db.save_snapshot(data_dir, account, date, pd.DataFrame(
        {"symbol": [worst, best, "SPY"], "quantity": [10, 10, 5]}))
    at = run()
    assert not at.exception
    flagged = [w.value for w in at.warning if "worst fifth" in w.value]
    assert flagged and worst in flagged[0] and best not in flagged[0] and "SPY" not in flagged[0]
    holdings = next(t.value for t in at.dataframe if "model_score" in t.value.columns)
    assert holdings.loc[worst, "model_score"] <= 0.2 and pd.isna(holdings.loc["SPY", "model_score"])


def test_holdings_show_insider_buying(start):
    run, data_dir = start
    data = build_lake(data_dir / "lake")
    account = db.create_account(data_dir, "Webull")
    db.save_snapshot(data_dir, account, data.calendar[-1], pd.DataFrame(
        {"symbol": ["S00", "S01", "SPY"], "quantity": [10, 10, 5]}))
    at = run()
    assert not at.exception
    holdings = next(t.value for t in at.dataframe if "insider_buyers" in t.value.columns)
    assert holdings.loc["S00", "insider_buyers"] == 3  # three officers bought
    assert holdings.loc["S01", "insider_buyers"] == 0  # a stock where nobody did
    assert pd.isna(holdings.loc["SPY", "insider_buyers"])  # a fund has no insiders
