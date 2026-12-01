"""Runs the web app headlessly against a synthetic lake: every tab renders,
backtests run from the UI, saved runs can be compared, and the charts are
valid Vega-Lite."""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from synthetic import build_lake

from crispyguide.research import runs

APP = Path(__file__).resolve().parents[1] / "src" / "crispyguide" / "web" / "app.py"


@pytest.fixture
def app(tmp_path, monkeypatch):
    build_lake(tmp_path / "lake")
    # Environment variables win over any .env file on the machine running the tests.
    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    return at, tmp_path


def by_label(widgets, label):
    return next(w for w in widgets if w.label == label)


def chart_specs(at) -> list[dict]:
    return [json.loads(chart.proto.spec) for chart in at.get("vega_lite_chart")]


def test_app_renders_every_tab(app):
    at, _ = app
    assert not at.exception
    assert any("as of the close on" in s.value for s in at.subheader)  # Screener
    assert any("No backtests yet" in i.value for i in at.info)  # Backtest
    assert len(at.tabs) == 5


def test_backtests_run_from_the_ui_and_can_be_compared(app):
    at, data_dir = app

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


def test_bad_parameters_show_an_error_instead_of_crashing(app):
    at, _ = app
    by_label(at.sidebar.number_input, "Keep rank").set_value(5).run()  # below top_n
    assert not at.exception
    assert any("keep_rank" in e.value for e in at.error)
    assert any("Fix the strategy parameters" in i.value for i in at.info)
