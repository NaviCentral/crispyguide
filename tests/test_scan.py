"""The scan: relations found on half the history, confirmed on the other, and set against
what a search of scrambled data finds."""

import numpy as np
import pandas as pd
import pytest
from synthetic import build_lake

from crispyguide import cli
from crispyguide.observatory import findings, gauges, measures, scan

MONTHS = pd.date_range("2005-01-31", periods=240, freq="ME")


def test_a_slope_is_judged_in_each_half():
    rng = np.random.default_rng(1)
    x = rng.normal(size=240)
    led = 0.5 * x + rng.normal(size=240)
    first, second, whole = scan.halves(x, led, lags=3)
    assert first > 4 and second > 4 and whole > 7 and scan.passes(first, second)
    first, second, whole = scan.halves(x, rng.normal(size=240), lags=3)
    assert abs(whole) < 3 and not scan.passes(first, second)
    # Real in one half only, or of opposite sign in each: not a relation.
    assert not scan.passes(4.0, 0.5) and not scan.passes(3.0, -3.0) and scan.passes(-2.6, -2.1)
    # Errors that run on for months make the same slope less certain.
    smooth = pd.Series(rng.normal(size=240)).rolling(12).mean().dropna().to_numpy()
    y = 0.5 * smooth + pd.Series(rng.normal(size=229)).rolling(6).mean().fillna(0).to_numpy()
    assert abs(scan.slope_t(smooth, y, 0)) > abs(scan.slope_t(smooth, y, 12))
    assert np.isnan(scan.slope_t(np.ones(50), y[:50], 3)) and np.isnan(scan.slope_t(x[:5], x[:5], 1))


def made_gauges(seed: int = 4) -> gauges.Gauges:
    """Twenty years in which the share of stocks rising goes before the average stock's
    next three months, in the market and in Energy; nothing else is related."""
    rng = np.random.default_rng(seed)
    market = pd.DataFrame({name: np.nan for name in gauges.BY_NAME}, index=MONTHS)
    market["up_1m"] = rng.normal(0.5, 0.1, 240)
    market["near_high"] = rng.normal(0.3, 0.1, 240)
    market["ahead_3m"] = 0.4 * (market["up_1m"] - 0.5) + rng.normal(0, 0.04, 240)
    market["ahead_12m"] = rng.normal(0.08, 0.1, 240)
    rows = []
    for sector in ("Energy", "Technology"):
        up = rng.normal(0.5, 0.1, 240)
        ahead = (0.4 * (up - 0.5) if sector == "Energy" else 0) + rng.normal(0, 0.04, 240)
        rows.append(pd.DataFrame({"date": MONTHS, "sector": sector, "up_1m": up,
                                  "ahead_3m": ahead, "ahead_12m": rng.normal(0, 0.1, 240)}))
    sectors = pd.concat(rows).set_index(["date", "sector"]).sort_index()
    return gauges.Gauges(market, sectors, MONTHS[-1])


def test_a_gauge_that_goes_before_returns_is_found_and_luck_is_measured():
    found = scan.leads(made_gauges(), scrambles=10)
    table = found["table"].set_index("key")
    # Two gauges and their changes against two outcomes, and two sectors' one gauge.
    assert found["tried"] == len(table) == 2 * 2 * 2 + 2 * 2 * 2
    real = table.loc["up_1m > ahead_3m"]
    assert real["passes"] and real["t_first"] > 4 and real["t_second"] > 4
    assert real["after_high"] > real["after_low"] + 0.05 and real["months"] == 240
    assert real["leads"] == "Rose last month"
    assert real["follows"] == "the average stock over the next 3 months"
    assert table.loc["up_1m@Energy > ahead_3m@Energy", "passes"]
    assert not table.loc["up_1m@Technology > ahead_3m@Technology", "passes"]
    assert not table.loc["near_high > ahead_3m", "passes"]
    assert found["passed"] == int(table["passes"].sum()) >= 2
    # Scrambled, the real relations are gone: next to nothing passes.
    assert found["by_chance"] < 1 and found["by_chance_most"] <= 2
    text = scan.verdict({k: v for k, v in found.items() if k != "table"}, "pairs")
    assert f"Of 16 pairs tried, {found['passed']} passed" in text
    assert "scrambled data passed" in text
    nothing = {"tried": 100, "passed": 2, "by_chance": 1.5, "by_chance_most": 4}
    assert "no more than chance finds" in scan.verdict(nothing, "pairs")
    plenty = {"tried": 100, "passed": 30, "by_chance": 1.5, "by_chance_most": 4}
    assert "well beyond chance" in scan.verdict(plenty, "pairs")


def made_panel(seed: int = 6) -> measures.Panel:
    """Three hundred stocks over twelve years. `value` pays only among stocks high on
    `crowd`; `steady` pays the same everywhere; `noise` never does. The model places a
    stock by `steady`."""
    rng = np.random.default_rng(seed)
    months = pd.date_range("2010-01-31", periods=144, freq="ME")
    n = 300
    frames = []
    for date in months:
        value, crowd, steady, noise = (rng.random(n) for _ in range(4))
        ret = (0.04 * (value - 0.5) * (crowd > 2 / 3) + 0.02 * (steady - 0.5)
               + rng.normal(0, 0.05, n))
        frames.append(pd.DataFrame({
            "date": date, "ticker": [f"T{k:03d}" for k in range(n)], "sector": "Energy",
            "marketcap": 1000.0, "value": value, "crowd": crowd, "steady": steady,
            "noise": noise, "forward_return": ret, "model_score": steady}))
    return measures.Panel(frame=pd.concat(frames, ignore_index=True))


def test_where_an_input_pays_is_found_only_where_it_does(monkeypatch):
    monkeypatch.setattr(measures, "catalogue", lambda: {
        "value": "Cheapness", "crowd": "Crowding", "steady": "Steadiness", "noise": "Noise"})
    found = scan.where(made_panel(), inputs=["value", "steady", "noise"], on=["crowd", "noise"],
                       scrambles=10)
    table = found["table"].set_index(["input", "split_on"])
    assert found["tried"] == 3 * 2 - 1  # noise isn't split on itself
    real = table.loc[("value", "crowd")]
    assert real["passes"] and real["t_first"] > 2.5 and real["t_second"] > 2
    assert real["gap_high"] > 0.2 and abs(real["gap_low"]) < 0.08 and real["months"] >= 140
    assert real["what"] == ("Cheapness: best fifth less worst, where crowding is high against "
                            "where it is low")
    # Steadiness pays, but the same everywhere: that is not a "where".
    assert not table.loc[("steady", "crowd"), "passes"]
    assert table.loc[("steady", "crowd"), "gap_low"] > 0.1
    assert found["passed"] == 1 and found["by_chance"] < 1


def test_the_models_view_of_each_input_is_read_off_its_rankings(monkeypatch):
    from crispyguide.ml import features

    monkeypatch.setattr(features, "production", lambda: ["steady", "noise", "value"])
    monkeypatch.setattr(measures, "catalogue", lambda: {"steady": "Steadiness"})
    learned = scan.shapes(made_panel()).set_index("input")
    assert list(learned.index)[0] == "steady"  # the input it leans on most comes first
    assert learned.loc["steady", "likes"] == "high" and learned.loc["steady", "range"] > 0.8
    assert learned.loc["steady", "d1"] < 0.1 and learned.loc["steady", "d10"] > 0.9
    assert learned.loc["noise", "range"] < 0.05 and learned.loc["steady", "what"] == "Steadiness"


def test_relations_are_kept_from_the_scan_that_first_passed_them(tmp_path, monkeypatch):
    table = pd.DataFrame([
        {"key": "a > b", "leads": "A", "follows": "B", "t_first": 3.0, "t_second": 2.5,
         "passes": True},
        {"key": "c > d", "leads": "C", "follows": "D", "t_first": 1.0, "t_second": 0.2,
         "passes": False}])
    part = {"tried": 2, "by_chance": 0.3}
    days = iter(["2026-12-02T10:00:00+00:00", "2026-12-02T15:00:00+00:00",
                 "2027-01-04T10:00:00+00:00", "2027-02-03T10:00:00+00:00"])
    monkeypatch.setattr(findings, "_now", lambda: next(days))
    assert findings.relations(tmp_path).empty
    assert findings.note_relations(tmp_path, "leads", table, part, "2026-12-01") == 1
    assert findings.note_relations(tmp_path, "leads", table, part, "2026-12-01") == 0  # same day
    kept = findings.relations(tmp_path)
    assert kept[["what", "scans", "passed", "passing"]].values.tolist() == [
        ["A before B", 1, 1, True]]
    # A month on it still passes; a month after that it doesn't, and something new does.
    findings.note_relations(tmp_path, "leads", table, part, "2026-12-31")
    table.loc[0, "passes"], table.loc[1, "passes"] = False, True
    assert findings.note_relations(tmp_path, "leads", table, part, "2027-01-29") == 1
    kept = findings.relations(tmp_path).set_index("key")
    assert kept.loc["a > b", ["scans", "passed", "passing"]].tolist() == [3, 2, False]
    assert kept.loc["a > b", "found_at"].startswith("2026-12-02")
    assert kept.loc["c > d", ["scans", "passed", "seen_through"]].tolist() == [1, 1, "2027-01-29"]


def test_the_scan_runs_on_a_lake_and_is_read_from_every_side(tmp_path, monkeypatch, capsys):
    from streamlit.testing.v1 import AppTest

    from crispyguide.ask.tools import DEFINITIONS, Toolbox
    from test_web import APP

    monkeypatch.setattr(gauges, "MIN_STOCKS", 5)
    data = build_lake(tmp_path / "lake")
    with pytest.raises(ValueError, match="hasn't been run yet"):
        scan.load(tmp_path)
    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    monkeypatch.setenv("CG_WEB_PASSWORD", "")
    assert cli.main(["scan"]) == 2
    capsys.readouterr()
    code = cli.main(["scan", "--run"])
    out = " ".join(capsys.readouterr().out.split())
    # Nine months of history: nothing has enough months to be tried, and it says so.
    assert code == 0 and "Of 0 pairs of a gauge and what followed tried, 0 passed" in out
    held = scan.load(tmp_path)
    assert held.leads.empty and held.where.empty and held.shapes.empty  # no model either
    assert held.summary["leads"]["tried"] == 0 and findings.relations(tmp_path).empty

    # The scheduler's step scans once a month: not again until a new month's closes are in.
    from crispyguide import config, observatory

    assert not scan.due(tmp_path, held.summary["through"])
    assert scan.due(tmp_path, "2021-09-01") and scan.due(tmp_path / "nowhere", "2021-08-10")
    ran = []
    monkeypatch.setattr(scan, "record", lambda data, data_dir: ran.append(1))
    observatory.daily(config.load())
    assert ran == [] and (tmp_path / "observatory" / "links.json").exists()
    (tmp_path / "observatory" / "scan" / "scan.json").unlink()
    observatory.daily(config.load())
    assert ran == [1]
    monkeypatch.undo()
    monkeypatch.setattr(gauges, "MIN_STOCKS", 5)
    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    monkeypatch.setenv("CG_WEB_PASSWORD", "")
    scan.record(data, tmp_path)

    box = Toolbox(data, tmp_path)
    assert "scan" in {d["name"] for d in DEFINITIONS}
    out = box.run("scan", {})
    assert not out.is_error and "One thing before another" in out.text and len(out.tables) == 3

    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    assert any("The machine's own search" in c.value for c in at.caption)
    assert any("One thing before another." in m.value for m in at.markdown)
