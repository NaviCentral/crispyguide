"""Gauges: readings of the market against their own history, and what followed."""

import json

import numpy as np
import pandas as pd
import pytest
from synthetic import DATES, build_lake, synthetic_tables, write_table

from crispyguide import cli
from crispyguide.observatory import gauges, measures
from crispyguide.research.data import Dataset

MONTHS = pd.date_range("2010-01-31", periods=121, freq="ME")


def made(values, ahead_3m=None, ahead_12m=None) -> gauges.Gauges:
    """A gauge (up_1m) with these readings, and what the average stock did after each."""
    market = pd.DataFrame({name: np.nan for name in gauges.BY_NAME}, index=MONTHS)
    market["up_1m"] = values
    market["ahead_3m"] = 0.02 if ahead_3m is None else ahead_3m
    market["ahead_12m"] = 0.08 if ahead_12m is None else ahead_12m
    sectors = pd.DataFrame(
        {"up_1m": np.tile(values, 2), "ahead_3m": 0.0, "ahead_12m": 0.0},
        index=pd.MultiIndex.from_product([["Energy", "Technology"], MONTHS],
                                         names=["sector", "date"]).swaplevel().sort_values())
    return gauges.Gauges(market, sectors, MONTHS[-1])


def test_the_catalogue_names_real_measures_once_each():
    names = [g.name for g in gauges.GAUGES]
    assert len(names) == len(set(names)) and all(g.title and g.meaning for g in gauges.GAUGES)
    known = set(measures.catalogue())
    assert set(gauges.NEEDS) <= known
    assert set(gauges.MEANS) | set(gauges.MEDIANS) <= set(names)
    assert {measure for measure, _ in gauges.STYLES.values()} <= known
    assert all(f"paid_{style}_{m}m" in names for style in gauges.STYLES for m in (3, 12))
    assert gauges.show(gauges.BY_NAME["up_1m"], 0.4567) == "45.7%"
    assert gauges.show(gauges.BY_NAME["vix"], 18.234) == "18.23"
    assert gauges.show(gauges.BY_NAME["claims"], 221_000.0) == "221,000"
    assert gauges.show(gauges.BY_NAME["comovement"], 0.2345) == "0.23"
    assert gauges.show(gauges.BY_NAME["vix"], None) == "n/a"


def test_a_reading_is_placed_in_its_own_history():
    series = pd.Series(np.arange(121.0), index=MONTHS)
    s = gauges.standing(series)
    assert (s["latest"], s["percentile"], s["months"]) == (120.0, 1.0, 121)
    assert (s["median"], s["low"], s["high"]) == (59.5, 0.0, 119.0)
    assert (s["ago_3m"], s["ago_12m"]) == (117.0, 108.0)
    # A reading that never changes sits in the middle of its history, not at the top.
    assert gauges.standing(pd.Series(0.2, index=MONTHS))["percentile"] == 0.5
    assert gauges.standing(pd.Series([1.0, np.nan], index=MONTHS[:2])) is None

    held = made(np.arange(121.0))
    table = gauges.table(held)
    assert list(table["gauge"]) == ["up_1m"]  # the others have no readings
    row = table.iloc[0]
    assert row["unusual"] and row["far"] == 1.0 and not row["stale"]
    # Too little history, or nothing recent: not called unusual.
    short = made(np.arange(121.0))
    short.market.loc[MONTHS[:80], "up_1m"] = np.nan
    assert not gauges.table(short).iloc[0]["unusual"]
    old = made(np.arange(121.0))
    old.market.loc[MONTHS[-4:], "up_1m"] = np.nan
    row = gauges.table(old).iloc[0]
    assert row["stale"] and not row["unusual"]
    sectors = gauges.sector_table(held)
    assert sectors["sector"].tolist() == ["Energy", "Technology"] and sectors["unusual"].all()


def test_what_followed_counts_separate_spells_not_months():
    values = np.full(121, 0.5)
    values[[10, 11, 12, 13, 14, 15, 16]] = 0.9  # one spell of seven months
    values[[40, 41, 42, 44, 46]] = 0.92  # a second: gaps of a month or two don't split it
    values[[80, 81, 82, 83]] = 0.95  # a third
    values[-1] = 0.9
    ahead = np.full(121, 0.02)
    ahead[[10, 11, 12, 13, 14, 15, 16]] = -0.10
    ahead[[40, 41, 42, 44, 46]] = 0.06
    ahead[[80, 81, 82, 83]] = 0.01
    held = made(values, ahead_3m=ahead)
    found = gauges.followed(held, "up_1m")
    assert (found["alike"], found["episodes"], found["side"], found["widened"]) == (
        16, 3, "high", False)
    assert found["began"] == ["2010-11", "2013-05", "2016-09"]
    three = found["ahead"][3]
    assert (three["months"], three["episodes"]) == (16, 3)
    assert three["after"] == pytest.approx((7 * -0.10 + 5 * 0.06 + 4 * 0.01) / 16)
    assert (three["worst"], three["best"]) == (pytest.approx(-0.10), pytest.approx(0.06))
    assert three["usual"] == pytest.approx(ahead.mean())
    text = " ".join(gauges.describe(held, "up_1m"))
    assert "It was this high or higher in 16 earlier months, in 3 separate spells" in text
    assert "by spell, from -10.0% to +6.0%" in text
    assert "3 spells is too few to expect the same again" in text

    assert found["running"] == 0
    # Months like today's that lead up to today are today's spell, not an earlier one.
    lately = values.copy()
    lately[[116, 118, 119]] = 0.93
    found = gauges.followed(made(lately, ahead_3m=ahead), "up_1m")
    assert (found["alike"], found["episodes"], found["running"]) == (16, 3, 3)
    text = " ".join(gauges.describe(made(lately, ahead_3m=ahead), "up_1m"))
    assert ("It has been this high or higher for 3 of the latest months. Before that it was "
            "in 16 months, in 3 separate spells") in text
    # The usual return is taken over the gauge's own months, not the market's whole history.
    recent = made(values, ahead_3m=ahead)
    recent.market.loc[MONTHS[:30], "up_1m"] = np.nan
    assert gauges.followed(recent, "up_1m")["ahead"][3]["usual"] == pytest.approx(
        ahead[30:].mean())

    # A record reading has no equal: the top twentieth of its history stands in.
    values[-1] = 0.99
    found = gauges.followed(made(values, ahead_3m=ahead), "up_1m")
    assert found["widened"] and found["alike"] == 9 and found["episodes"] == 2  # 0.92 and over
    assert "in the top twentieth of its history" in " ".join(
        gauges.describe(made(values, ahead_3m=ahead), "up_1m"))
    # A low reading looks at the low side.
    values[-1] = 0.1
    low = gauges.followed(made(values), "up_1m")
    assert low["side"] == "low" and low["widened"] and low["standing"]["latest"] == 0.1
    with pytest.raises(ValueError, match="no gauge called 'nope'"):
        gauges.history(held, "nope")
    with pytest.raises(ValueError, match="for the market only"):
        gauges.history(held, "dispersion", "Energy")
    with pytest.raises(ValueError, match="no sector called 'Banks'; sectors: Energy, Technology"):
        gauges.history(held, "up_1m", "Banks")


def test_gauges_are_built_from_the_panel_and_kept_until_it_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(gauges, "MIN_STOCKS", 5)  # the test lake has ten stocks a sector
    data = build_lake(tmp_path / "lake")
    assert not gauges.ready(data, tmp_path)
    assert gauges.refresh(data, tmp_path) is True and gauges.refresh(data, tmp_path) is False
    assert gauges.ready(data, tmp_path)
    held = gauges.load(data, tmp_path)
    panel = measures.panel(data, tmp_path)
    assert list(held.market.index) == list(panel.dates) and held.through == data.calendar[-1]
    assert list(held.market.columns) == [*gauges.BY_NAME, "ahead_3m", "ahead_12m"]

    frame = panel.frame(["date", "sector", "rev_1m", "flg_warnings", "forward_return_3m",
                         "shi_ratio", "marketcap", "vol_3m"])
    last = frame[frame["date"] == panel.dates[-1]]
    now = held.market.iloc[-1]
    assert now["up_1m"] == pytest.approx((last["rev_1m"] > 0).mean())
    assert now["warned"] == pytest.approx((last["flg_warnings"] >= 1).mean())
    assert now["volatility"] == pytest.approx(last["vol_3m"].median())
    assert now["dispersion"] == pytest.approx(last["rev_1m"].std())
    assert now["short_total"] == pytest.approx(
        (last["shi_ratio"] * last["marketcap"]).sum()
        / last.loc[last["shi_ratio"].notna(), "marketcap"].sum())
    tech = last[last["sector"] == "Technology"]
    assert held.sectors.loc[(panel.dates[-1], "Technology"), "up_1m"] == pytest.approx(
        (tech["rev_1m"] > 0).mean())
    first = frame[frame["date"] == panel.dates[0]]
    assert held.market["ahead_3m"].iloc[0] == pytest.approx(first["forward_return_3m"].mean())
    # A sector's stocks against everyone's, so the sectors' gaps average out near zero.
    gaps = held.sectors.xs(panel.dates[0], level="date")["ahead_3m"]
    assert abs(gaps.mean()) < 0.05 and gaps.abs().max() > 0
    assert -0.2 < now["comovement"] < 1 and 0 <= now["near_high"] <= 1
    # What a style paid is known a month late, and carried to the latest close.
    paid = held.market["paid_momentum_3m"]
    assert paid.notna().sum() >= 3 and paid.iloc[-1] == paid.iloc[-2]
    assert held.market["spy_12m"].notna().all()

    table = gauges.table(held)
    assert {"up_1m", "warned", "short_median", "spy_trend", "paid_calm_3m"} <= set(table["gauge"])
    assert not table["unusual"].any()  # nine months of history is far too little
    assert "too short to say what is usual" in " ".join(gauges.describe(held, "up_1m"))
    assert set(gauges.sector_table(held)["sector"]) == {"Technology", "Healthcare", "Industrials"}

    funds = synthetic_tables()["funds"]
    extra = funds[funds["date"] == DATES[-1]].assign(date=DATES[-1] + pd.offsets.BDay(1))
    write_table(tmp_path / "lake", "funds", pd.concat([funds, extra], ignore_index=True))
    later = Dataset(tmp_path / "lake")
    assert not gauges.ready(later, tmp_path) and gauges.refresh(later, tmp_path) is True


def test_the_command_line_and_ask_read_the_market(tmp_path, monkeypatch, capsys):
    from crispyguide.ask.tools import DEFINITIONS, Toolbox

    monkeypatch.setattr(gauges, "MIN_STOCKS", 5)
    data = build_lake(tmp_path / "lake")
    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")

    def cg(*args) -> tuple[int, str]:
        code = cli.main(list(args))
        return code, capsys.readouterr().out

    code, out = cg("market", "list")
    assert code == 0 and "insider_buy_share" in out and "(also by sector)" in out
    code, out = cg("market")
    assert code == 0 and "Furthest from normal" in out and "Rose last month" in out
    assert "nothing: every gauge is within its usual range" in out and "Warnings" in out
    code, out = cg("market", "show", "up_1m", "--sector", "Technology")
    assert code == 0 and "Rose last month in Technology" in out and "Latest readings:" in out
    assert cg("market", "show")[0] == 2 and cg("market", "show", "nope")[0] == 2

    box = Toolbox(data, tmp_path)
    assert "market" in {d["name"] for d in DEFINITIONS}
    out = box.run("market", {})
    assert not out.is_error and "Every gauge:" in out.text and len(out.tables) == 2
    out = box.run("market", {"gauge": "warned"})
    assert not out.is_error and "Companies with a warning" in out.text
    assert "By sector, each against its own history" in out.text and len(out.tables) == 2
    out = box.run("market", {"gauge": "warned", "sector": "Healthcare"})
    assert "Companies with a warning in Healthcare" in out.text and len(out.tables) == 1
    assert box.run("market", {"gauge": "nope"}).is_error


def test_the_market_tab_shows_the_gauges_once_asked(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from test_web import APP, by_label

    monkeypatch.setattr(gauges, "MIN_STOCKS", 5)
    build_lake(tmp_path / "lake")
    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    monkeypatch.setenv("CG_WEB_PASSWORD", "")
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    assert any("gauges haven't been worked out" in i.value for i in at.info)
    assert not (tmp_path / "observatory").exists()  # opening the page builds nothing

    by_label(at.button, "Work them out now").click().run()
    assert not at.exception
    assert (tmp_path / "observatory" / "gauges.parquet").exists()
    assert any("Nothing: every gauge" in i.value for i in at.info)
    shown = [t.value for t in at.dataframe if "percentile" in t.value.columns]
    assert any("Rose last month" in set(t["title"]) for t in shown)
    assert all(t["now"].str.len().gt(0).all() for t in shown)
    assert any(m.value.startswith("**Rose last month:") for m in at.markdown)
    specs = [json.loads(c.proto.spec) for c in at.get("vega_lite_chart")]
    assert any("Its middle" in json.dumps(s) for s in specs)

    at.selectbox(key="market.gauge").set_value("warned").run()
    at.selectbox(key="market.sector").set_value("Healthcare").run()
    assert not at.exception
    assert any(m.value.startswith("**Companies with a warning in Healthcare:")
               for m in at.markdown)
