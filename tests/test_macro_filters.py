"""The rotation's economic filters: credit stress (the Baa spread) and the rise in
unemployment. Each reading is checked against a hand calculation, and against using
anything before it was published."""

import numpy as np
import pandas as pd
import pytest
from synthetic import DATES, build_lake, rates_frame, synthetic_tables

from crispyguide import cli
from crispyguide.research import backtest, strategies, sweep
from crispyguide.research.data import JOBLESS_STALE_DAYS

STOCK_FUNDS = {"SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ"}
JUMP = 200  # the day (an index into DATES) the spread widens by a point


def spread_rows(until=len(DATES), jump=JUMP):
    """The Baa spread: 2.0 points, and 3.0 from day `jump`. Each day's is published
    the next business day."""
    days = DATES[:until]
    return pd.DataFrame({
        "series": "BAA10Y", "date": days, "value": np.where(np.arange(until) < jump, 2.0, 3.0),
        "known_from": days + pd.offsets.BDay(1), "known_until": pd.NaT, "date_estimated": True})


def jobless_rows(since="2018-07-01", until="2021-06-01", skip=(), figures=None):
    """The unemployment rate by month: 4.0 to May 2020, then 4.6, 4.9 and 5.2 from
    August 2020. Each month is published on the 5th of the next, weekend or not. June
    2020 was first published as 4.0 and revised to 4.6 a month later."""
    known = {"2020-06-01": 4.6, "2020-07-01": 4.9, **(figures or {})}
    rows = []
    for month in pd.date_range(since, until, freq="MS"):
        key = str(month.date())
        if key in skip:
            continue
        value = known.get(key, 4.0 if month < pd.Timestamp("2020-06-01") else 5.2)
        published = month + pd.offsets.MonthBegin(1) + pd.Timedelta(days=4)
        row = {"series": "UNRATE", "date": month, "value": value, "known_from": published,
               "known_until": pd.NaT, "date_estimated": False}
        if key == "2020-06-01":
            revised = published + pd.offsets.MonthBegin(1) + pd.Timedelta(days=4)
            rows.append({**row, "value": 4.0, "known_until": revised - pd.Timedelta(days=1)})
            row["known_from"] = revised
        rows.append(row)
    return pd.DataFrame(rows)


def lake(tmp_path, spreads=None, jobless=None, name="lake", **rates):
    tables = synthetic_tables()
    tables["macro"] = pd.concat([spread_rows() if spreads is None else spreads,
                                 jobless_rows() if jobless is None else jobless])
    if rates:
        tables["rates"] = rates_frame(**rates)
    return build_lake(tmp_path / name, tables)


def day(text):
    return DATES.get_loc(pd.Timestamp(text))


# ---------------------------------------------------------------- the readings


def test_credit_stress_is_the_spreads_monthly_average_over_its_low_of_the_year(tmp_path):
    stress = lake(tmp_path).credit_stress()
    assert stress.index.equals(DATES)
    # 14 days make an average, and 126 averages a low: nothing before day 139.
    assert stress.iloc[:139].isna().all() and stress.iloc[139] == 0
    # The wider spread of day 200 is published on day 201, and enters a 21-day average.
    assert stress.iloc[JUMP] == 0
    assert stress.iloc[JUMP + 1] == pytest.approx(1 / 21)
    assert stress.iloc[JUMP + 11] == pytest.approx(11 / 21)
    assert stress.iloc[JUMP + 21] == pytest.approx(1.0) and stress.iloc[-1] == pytest.approx(1.0)


def test_a_spread_that_stops_being_published_stops_counting(tmp_path):
    stress = lake(tmp_path, spreads=spread_rows(until=300)).credit_stress()
    assert stress.iloc[305] == pytest.approx(1.0)
    assert stress.iloc[330:].isna().all()


def test_the_rise_in_unemployment_uses_the_figures_as_published(tmp_path):
    rise = lake(tmp_path).jobless_rise()
    assert rise.index.equals(DATES)
    # June's figure came out as 4.0 (on Sunday 5 July): no rise to see. Today's
    # figure for June, 4.6, would have shown one a month early.
    assert rise.iloc[day("2020-07-06")] == pytest.approx(0.0)
    assert rise.iloc[day("2020-08-04")] == pytest.approx(0.0)
    # 5 August: July is 4.9 and June is revised to 4.6. The three months to July
    # average 4.5, against a low of 4.0.
    assert rise.iloc[day("2020-08-05")] == pytest.approx(0.5)
    # August's 5.2 is published on a Saturday and counts from the Monday.
    assert rise.iloc[day("2020-09-04")] == pytest.approx(0.5)
    assert rise.iloc[day("2020-09-07")] == pytest.approx(0.9)
    # A year on the low itself has risen: 5.2 against the 4.2 of the three months to
    # June 2020.
    assert rise.iloc[-1] == pytest.approx(1.0)


def test_the_rise_is_missing_when_the_figures_are_old_or_too_few(tmp_path):
    # Nothing after August 2020's figure: it counts for JOBLESS_STALE_DAYS from the
    # start of that month, which ends on Friday 4 December.
    stale = lake(tmp_path, jobless=jobless_rows(until="2020-08-01")).jobless_rise()
    assert JOBLESS_STALE_DAYS == 125
    assert stale.iloc[day("2020-12-04")] == pytest.approx(0.9)
    assert stale.iloc[day("2020-12-07"):].isna().all()
    # Figures from January 2020 only: the low needs nine 3-month averages before the
    # latest, which November's figure (out Saturday 5 December) is the first to have.
    short = lake(tmp_path, jobless=jobless_rows(since="2020-01-01"), name="short").jobless_rise()
    assert short.iloc[: day("2020-12-07")].isna().all()
    assert short.iloc[day("2020-12-07")] == pytest.approx(1.2)


def test_a_month_never_reported_stays_a_gap(tmp_path):
    rows = jobless_rows(until="2020-11-01", skip=("2020-10-01",), figures={"2020-11-01": 5.8})
    rise = lake(tmp_path, jobless=rows).jobless_rise()
    # September 5.2, October nothing, November 5.8: the average is of the two, 5.5,
    # not of the last three figures there are.
    assert rise.iloc[day("2020-12-07")] == pytest.approx(1.5)


# ---------------------------------------------------------------- the filters


def rotation(**settings):
    return strategies.make("etf-rotation", {"top_n": "12", "cash_filter": "false",
                                            "lookback_months": "3", **settings})


def test_the_credit_filter_holds_tbills_for_stock_and_corporate_bond_funds(tmp_path):
    data = lake(tmp_path)
    before, after = DATES[JUMP + 5], DATES[JUMP + 15]  # 0.24 and 0.71 over the low
    strategy = rotation(credit_filter="0.5")
    tables = strategy.rank(data, [before, after])
    assert not tables[before]["stand_aside"].any()
    aside = tables[after]["stand_aside"]
    assert set(aside[aside].index) == STOCK_FUNDS | {"LQD", "HYG"}
    weights = strategy.select(tables[after], pd.Index([]))
    assert weights["BIL"] == pytest.approx(8 / 12)
    assert set(weights.index) == {"BIL", "TLT", "IEF", "GLD", "DBC"}
    assert "BIL" not in strategy.select(tables[before], pd.Index([]))
    # A higher bar isn't met that day.
    strict = rotation(credit_filter="0.75")
    assert not strict.rank(data, [after])[after]["stand_aside"].any()
    assert "stand_aside" in strategy.display_columns


def test_the_jobs_filter_holds_tbills_for_stock_funds_only(tmp_path):
    data = lake(tmp_path)
    before, on, later = (pd.Timestamp(d) for d in ("2020-08-04", "2020-08-05", "2020-09-07"))
    strategy = rotation(jobs_filter="0.5")
    tables = strategy.rank(data, [before, on])
    assert not tables[before]["stand_aside"].any()
    # A rise of exactly the threshold counts, whatever the arithmetic's last digit.
    aside = tables[on]["stand_aside"]
    assert set(aside[aside].index) == STOCK_FUNDS
    weights = strategy.select(tables[on], pd.Index([]))
    assert weights["BIL"] == pytest.approx(6 / 12) and {"LQD", "HYG"} <= set(weights.index)
    strict = rotation(jobs_filter="0.6")
    tables = strict.rank(data, [on, later])
    assert not tables[on]["stand_aside"].any() and tables[later]["stand_aside"].sum() == 6


def test_filters_add_up_and_the_plain_rotation_reads_no_economic_data(tmp_path):
    data = lake(tmp_path, inverted_from=JUMP)
    date = DATES[JUMP + 15]  # by now: curve inverted, credit 0.71, jobs 1.1
    for settings, funds in (
        ({"curve_filter": "true"}, STOCK_FUNDS),
        ({"credit_filter": "0.5", "jobs_filter": "0.5"}, STOCK_FUNDS | {"LQD", "HYG"}),
        ({"credit_filter": "0.9", "jobs_filter": "0.5"}, STOCK_FUNDS),
        ({"credit_filter": "0.9", "jobs_filter": "2"}, set()),
    ):
        aside = rotation(**settings).rank(data, [date])[date]["stand_aside"]
        assert set(aside[aside].index) == funds, settings
    # With every filter off there is no such column, and nothing is asked of FRED's data.
    plain = build_lake(tmp_path / "plain")
    table = rotation().rank(plain, [date])[date]
    assert "stand_aside" not in table and rotation().status(plain) is None
    for setting in ({"credit_filter": "0.5"}, {"jobs_filter": "0.5"}):
        with pytest.raises(ValueError, match="cg macro --update"):
            rotation(**setting).rank(plain, [date])


def test_a_backtest_with_the_jobs_filter_stays_out_of_stock_funds(tmp_path):
    data = lake(tmp_path)
    result = backtest.run(rotation(jobs_filter="0.5"), data)
    held = result.holdings
    on = held["signal_date"] >= pd.Timestamp("2020-08-05")  # the rise holds to the end
    assert (~on).any() and on.any()
    assert STOCK_FUNDS <= set(held.loc[~on, "ticker"])
    assert not STOCK_FUNDS & set(held.loc[on, "ticker"])
    assert held.loc[on & (held["ticker"] == "BIL"), "weight"].to_numpy() == pytest.approx(6 / 12)
    assert held.groupby("trade_date")["weight"].sum().to_numpy() == pytest.approx(1.0)
    assert np.isfinite(result.stats.loc["CAGR", "strategy"])


def test_the_screen_says_where_each_filter_stands(tmp_path, monkeypatch, capsys):
    data = lake(tmp_path / "data", inverted_from=JUMP)
    note = rotation(curve_filter="true", credit_filter="1.5", jobs_filter="0.5").status(data)
    assert "the 10-year yields 3.50% and the 3-month 4.50%, so stock funds stand aside" in note
    assert ("the Baa spread's monthly average is 1.00 points above its low of the past year "
            "(the filter acts at 1.5), so nothing stands aside") in note
    assert ("the unemployment rate's 3-month average is 1.00 points above its low of the "
            "past year (the filter acts at 0.5), so stock funds stand aside") in note
    # Only the filters in use are reported.
    assert rotation(jobs_filter="0.5").status(data).startswith("Jobs:")
    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    assert cli.main(["screen", "etf-rotation", "--set", "credit_filter=0.5"]) == 0
    assert "so stock and corporate bond funds stand aside" in capsys.readouterr().out


def test_the_macro_sweep_grid_is_valid():
    variants, skipped = sweep.expand("etf-rotation", sweep.grid_for("etf-rotation", "macro"))
    assert len(variants) == 144 and not skipped
    assert sweep.grid_for("stock-factors", "macro") is None
