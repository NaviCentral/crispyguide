"""One company, all of it: the company page's figures and `cg company`."""

import math

import pandas as pd
import pytest
from synthetic import DATES, NEWLY_LISTED, build_lake, synthetic_tables

from crispyguide import cli, company


@pytest.fixture
def data(tmp_path):
    return build_lake(tmp_path / "lake")


def test_who_it_is(data):
    who = company.identity(data, "s01")
    assert who["ticker"] == "S01" and who["name"] == "Stock 1" and who["kind"] == "stock"
    assert who["sector"] == "Healthcare" and who["exchange"] == "NYSE"
    assert not who["delisted"] and company.identity(data, "S39")["delisted"]
    assert company.identity(data, "SPY")["kind"] == "fund"
    assert company.identity(data, "XYZ") is None


def test_how_the_stock_has_done(data):
    closes = synthetic_tables()["stocks"].pivot(index="date", columns="ticker", values="closeadj")
    spy = synthetic_tables()["funds"].set_index("date").query("ticker == 'SPY'")["closeadj"]
    perf = company.performance(data, "S02")
    mine, theirs = perf["returns"]["1 year"]
    assert mine == pytest.approx(closes["S02"].iloc[-1] / closes["S02"].iloc[-253] - 1)
    assert theirs == pytest.approx(spy.iloc[-1] / spy.iloc[-253] - 1)
    assert set(perf["returns"]) == {"1 month", "3 months", "1 year"}  # 420 days of prices
    assert perf["high"] == pytest.approx(closes["S02"].iloc[-252:].max())
    assert 0 < perf["volatility"] < 1 and not math.isnan(perf["beta"])
    # A delisted stock ends on its last day; a symbol without prices has nothing.
    assert company.performance(data, "S39")["date"] == DATES[299]
    assert company.performance(data, "XYZ") is None


def test_ten_years_of_results_each_as_first_reported(data):
    years = company.annual(data, "S00")
    assert list(years["period"].dt.year) == [2020, 2019, 2018, 2017, 2016, 2015, 2014]
    revenue = 4e10 * 1.1 ** 6
    first = years.iloc[0]
    assert first["revenue"] == pytest.approx(revenue)
    assert first["revenue_growth"] == pytest.approx(0.1)
    assert first["operating_margin"] == pytest.approx(0.2)
    assert first["fcf_margin"] == pytest.approx(0.12)
    assert first["net_debt"] == pytest.approx(0.2 * revenue)
    assert first["share_change"] == pytest.approx(-0.02)
    # 2019 was filed again later with other figures: the first filing is the one shown.
    assert years.iloc[1]["revenue"] == pytest.approx(4e10 * 1.1 ** 5)
    assert math.isnan(years.iloc[-1]["revenue_growth"])  # nothing before the first year
    assert company.growth_a_year(years) == pytest.approx(0.1, abs=0.001)
    assert len(company.annual(data, "S00", years=3)) == 3

    # Reported at 30 to the dollar: converted, and said so.
    converted = company.annual(data, "S05").iloc[0]
    assert converted["revenue"] == pytest.approx(1e9 * 1.1 ** 6) and converted["converted"]
    assert converted["eps"] == pytest.approx(2.0)

    # S28 listed in December 2020: the year before was a private company's share count.
    newly = company.annual(data, NEWLY_LISTED[0])
    assert list(newly["listed"]) == [True] + [False] * 6
    assert math.isnan(newly.iloc[0]["share_change"])
    assert company.annual(data, "SPY").empty


def test_valuation_against_its_own_history_and_the_market(data):
    tables = synthetic_tables()
    closes = tables["stocks"].pivot(index="date", columns="ticker", values="closeadj")
    history, summary = company.valuation(data, "S00")
    assert len(history) == len(DATES) and list(summary["measure"]) == list(company.MEASURES)
    pe = summary.set_index("measure").loc["pe"]
    own = closes["S00"]
    assert pe["now"] == pytest.approx(own.iloc[-1])
    assert pe["median"] == pytest.approx(own.median())
    assert pe["own"] == pytest.approx((own < own.iloc[-1]).mean())
    # Among the stocks priced that day with a P/E above zero (S03 makes losses; S39 is gone).
    today = closes.iloc[-1].drop(["S03", "S39"])
    assert pe["market"] == pytest.approx((today < own.iloc[-1]).mean())
    assert pe["days"] == len(DATES)

    # Losses: no meaningful P/E, but the other ratios still compare.
    _, losing = company.valuation(data, "S03")
    losing = losing.set_index("measure")
    assert math.isnan(losing.loc["pe", "now"]) and losing.loc["pe", "days"] == 0
    assert not math.isnan(losing.loc["ps", "own"])
    # A shorter look back keeps only those years.
    history, _ = company.valuation(data, "S00", years=1)
    assert history["date"].min() > DATES[-1] - pd.DateOffset(years=1)
    assert company.valuation(data, "SPY")[0].empty


def test_in_words_and_on_the_command_line(data, tmp_path, monkeypatch, capsys):
    lines = company.describe(data, "S00")
    text = " ".join(lines)
    assert lines[0].startswith("S00: Stock 0 (Technology")
    assert "revenue $70.9bn (+10.0%)" in text and "operating margin 20.0%" in text
    assert "Revenue has grown 10.0% a year since the year to 2014-12" in text
    # 2014 ended before its first price (2 January 2015): six years as a listed company.
    assert "Diluted shares down 10% over 6 years as a listed company" in text
    assert "P/E" in text and "of stocks today" in text
    assert "P/E not meaningful" in " ".join(company.describe(data, "S03"))
    fund = company.describe(data, "SPY")
    assert len(fund) == 2 and "against" not in fund[1]  # SPY isn't set against itself
    with pytest.raises(ValueError, match="XYZ isn't in"):
        company.describe(data, "xyz")
    assert company.money(4.79e11) == "$479bn" and company.money(-3.5e7) == "-$35.0M"

    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    assert cli.main(["company", "S05"]) == 0
    out = capsys.readouterr().out
    assert "Stock 5" in out and "2020-12" in out and "converted to USD" in out
    assert "higher than on" in out and "P/E" in out
    assert "What the signals say" in out and "  mom_12_1 " in out
    assert "The reports aren't indexed on this machine" in out
    assert "Whom it is connected to" in out and "Closest company: " in out
    assert "Who reads alike and who names whom hasn't been worked out yet" in out
    assert cli.main(["company", "XYZ"]) == 2


# ---------------------------------------------------------------- the signals


def signal_panel() -> pd.DataFrame:
    """Ten stocks on three month ends, the last a year after the first. A00 has the
    highest momentum, an auditor change and a debt acceleration, and the model's best
    score; A09 the lowest of each and no flags, but the only insider buyers."""
    from crispyguide.observatory import measures

    rows = []
    for date in pd.to_datetime(["2024-12-31", "2025-06-30", "2025-12-31"]):
        for k in range(10):
            row = {"date": date, "ticker": f"A{k:02d}", "name": f"Company {k}",
                   "mom_12_1": 0.5 - 0.1 * k, "earnings_yield": 0.01 * k, "roe": 0.1 * k if k != 3 else None,
                   "ins_buyers_3m": 2.0 if k == 9 else 0.0, "flg_auditor": float(k == 0), "flg_debt": float(k == 0),
                   "flg_warnings": float(k == 0), "model_score": 0.95 - 0.1 * k}
            if date.year == 2024:  # a year before, A00 was in the middle
                row["mom_12_1"] = 0.0 if k == 0 else 0.5 - 0.1 * k
            rows.append(row)
    frame = pd.DataFrame(rows)
    assert {"mom_12_1", "earnings_yield", "flg_auditor", "model_score"} <= set(
        measures.catalogue())
    return frame


@pytest.mark.parametrize("on_disk", [False, True])
def test_the_signals_set_against_the_other_ranked_stocks(tmp_path, on_disk):
    from crispyguide.observatory import measures

    frame = signal_panel()
    if on_disk:
        frame.to_parquet(tmp_path / "panel.parquet", index=False)
        panel = measures.Panel(tmp_path / "panel.parquet")
    else:
        panel = measures.Panel(frame=frame)
    table = company.signals(panel, "a00")
    assert table.attrs["date"] == pd.Timestamp("2025-12-31")
    assert table.attrs["before"] == pd.Timestamp("2024-12-31") and table.attrs["stocks"] == 10
    # Only the measures the panel holds, in the catalogue's order, the company's own left out.
    assert table["measure"].tolist() == ["mom_12_1", "earnings_yield", "roe", "ins_buyers_3m",
                                         "flg_auditor", "flg_debt", "flg_warnings",
                                         "model_score"]
    by = table.set_index("measure")
    assert by.loc["mom_12_1", "rank"] == pytest.approx(0.9)  # above 9 of the 10
    assert by.loc["mom_12_1", "rank_before"] == pytest.approx(0.4)  # 0.0: above 0.1 to -0.4
    assert by.loc["earnings_yield", ["value", "rank", "above"]].tolist() == [0, 0, 0.9]
    assert by.loc["roe", "above"] == pytest.approx(8 / 9)  # A03 has none: not counted
    assert company.signals(panel, "A03").set_index("measure").loc[
        "roe", ["value", "rank", "above"]].isna().all()
    assert company.signals(panel, "XYZ") is None

    said = company.describe_signals(table)
    assert said[0] == ("The model ranks it in its best fifth (score 0.95, 1 best) of the 10 "
                       "stocks ranked at 2025-12-31.")
    assert said[1].startswith("Warnings in force: 1 (in the past year it changed its auditor)")
    assert "Also in the past year it " in said[2] and "not warnings" in said[2]
    assert said[3] == ("Among the highest 10% of stocks: return over the past 12 months, "
                       "skipping the latest month (0.5, higher than 90%).")
    # Tied at no insider buyers with eight others: neither among the lowest nor the highest.
    assert said[4] == "Among the lowest 10% of stocks: EBIT / enterprise value (0, lower than 90%)."
    assert by.loc["ins_buyers_3m", ["rank", "above"]].tolist() == [0, pytest.approx(0.1)]
    assert "insiders" in company.describe_signals(company.signals(panel, "A09"))[-2]
    quiet = company.describe_signals(company.signals(panel, "A05"))
    assert quiet[0].startswith("The model ranks it in its middle fifth (score 0.45")
    assert len(quiet) == 1
    assert company.describe_signals(None)[0].startswith("Not among the stocks the models rank")
