"""One company, all of it: the company page's figures and `cg company`."""

import math

import pandas as pd
import pytest
from synthetic import DATES, NEWLY_LISTED, build_lake, rates_frame, synthetic_tables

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


def test_what_the_price_assumes(tmp_path):
    tables = synthetic_tables()
    tables["rates"] = rates_frame()  # the 10-year Treasury at 3.5%
    data = build_lake(tmp_path / "lake", tables)
    found = company.implied(data, "S00")
    trailing = tables["fundamentals"].query("ticker == 'S00' and dimension == 'ART'")
    now = trailing.sort_values("calendardate").iloc[-1]
    marketcap = tables["daily"].query("ticker == 'S00'")["marketcap"].iloc[-1] * 1e6
    assert found["value"] == pytest.approx(marketcap + now["debt"] - now["cashneq"])
    assert found["revenue"] == pytest.approx(now["revenue"])
    # Each year: free cash flow 12% of revenue, interest 1% (saving 21% tax on it), pay
    # in shares 2%.
    assert found["margin"] == pytest.approx(0.12 + 0.01 * 0.79 - 0.02)
    assert found["margin_years"] == 5
    assert found["rate"] == pytest.approx(0.075) and found["treasury"] == pytest.approx(0.035)

    # Read backwards: the growth found gives the price again, and so does the margin.
    needed, rate, revenue = found["growth_needed"], found["rate"], found["revenue"]
    assert company.worth(revenue, found["margin"], needed, rate) == pytest.approx(found["value"])
    assert found["grew"][5] == pytest.approx(0.1, abs=1e-3) and found["grew_over"] == 5
    assert math.isnan(found["grew"][10])  # seven years of results
    assert company.worth(revenue, found["margin_needed"], 0.1, rate) == pytest.approx(
        found["value"], rel=1e-3)
    grid = found["grid"]
    usual = round(found["margin"], 4)
    assert list(grid.index) == [0.05, 0.1, usual, 0.15, 0.2]
    assert grid.loc[usual, rate] == pytest.approx(needed, abs=1e-3)
    # More margin, or a lower discount rate, and less growth is needed.
    assert (grid.diff().iloc[1:] < 0).all().all()
    assert (grid.T.diff().iloc[1:] > 0).all().all()

    said = company.describe_implied(found)
    day = DATES[-1]
    assert said[0].startswith(f"At the close on {day.day} {day:%B %Y} the market values it at ")
    assert said[0].endswith("for the business.") and "debt less its cash at $100M" in said[0]
    assert "has been 10.8% at the median of its past 5 fiscal years" in said[1]
    assert "(the 10-year Treasury's 3.50% and 4 points more)" in said[2]
    assert (f"shrinks {-needed:.1%} a year" if needed < 0 else f"grow {needed:.1%} a year") \
        in said[2]
    assert said[3].startswith("Its revenue grew +10.0% a year over the past 3 years and "
                              "+10.0% over the past 5. At its growth of the past 5 years")
    assert found["base"] is None and len(said) == 4  # no ten years on in the sample

    # Without Treasury yields the rate is a fixed one, and said so; financials and funds
    # aren't worked out.
    plain = build_lake(tmp_path / "plain")
    assert company.implied(plain, "S00")["rate"] == company.NO_TREASURY
    assert "the lake has no Treasury yields" in company.describe_implied(
        company.implied(plain, "S00"))[2]
    assert company.describe_implied(company.implied(data, "S03")) == [
        company.implied(data, "S03")["unworked"]]
    assert company.implied(data, "S03")["unworked"].startswith("A bank's or an insurer's")
    assert company.implied(data, "SPY") is None and company.implied(data, "XYZ") is None

    # No growth gives a value at a margin below zero; beyond what is looked for, said so.
    assert math.isnan(company.growth_needed(1e9, 1e8, -0.1, 0.08))
    assert company.growth_needed(1e15, 1e8, 0.1, 0.08) == math.inf
    assert company.growth_needed(1.0, 1e8, 0.1, 0.08) == -math.inf
    assert company.growth_text(math.inf) == "over +100%"
    assert company.worth(1e8, 0.1, 0.05, 0.02) == math.inf  # discounted below growth


def test_how_often_companies_of_its_size_grew_as_fast(tmp_path):
    tables = synthetic_tables()
    ary = tables["fundamentals"].query("dimension == 'ARY' and ticker != 'S00'")
    # S01 stopped reporting for 2019; S04's cash is worth more than its market value.
    f = tables["fundamentals"]
    f = f[~((f["ticker"] == "S01") & (f["dimension"] == "ARY")
            & (f["calendardate"].dt.year == 2019))].copy()
    f.loc[(f["ticker"] == "S04") & (f["dimension"] == "ART"), "cashneq"] = 1e13
    tables["fundamentals"] = f
    tables["tickers"].loc[tables["tickers"]["ticker"] == "S06", "industry"] = "REIT - Retail"
    data = build_lake(tmp_path / "lake", tables)

    # The sample's results span seven years, so five years on. Every company bar S00 had
    # $1bn to $5bn of revenue in 2014 and 2015, and grew it 10% a year.
    until = pd.Timestamp("2021-12-31")  # 2020's results were all in nine months before
    base = company.base_rates(data, 1.2e9, 0.08, years=5, until=until)
    started = int(ary["calendardate"].dt.year.isin([2014, 2015]).sum())
    assert (base["low"], base["high"], base["since"]) == (1e9, 5e9, 2014)
    assert base["started"] == started and base["reporting"] == started - 1  # S01's 2014
    assert base["share"] == 1.0 and base["median"] == pytest.approx(0.1)
    assert company.base_rates(data, 1.2e9, 0.12, years=5, until=until)["share"] == 0.0
    spread = base["spread"].set_index("grew")
    assert spread.loc["10% to 15%", "times"] == started - 1
    assert spread.loc["10% to 15%", "share"] == 1.0 and spread["times"].sum() == started - 1
    assert company.band_name(1e9, 5e9) == "$1bn to $5bn"
    assert company.band_name(0, 250e6) == "under $250M"
    # By default, only years whose fifth year after ended nine months before the latest
    # close: 2020's hadn't, as far as this lake knows, so 2015 isn't counted.
    assert company.base_rates(data, 1.2e9, 0.08, years=5)["started"] == started // 2

    found = {**company.implied(data, "S01"), "base": base, "growth_needed": 0.08}
    found["margin_at_median"] = company.margin_needed(found["value"], found["revenue"], 0.1,
                                                      found["rate"])
    said = company.describe_implied(found)[-1]
    assert said.startswith(f"Of the {started} times since 2014 that a company had revenue of "
                           f"$1bn to $5bn in a year, {started - 1} were still reporting 5 years "
                           "on, and 100% of those had grown it 8.0% a year or more; at their "
                           "median growth, +10.0% a year, the price needs a cash margin of ")
    assert (company._few(0), company._few(0.004), company._few(0.25)) == ("none", "0.4%", "25%")
    shrinking = company.describe_implied({**found, "growth_needed": -0.013})[-1]
    assert "100% of those had done no worse than shrink it 1.3% a year;" in shrinking
    # A REIT's spending is mostly buying property: not worked out.
    assert company.implied(data, "S06")["unworked"].startswith("A REIT's spending")

    # Cash worth more than the market value: the price assumes nothing of the business.
    rich = company.implied(data, "S04")
    assert rich["value"] < 0 and rich["unworked"].startswith("Its cash less its debt is more")
    assert company.describe_implied(rich)[0].endswith(".") and len(
        company.describe_implied(rich)) == 2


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
    assert "What the price assumes" in out and "at the median of its past 5 fiscal years" in out
    assert "10.8%  its usual" in out
    assert "What the signals say" in out and "  mom_12_1 " in out
    assert "The reports aren't indexed on this machine" in out
    assert "Against its peers" in out and ("Its peers, by what it is" in out
                                           or "No peers found" in out)
    assert "Not worked out here, so not looked at: the reports that read alike" in out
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


# ---------------------------------------------------------------- among its peers


def peer_sources():
    """Who S00 is like, and who it deals with, as kinship, customers and links hold it.

    Its report reads like S01's (0.40), S39's (0.35, delisted), S02's (0.30) and S04's;
    it names S05 three times and S07 once, and S08 five times by one word alone (not
    sure); S06's report names it twice. Its customer S09 brings in 30% of its revenue;
    S10 gets 20% of its revenue from S00, and S02 names S00 as a customer without a
    share. S11 moves with it (0.6), S01 too (0.5), S12 barely (0.2)."""
    import numpy as np

    from crispyguide.filings import customers, kinship
    from crispyguide.observatory import links

    kin = kinship.Kinship(
        companies=pd.DataFrame(),
        peers=pd.DataFrame({"ticker": ["S00"] * 4 + ["S01"],
                            "peer": ["S01", "S39", "S02", "S04", "S00"], "rank": [1, 2, 3, 4, 1],
                            "alike": [0.40, 0.35, 0.30, 0.20, 0.40], "peer_sector": None}),
        mentions=pd.DataFrame({"ticker": ["S00", "S06", "S00", "S00"],
                               "names": ["S05", "S00", "S07", "S08"], "times": [3, 2, 1, 5],
                               "sure": [True, True, True, False]}),
        names=pd.DataFrame(), meta={})
    filed = pd.to_datetime(["2021-02-01"] * 3)
    cust = customers.Customers(
        links=pd.DataFrame({"ticker": ["S00", "S10", "S02"], "cik": [1, 2, 3],
                            "accession": ["a0", "a10", "a2"], "filed": filed,
                            "customer": ["S09", "S00", "S00"], "customer_cik": [9, 1, 1],
                            "share": [30.0, 20.0, np.nan], "sentence": ["...", "...", "..."]}),
        reports=pd.DataFrame({"ticker": ["S00", "S10", "S02"], "cik": [1, 2, 3],
                              "accession": ["a0", "a10", "a2"], "filed": filed,
                              "sentences": [1, 1, 1], "named": [1, 1, 1]}),
        meta={})
    z = np.zeros((4, 4))
    z[0] = [1, 0, 0, 0]
    z[1] = [0.5, 0.75 ** 0.5, 0, 0]
    z[2] = [0.6, 0, 0.8, 0]
    z[3] = [0.2, 0, 0, 0.96 ** 0.5]
    moves = links.Links(
        stocks=pd.DataFrame({"ticker": ["S00", "S01", "S11", "S12"], "name": "x",
                             "sector": "Technology", "industry": "Things"}),
        groups=pd.DataFrame(), responds=pd.DataFrame(), z=z, meta={"through": "2021-08-10"})
    return kin, cust, moves


def test_peers_by_what_a_company_is_and_its_chain_beside_them(data):
    kin, cust, moves = peer_sources()
    related = company.relations("s00", kin, cust, moves)
    assert related["ticker"].tolist() == ["S01", "S39", "S02", "S04", "S11",  # peers
                                          "S09", "S10", "S05", "S06"]  # its chain
    assert (related["relation"] == "peer").sum() == 5
    why = related.set_index("ticker")["why"]
    assert why["S01"] == "reads alike 0.40; moves alike 0.50"  # found two ways: first
    assert why["S02"] == "reads alike 0.30; its supplier"  # reads alike, so a peer
    assert why["S11"] == "moves alike 0.60"
    assert why["S09"] == "its customer, 30% of its revenue"
    assert why["S10"] == "its supplier, which gets 20% of its revenue from it"
    assert why["S05"] == "named 3 times in its report" and why["S06"] == "names it twice"
    # S12 moves too little with it; S07 is named once; S08 by one word alone.
    assert not {"S12", "S07", "S08"} & set(related["ticker"])

    found = company.among_peers(data, "S00", kin, cust, moves)
    assert found["left_out"] == ["S39"]  # delisted
    peers = found["peers"]
    assert peers["ticker"].tolist() == ["S01", "S02", "S04", "S11"]
    assert found["chain"]["ticker"].tolist() == ["S09", "S10", "S05", "S06"]
    known = company.figures(data, ["S00", "S01", "S02", "S04", "S11"])
    assert found["median"]["pe"] == pytest.approx(known.loc[["S01", "S02", "S04", "S11"],
                                                            "pe"].median())
    trailing = synthetic_tables()["fundamentals"].query("ticker == 'S00' and dimension == 'ART'")
    trailing = trailing.sort_values("calendardate")
    assert found["me"]["revenue"] == pytest.approx(trailing["revenue"].iloc[-1])
    assert found["me"]["revenue_growth"] == pytest.approx(
        trailing["revenue"].iloc[-1] / trailing["revenue"].iloc[-5] - 1)
    assert found["me"]["gross_margin"] == pytest.approx(0.4)  # gp is revenue / 2.5
    assert company.figures(data, ["S03"]).loc["S03", "pe"] != company.figures(
        data, ["S03"]).loc["S03", "pe"]  # losses: no P/E
    # A return on invested capital below zero (S02's) means nothing, here and in the
    # years table alike.
    assert known.index[known["roic"].isna()].tolist() == ["S02"]
    assert company.annual(data, "S02")["roic"].isna().all()
    assert (company.annual(data, "S01")["roic"] == 0.15).all()
    pe = known["pe"]
    above = int((pe[["S01", "S02", "S04", "S11"]] > pe["S00"]).sum())
    where = company.standing(found, "pe")
    assert where.endswith(" of 5") and (("highest" in where) == (above < 2.5))

    said = company.describe_peers(found)
    assert said[0] == ("Its peers, by what it is rather than a sector code: S01 (reads alike "
                       "0.40; moves alike 0.50); S02 (reads alike 0.30; its supplier); S04 "
                       "(reads alike 0.20); S11 (moves alike 0.60).")
    assert said[1] == "Left out as no longer trading: S39."
    assert said[2].startswith("Against the median of its 4 peers: revenue growth ")
    assert f"P/E {company.shown('pe', pe['S00'])} against " in said[2]
    assert said[3].startswith("Its customers, suppliers and the companies its reports name "
                              "most: S09 (its customer, 30% of its revenue); S10 (its supplier")
    assert len(said) == 4

    # Where only the moves are worked out (the worker, the sample), it says what it lacks.
    alone = company.among_peers(data, "S00", moves=moves)
    assert alone["peers"]["ticker"].tolist() == ["S11", "S01"]
    assert company.describe_peers(alone)[-1] == (
        "Not worked out here, so not looked at: the reports that read alike, customers and "
        "suppliers.")
    assert company.describe_peers(company.among_peers(data, "S00"))[0].startswith(
        "Its peers come from the reports that read like its own")
