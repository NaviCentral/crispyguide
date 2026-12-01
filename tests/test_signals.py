"""The earnings and issuance signals: each checked against a hand calculation, and
against using anything before it was public."""

import numpy as np
import pandas as pd
import pytest
from synthetic import ANNOUNCED_EVERY, ANNOUNCED_FROM, DATES, build_lake, synthetic_tables

from crispyguide.ml import features
from crispyguide.research.data import EARNINGS_FRESH_DAYS, QUARTER_FRESH_DAYS, rebalance_dates


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return build_lake(tmp_path_factory.mktemp("lake"))


def signals(data):
    return [d for d in rebalance_dates(data.calendar, "monthly")
            if data.calendar.get_loc(d) >= features.WARMUP]


def test_the_reaction_is_the_three_days_around_the_announcement_less_the_market(data):
    announced = ANNOUNCED_FROM + ANNOUNCED_EVERY  # S00's second announcement: day 88
    stock = data.stock_prices()["S00"]
    market = data.fund_prices(["SPY"])["SPY"]
    expected = (stock.iloc[announced + 1] / stock.iloc[announced - 2]
                - market.iloc[announced + 1] / market.iloc[announced - 2])

    def seen(day):
        table = data.earnings_reactions([DATES[day]])
        return table[table["ticker"] == "S00"]

    # On the day, the reaction isn't complete: the announcement before it still stands.
    assert seen(announced)["days"].item() == ANNOUNCED_EVERY
    after = seen(announced + 1)
    assert after["reaction"].item() == pytest.approx(expected) and after["days"].item() == 1
    assert seen(announced + 30)["reaction"].item() == pytest.approx(expected)
    # The next announcement replaces it once its own window has closed.
    assert seen(announced + ANNOUNCED_EVERY + 1)["days"].item() == 1
    # A filing about something else (S00 has one on day 10) is not an announcement.
    assert seen(20).empty and data.earnings_coverage() == DATES[ANNOUNCED_FROM]


def test_an_old_announcement_stops_counting_and_weekends_roll_forward(tmp_path):
    tables = synthetic_tables()
    saturday = DATES[100] + pd.Timedelta(days=(5 - DATES[100].weekday()) % 7)
    monday = DATES[DATES.searchsorted(saturday)]
    tables["events"] = pd.DataFrame([
        {"ticker": "S00", "date": DATES[40], "eventcodes": "22"},
        {"ticker": "S01", "date": saturday, "eventcodes": "91|22"},
        {"ticker": "S02", "date": DATES[1], "eventcodes": "22"},  # no price two days before
        {"ticker": "ZZZZ", "date": DATES[40], "eventcodes": "22"},  # not a candidate stock
        {"ticker": "S03", "date": DATES[40], "eventcodes": "222"},  # another code entirely
    ])
    lake = build_lake(tmp_path / "lake", tables)
    last = 40 + EARNINGS_FRESH_DAYS
    assert "S00" in set(lake.earnings_reactions([DATES[last]])["ticker"])
    assert "S00" not in set(lake.earnings_reactions([DATES[last + 1]])["ticker"])
    rolled = lake.earnings_reactions([DATES[DATES.get_loc(monday) + 1]])
    assert rolled["ticker"].tolist() == ["S01"] and rolled["days"].item() == 1
    assert lake.earnings_coverage() == DATES[40]  # the first one that could be measured
    # No events table at all: no reactions, and the feature is missing, not zero.
    plain = build_lake(tmp_path / "plain",
                       {k: v for k, v in synthetic_tables().items() if k != "events"})
    assert plain.earnings_reactions([DATES[300]]).empty and plain.earnings_coverage() is None
    frame = features.build(plain, [signals(plain)[2]])
    assert frame["ern_reaction"].isna().all() and frame["ern_surprise"].notna().all()


def test_the_surprise_compares_a_quarter_with_the_same_one_a_year_earlier(data):
    day = DATES[330]  # 2021-04-07: the quarter to 2020-12-31 was filed 35 days after it
    quarter = data.quarterly_earnings([day]).set_index("ticker").loc["S02"]
    reported = data.query(
        "SELECT calendardate, netinccmnusd FROM fundamentals WHERE ticker = 'S02' "
        "AND dimension = 'ARQ' ORDER BY calendardate").set_index("calendardate")["netinccmnusd"]
    by_quarter = {str(pd.Timestamp(k).date()): v for k, v in reported.items()}
    assert quarter["filed"] == pd.Timestamp("2021-02-04")
    assert quarter["earned"] == by_quarter["2020-12-31"]
    assert quarter["earned_prior"] == by_quarter["2019-12-31"]
    assert quarter["earned"] != quarter["earned_prior"]
    # The feature scales the change by what the company is worth.
    signal = signals(data)[2]
    frame = features.build(data, [signal]).set_index("ticker")
    q = data.quarterly_earnings([signal]).set_index("ticker").loc["S02"]
    assert frame.loc["S02", "ern_surprise"] == pytest.approx(
        (q["earned"] - q["earned_prior"]) / (frame.loc["S02", "marketcap"] * 1e6))


def test_a_quarter_counts_from_its_filing_day_until_it_is_stale(tmp_path):
    tables = synthetic_tables()
    f = tables["fundamentals"]
    # S04 stops filing after the quarter to 2020-06-30 (filed 2020-08-04); S06's
    # year-earlier quarter was never filed.
    drop = ((f["ticker"] == "S04") & (f["dimension"] == "ARQ")
            & (f["calendardate"] > pd.Timestamp("2020-06-30")))
    drop |= ((f["ticker"] == "S06") & (f["dimension"] == "ARQ")
             & (f["calendardate"] == pd.Timestamp("2019-12-31")))
    lake = build_lake(tmp_path / "lake", {**tables, "fundamentals": f[~drop]})
    filed = pd.Timestamp("2020-08-04")

    def latest(day, ticker):
        table = lake.quarterly_earnings([day]).set_index("ticker")
        return table.loc[ticker] if ticker in table.index else None

    assert latest(filed - pd.Timedelta(days=1), "S04")["filed"] < filed
    assert latest(filed, "S04")["filed"] == filed
    fresh_until = filed + pd.Timedelta(days=QUARTER_FRESH_DAYS - 1)
    assert latest(fresh_until, "S04")["filed"] == filed
    assert latest(fresh_until + pd.Timedelta(days=1), "S04") is None
    lonely = latest(pd.Timestamp("2021-03-01"), "S06")  # the quarter to 2020-12-31
    assert lonely["earned"] > 0 and pd.isna(lonely["earned_prior"])


def test_issuance_is_the_growth_in_shares_whatever_splits_do(tmp_path):
    tables = synthetic_tables()
    daily, stocks = tables["daily"], tables["stocks"]
    # S04 sells a fifth more shares on day 200: it is worth 20% more at the same price.
    issued = (daily["ticker"] == "S04") & (daily["date"] >= DATES[200])
    daily.loc[issued, "marketcap"] *= 1.2
    # S06 buys back a tenth of its shares on day 250.
    bought = (daily["ticker"] == "S06") & (daily["date"] >= DATES[250])
    daily.loc[bought, "marketcap"] *= 0.9
    # S08 splits 2-for-1 on day 220. From then its quoted price is half what it would
    # have been; the adjusted prices are in today's shares throughout, so half all
    # along. Its value doesn't move, and neither should its share count.
    s08 = stocks["ticker"] == "S08"
    stocks.loc[s08 & (stocks["date"] >= DATES[220]), "closeunadj"] /= 2
    stocks.loc[s08, ["close", "closeadj"]] /= 2
    lake = build_lake(tmp_path / "lake", tables)

    counts = lake.share_counts([DATES[100], DATES[300]]).set_index(["date", "ticker"])["shares"]
    assert counts[(DATES[300], "S04")] / counts[(DATES[100], "S04")] == pytest.approx(1.2)
    assert counts[(DATES[300], "S08")] == pytest.approx(counts[(DATES[100], "S08")])

    signal = [d for d in signals(lake) if d >= DATES[320]][0]
    frame = features.build(lake, [signal]).set_index("ticker")
    assert frame.loc["S04", "iss_shares_1y"] == pytest.approx(np.log(1.2))
    assert frame.loc["S06", "iss_shares_1y"] == pytest.approx(np.log(0.9))
    assert frame.loc["S08", "iss_shares_1y"] == pytest.approx(0.0, abs=1e-9)
    assert frame.loc["S02", "iss_shares_1y"] == pytest.approx(0.0, abs=1e-9)
    assert frame["iss_shares_3y"].isna().all()  # the lake is under two years long


def test_the_new_signals_are_on_trial_not_in_the_models():
    assert features.GROUPS["earnings"] == ("ern_reaction", "ern_surprise")
    assert features.GROUPS["issuance"] == ("iss_shares_1y", "iss_shares_3y")
    assert {"earnings", "issuance"} <= set(features.CANDIDATES)
    on_trial = {name for group in features.CANDIDATES for name in features.GROUPS[group]}
    assert not on_trial & set(features.production())
    assert len(features.production()) == 21  # the models' inputs are unchanged
