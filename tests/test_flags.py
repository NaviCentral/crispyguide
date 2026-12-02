"""Red flags: which disclosures count, for how long, and where they show up."""

import pandas as pd
import pytest
from synthetic import DATES, build_lake, synthetic_tables

from crispyguide.ml import features, redflags
from crispyguide.research import backtest, flags, strategies
from crispyguide.research.data import rebalance_dates


def at(data, day):
    """The flags in force on a day, by ticker."""
    return flags.table(data, [pd.Timestamp(day)]).set_index("ticker")


def test_a_flag_counts_from_the_day_after_its_filing_for_a_year(tmp_path):
    data = build_lake(tmp_path / "lake")
    # 8-K filings begin on 15 January 2020 here, so flags are known a year later.
    assert flags.coverage(data) == DATES[10] + pd.Timedelta(days=365)
    assert flags.table(data, [DATES[250]]).empty  # too early to say a stock is clean

    june, july = at(data, "2021-06-30"), at(data, "2021-07-30")
    # S17 changed auditor on 30 June: not known at that close, known a month on.
    assert "S17" not in june.index and july.loc["S17", "auditor_change"]
    # S16's private sale of 29 July 2020 counted for a year, and no longer.
    assert june.loc["S16", "private_sale"] and "S16" not in july.index
    # The filing's other items (exhibits, other events) are not flags.
    assert july.loc["S05", list(flags.EVENTS.values())].sum() == 1


def test_warnings_count_the_four_events_and_a_heavy_rewrite(tmp_path):
    data = build_lake(tmp_path / "lake")
    now = at(data, data.calendar[-1])
    # A fifth of the reports have the most new risk passages: here those at 0.10 and over.
    rewritten = set(now.index[now["risk_rewrite"]])
    assert rewritten == {f"S{k:02d}" for k in range(40) if k % 7 >= 5}
    assert now.loc["S05", ["auditor_change", "risk_rewrite"]].all()
    assert now.loc["S05", "warnings"] == 2 and now.loc["S10", "warnings"] == 1
    assert now.loc["S14", ["listing_notice", "private_sale"]].all()
    assert now.loc["S14", "warnings"] == 2
    # Exit costs, impairments and debt due early are recorded but are not warnings.
    assert now.loc["S21", "impairment"] and now.loc["S21", "warnings"] == 0
    assert now.loc["S22", "debt_accelerated"] and now.loc["S22", "warnings"] == 0
    assert now.loc["S20", "exit_costs"] and now.loc["S20", "warnings"] == 1  # it also rewrote

    words = flags.latest(data)
    assert words["S05"] == "auditor changed, risk factors rewritten"
    assert words["S14"] == "listing notice, shares sold privately"
    assert "S21" not in words.index and "S00" not in words.index


def test_without_filings_or_events_the_flags_are_fewer_or_none(tmp_path):
    tables = synthetic_tables()
    no_reports = build_lake(tmp_path / "a", {k: v for k, v in tables.items()
                                             if k != "filing_changes"})
    now = at(no_reports, no_reports.calendar[-1])
    assert not now["risk_rewrite"].any() and now.loc["S05", "warnings"] == 1
    no_events = build_lake(tmp_path / "b", {k: v for k, v in tables.items() if k != "events"})
    assert flags.coverage(no_events) is None
    assert flags.table(no_events, [no_events.calendar[-1]]).empty
    assert flags.latest(no_events).empty
    with pytest.raises(ValueError, match="no events table"):
        redflags.frame(no_events)


def test_flag_features_are_built_but_on_trial(tmp_path):
    data = build_lake(tmp_path / "lake")
    dates = [d for d in rebalance_dates(data.calendar, "monthly")
             if data.calendar.get_loc(d) >= features.WARMUP]
    frame = features.build(data, dates)
    names = list(features.GROUPS["flags"])
    assert set(names) == set(features.FLAG_FEATURES) and "flags" in features.CANDIDATES
    assert not set(names) & set(features.production())
    # Before a year of filings is on record a flag is missing, not zero.
    early = frame[frame["date"] == dates[0]]
    assert dates[0] < flags.coverage(data) and early[names].isna().all().all()
    last = frame[frame["date"] == dates[-1]].set_index("ticker")
    assert last.loc["S05", "flg_auditor"] == 1 and last.loc["S05", "flg_warnings"] == 2
    assert last.loc["S10", "flg_restated"] == 1 and last.loc["S10", "flg_auditor"] == 0
    assert last.loc["S14", ["flg_listing", "flg_private_sale"]].tolist() == [1, 1]
    assert last.loc["S20", "flg_exit"] == 1 and last.loc["S21", "flg_impaired"] == 1
    assert last.loc["S22", "flg_debt"] == 1 and last.loc["S01", names].sum() == 0
    assert not last[names].isna().any().any()


def test_the_study_compares_flagged_stocks_with_the_rest(tmp_path):
    data = build_lake(tmp_path / "lake")
    stocks = redflags.frame(data, model=None)
    assert stocks["date"].min() >= flags.coverage(data) and stocks["fifth"].isna().all()
    result = redflags.study(data, stocks=stocks).set_index("flag")
    assert list(result.index[:5]) == [flags.LABELS[name] for name in flags.WARNINGS]
    assert {"any warning", "two or more warnings"} <= set(result.index)
    rewrite = result.loc["risk factors rewritten"]
    # Ten of forty stocks rewrote; the ranked universe leaves about eight of thirty.
    assert 5 <= rewrite["stocks a month"] <= 10 and rewrite["months"] >= 3
    month = stocks[stocks["date"] == stocks["date"].max()]
    flagged = month[month["risk_rewrite"]]
    excess = flagged["forward_return"].mean() - month["forward_return"].mean()
    by_hand = (stocks.groupby("date").apply(
        lambda m: m.loc[m["risk_rewrite"], "forward_return"].mean() - m["forward_return"].mean(),
        include_groups=False))
    assert by_hand.iloc[-1] == pytest.approx(excess)
    assert rewrite["excess a year"] == pytest.approx(by_hand.mean() * 12)
    # One stock a month is not a group: no figure for it.
    assert pd.isna(result.loc["auditor changed", "excess a year"])
    assert not result.loc["exit costs", "warning"] and result.loc["any warning", "warning"]
    small = redflags.study(data, max_mcap=1000.0, stocks=stocks)
    assert small.attrs["stocks"] < result.attrs["stocks"]


def test_screens_show_each_stocks_warnings(tmp_path, monkeypatch, capsys):
    from crispyguide import cli

    data = build_lake(tmp_path / "lake")
    strategy = strategies.make("stock-factors", {"top_n": "5", "keep_rank": "10"})
    date, table, weights = backtest.screen(strategy, data)
    assert table.loc["S05", "warnings"] == "auditor changed, risk factors rewritten"
    assert table.loc["S01", "warnings"] == "" and len(weights) == 5
    # Backtests rank many dates and don't carry the column.
    assert "warnings" not in backtest.run(strategy, data).holdings
    funds = backtest.screen(strategies.make("etf-rotation"), data)[1]
    assert "warnings" not in funds

    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    assert cli.main(["flags", "show", "S05", "s01"]) == 0
    out = capsys.readouterr().out
    assert "auditor changed              2 companies" in out
    assert "accounts restated            1 company\n" in out
    assert "S05: auditor changed, risk factors rewritten" in out and "S01: no warnings" in out
    assert cli.main(["flags", "study", "--model", "none"]) == 0
    out = capsys.readouterr().out
    assert "Red flags among all ranked stocks" in out and "tested with them, not warnings" in out
