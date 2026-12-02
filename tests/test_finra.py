"""Short interest from FINRA: which files to ask for and when, reading both of its
layouts, matching symbols to tickers, and using a figure only once it was public."""

import gzip
from datetime import date, timedelta

import pandas as pd
import pytest
from synthetic import (
    DATES,
    RENAME,
    SHARES,
    SHORT_GROWS,
    build_lake,
    settlement_dates,
    synthetic_tables,
)

from crispyguide import config, finra, ingest, rates, store, validate
from crispyguide.ml import features
from crispyguide.research.data import SHORT_KNOWN_AFTER, rebalance_dates

HEADER = ("accountingYearMonthNumber|symbolCode|issueName|issuerServicesGroupExchangeCode|"
          "marketClassCode|currentShortPositionQuantity|previousShortPositionQuantity|"
          "stockSplitFlag|averageDailyVolumeQuantity|daysToCoverQuantity|revisionFlag|"
          "changePercent|changePreviousNumber|settlementDate")
SECURITIES = [("AA", "Alcoa Corporation", "NYSE", 14308061, 3836979, "3.73"),
              ("BRKB", "Berkshire Hathaway Class B", "NYSE", 10578365, 3898791, "2.71"),
              ("AAALF", "Aareal Bank AG AKT", "OTC", 16788, 0, "999.99"),
              # As FINRA wrote it in 2018: quote marks in a name, in a file that quotes nothing.
              ("DOD", '"ELEMENTS ""Dogs of the Dow""', "ARCA", 613, 4445, "1.00")]


def published(day: date, quoted: bool = False, scale: int = 1) -> bytes:
    """The file FINRA publishes for a settlement date, in its old or new layout."""
    lines = [HEADER.split("|")]
    for symbol, issue, market, short, volume, cover in SECURITIES:
        lines.append([f"{day:%Y%m%d}", symbol, issue, "A", market, str(short * scale), "1", "",
                      str(volume), cover, "", "1.0", "1", f"{day:%Y-%m-%d}"])
    def wrap(cell):
        if not quoted:
            return cell
        return '"' + cell.replace('"', '""') + '"' if cell else ""

    return ("\n".join("|".join(wrap(cell) for cell in line) for line in lines) + "\n").encode()


class Finra:
    """Stands in for FINRA's file store: 403 for a day it has no file for."""

    def __init__(self, days, quoted=False):
        self.days, self.quoted, self.asked = set(days), quoted, []

    def get(self, url, timeout=None, headers=None):
        day = pd.Timestamp(url.removeprefix(finra.SITE)[4:12]).date()
        self.asked.append(day)
        body = published(day, self.quoted) if day in self.days else None
        return type("Response", (), {"status_code": 200 if body else 403, "content": body})()


def settings_for(tmp_path):
    return config.Settings(api_key=None, years="5", data_dir=tmp_path,
                           notebook_dir=tmp_path / "nb", tables=())


@pytest.fixture
def small_files(monkeypatch):
    monkeypatch.setattr(finra, "MIN_ROWS", 3)  # a real file lists about 20,000 securities


def test_settlement_dates_are_the_15th_and_the_month_end_or_the_weekday_before():
    cycles = finra.cycles(date(2026, 11, 1), date(2026, 12, 31))
    # 15 November 2026 is a Sunday: the Friday before, then the days before that.
    assert cycles[0][:2] == [date(2026, 11, 13), date(2026, 11, 12)]
    assert [days[0] for days in cycles] == [date(2026, 11, 13), date(2026, 11, 30),
                                            date(2026, 12, 15), date(2026, 12, 31)]
    # Only cycles whose likeliest day is in the range.
    assert [d[0] for d in finra.cycles(date(2026, 11, 14), date(2026, 12, 14))] == [
        date(2026, 11, 30)]
    assert finra.cycles(finra.FIRST, date(2018, 1, 31))[0][0] == date(2017, 12, 29)


def test_both_layouts_are_read_and_no_trading_means_no_days_to_cover(small_files):
    day = date(2018, 1, 12)
    old, new = finra.parse(published(day), day), finra.parse(published(day, quoted=True), day)
    pd.testing.assert_frame_equal(old, new)
    assert list(old.columns) == list(finra.SCHEMA.columns)
    row = old.set_index("symbol").loc["BRKB"]
    assert row["short_interest"] == 10578365 and row["days_to_cover"] == 2.71
    assert row["settlement"] == day and row["market"] == "NYSE"
    assert pd.isna(old.set_index("symbol").loc["AAALF", "days_to_cover"])  # 999.99
    assert old.set_index("symbol").loc["DOD", "short_interest"] == 613
    with pytest.raises(finra.FinraError, match="not one whole settlement date"):
        finra.parse(published(day), date(2018, 1, 31))
    with pytest.raises(finra.FinraError, match="layout may have changed"):
        finra.parse(b"symbol|shares\nAA|1\nBB|2\nCC|3\n", day)


def test_refresh_loads_the_history_then_only_what_is_due(tmp_path, small_files, monkeypatch):
    monkeypatch.setattr(finra, "FIRST", date(2026, 9, 30))
    settings = settings_for(tmp_path)
    # 15 October 2026 is a Thursday, but say the file is dated the day before (a holiday).
    site = Finra([date(2026, 9, 30), date(2026, 10, 14), date(2026, 10, 30)])
    assert finra.refresh(settings, site, today=date(2026, 11, 20), pause=0) is True
    table = finra.held(settings.lake)
    assert sorted(set(table["settlement"])) == [date(2026, 9, 30), date(2026, 10, 14),
                                                date(2026, 10, 30)]
    # Asked for the 15th first, then the day before; and not yet for 13 November,
    # which FINRA publishes seven business days later, on the 24th.
    assert site.asked == [date(2026, 9, 30), date(2026, 10, 15), date(2026, 10, 14),
                          date(2026, 10, 30)]
    meta = store.read_manifest(settings.lake)["tables"]["short_interest"]
    assert meta["rows"] == 12 and meta["version"] == "2026-10-30" and meta["source"] == "finra"
    kept = settings.raw / "finra" / "shrt20261014.csv.gz"
    assert gzip.decompress(kept.read_bytes()) == published(date(2026, 10, 14))

    # Nothing is due the next day: the site isn't asked.
    assert finra.refresh(settings, site, today=date(2026, 11, 21), pause=0) is False
    assert len(site.asked) == 4
    # Once it is due but not out, it asks and changes nothing; once out, it loads it.
    assert finra.refresh(settings, site, today=date(2026, 11, 23), pause=0) is False
    assert site.asked[4:] == [date(2026, 11, 13), date(2026, 11, 12), date(2026, 11, 11)]
    site.days.add(date(2026, 11, 13))
    assert finra.refresh(settings, site, today=date(2026, 11, 25), pause=0) is True
    assert max(finra.held(settings.lake)["settlement"]) == date(2026, 11, 13)
    info, rows = finra.summary(settings.lake, ["brk.b"])
    assert info == {"first": date(2026, 9, 30), "last": date(2026, 11, 13), "dates": 4,
                    "securities": 4}
    assert rows["settlement"].tolist() == [date(2026, 10, 30), date(2026, 11, 13)]


def test_the_daily_update_fetches_it_and_reports_a_failure(tmp_path, monkeypatch):
    from crispyguide import french

    called = []
    monkeypatch.setattr(ingest, "_client", lambda settings: None)
    monkeypatch.setattr(rates, "refresh", lambda settings: None)
    monkeypatch.setattr(french, "refresh", lambda settings: None)
    monkeypatch.setattr(finra, "refresh", lambda settings: called.append("finra"))
    assert ingest.refresh_all(settings_for(tmp_path)) == [] and called == ["finra"]

    def fails(settings):
        raise finra.FinraError("FINRA answered 500")

    monkeypatch.setattr(finra, "refresh", fails)
    assert ingest.refresh_all(settings_for(tmp_path)) == ["short_interest"]


def test_old_short_interest_is_flagged(tmp_path, small_files):
    day = date.today() - timedelta(days=20)
    finra.write(tmp_path, finra.parse(published(day), day))
    assert {c.name: c for c in validate.run(tmp_path)}["short_interest: fresh"].ok
    day = date.today() - timedelta(days=90)
    finra.write(tmp_path, finra.parse(published(day), day))
    stale = {c.name: c for c in validate.run(tmp_path)}["short_interest: fresh"]
    assert not stale.ok and stale.level == "warn"


def test_symbols_are_matched_to_the_ticker_that_traded_under_them(tmp_path):
    data = build_lake(tmp_path / "lake")
    names = data._symbol_history()
    old, new = RENAME[0], RENAME[1]
    renamed = names[names["ticker"] == new].set_index("symbol")
    assert renamed.loc[old, "until"] == RENAME[2] and renamed.loc[new, "since"] == RENAME[2]
    # A delisted company's ticker may carry a number for a reused symbol: both forms.
    assert set(names.loc[names["ticker"] == "S39", "symbol"]) == {"S39", "S"}
    table = data._short_interest()
    days = settlement_dates()
    # S02 has a figure on every date: under OLD before its rename, under S02 after.
    assert set(table.loc[table["ticker"] == new, "settlement"]) == set(days)
    assert not table["ticker"].isin([old, "ZZZZF"]).any()
    # Shares short over shares outstanding on the day: stock k has 1% + k/500.
    first = table[table["settlement"] == days[0]].set_index("ticker")
    assert first.loc["S10", "ratio"] == pytest.approx(0.01 + 10 / 500)
    assert first.loc["S10", "days_to_cover"] == pytest.approx(SHARES * 0.03 / 1e6)
    assert set(table.loc[table["ticker"] == "S39", "settlement"]) == {
        d for d in days if d < DATES[300]}  # until it delisted


def test_a_figure_counts_only_once_finra_had_published_it(tmp_path):
    data = build_lake(tmp_path / "lake")
    days = settlement_dates()
    settlement = days[12]  # 2020-07-15
    known = data.calendar[data.calendar.get_loc(settlement) + SHORT_KNOWN_AFTER]
    before = data.short_interest([data.calendar[data.calendar.get_loc(known) - 1]])
    after = data.short_interest([known])
    assert set(before["settlement"]) == {days[11]} and set(after["settlement"]) == {settlement}
    assert data.short_interest_coverage() == data.calendar[
        data.calendar.get_loc(days[0]) + SHORT_KNOWN_AFTER]
    assert data.short_interest([days[0]]).empty  # nothing published yet
    assert data.short_interest([DATES[-1]]).empty or (
        DATES[-1] - days[-1]).days <= 45  # the last figure goes stale

    grows = after.set_index("ticker")
    # Six cycles on, the growing stock's ratio is up by six half-points; the rest unchanged.
    assert grows.loc[SHORT_GROWS, "ratio_change"] == pytest.approx(6 * 0.005)
    assert grows.loc["S10", "ratio_change"] == pytest.approx(0.0, abs=1e-12)
    early = data.short_interest([data.calendar[data.calendar.get_loc(days[2]) + 10]])
    assert early["ratio_change"].isna().all()  # no figure three months before yet

    tables = {k: v for k, v in synthetic_tables().items() if k != "short_interest"}
    without = build_lake(tmp_path / "plain", tables)
    assert without.short_interest([known]).empty and without.short_interest_coverage() is None


def test_short_interest_features_are_built_but_on_trial(tmp_path):
    data = build_lake(tmp_path / "lake")
    signal = [d for d in rebalance_dates(data.calendar, "monthly")
              if data.calendar.get_loc(d) >= features.WARMUP][3]
    frame = features.build(data, [signal]).set_index("ticker")
    assert features.GROUPS["short"] == ("shi_ratio", "shi_days", "shi_change")
    assert "short" in features.CANDIDATES
    assert not set(features.GROUPS["short"]) & set(features.production())
    assert frame.loc["S10", "shi_ratio"] == pytest.approx(0.03)
    assert frame.loc["S10", "shi_days"] == pytest.approx(1.5)
    assert frame.loc[SHORT_GROWS, "shi_change"] == pytest.approx(0.03)
    # The figure for the signal date itself isn't out yet: the one before is used.
    used = data.short_interest([signal])["settlement"].iloc[0]
    assert used < signal and (signal - used).days >= 10


def test_the_command_line_shows_what_is_held(tmp_path, monkeypatch, capsys, small_files):
    from crispyguide import cli

    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    assert cli.main(["short"]) == 1  # nothing loaded: says how to load it
    for day in (date(2026, 10, 30), date(2026, 11, 13)):
        have = finra.held(tmp_path / "lake")
        new = finra.parse(published(day, scale=2 if day.month == 11 else 1), day)
        finra.write(tmp_path / "lake", new if have is None else pd.concat([have, new]))
    capsys.readouterr()
    assert cli.main(["short", "BRK.B", "aa"]) == 0
    out = capsys.readouterr().out
    assert "2 settlement dates, 2026-10-30 to 2026-11-13; 4 securities on the last" in out
    assert "BRKB   2026-11-13      21,156,730 shares short, 2.7 days to cover" in out
    assert "AA     2026-10-30      14,308,061 shares short" in out
