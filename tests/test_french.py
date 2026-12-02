"""Factor returns from Kenneth French's data library: reading his files, keeping the
table up to date without pestering the site, and what a backtest makes of them."""

import io
import zipfile
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from synthetic import DATES, build_lake

from crispyguide import config, finra, french, ingest, rates, store, validate
from crispyguide.research import backtest, significance, strategies

FIVE, MOMENTUM = french.FILES  # the two file names


def zipped(text: str) -> bytes:
    body = io.BytesIO()
    with zipfile.ZipFile(body, "w") as archive:
        archive.writestr("factors.csv", text.replace("\n", "\r\n"))
    return body.getvalue()


def five(rows) -> bytes:
    """French's five-factor file: (day, market, size, value, profitability, investment, T-bill)."""
    lines = ["This file was created by using the 202609 CRSP database.",
             "The Tbill return is the simple daily rate that, over the number of trading days",
             "", ",Mkt-RF,SMB,HML,RMW,CMA,RF"]
    lines += [f"{day},  " + ",  ".join(f"{v:.2f}" for v in values) for day, *values in rows]
    return zipped("\n".join([*lines, "", "Copyright 2026 Eugene F. Fama and Kenneth R. French"]))


def momentum(rows) -> bytes:
    lines = ["This file contains a momentum factor, constructed from six portfolios.",
             "Missing data are indicated by -99.99 or -999.", "", ",Mom"]
    lines += [f"{day},  {value:.2f}" for day, value in rows]
    return zipped("\n".join([*lines, "", "Copyright 2026 Eugene F. Fama and Kenneth R. French"]))


FIVE_ROWS = [(20240102, -0.67, 0.10, -0.33, -0.01, 0.16, 0.02),
             (20240103, 0.79, -0.26, 0.26, -0.07, -0.20, 0.02),
             (20240104, 0.63, -0.17, -0.10, 0.18, -0.34, 0.02)]
MOMENTUM_ROWS = [(20231229, 0.40), (20240102, 0.55), (20240103, -99.99), (20240104, -0.51)]


class Library:
    """Stands in for French's site."""

    def __init__(self, files):
        self.files, self.asked = dict(files), []

    def get(self, url, timeout=None, headers=None):
        name = url.removeprefix(french.SITE)
        self.asked.append(name)
        body = self.files.get(name)
        return type("Response", (), {"status_code": 200 if body is not None else 404,
                                     "content": body})()


def settings_for(tmp_path):
    return config.Settings(api_key=None, years="5", data_dir=tmp_path,
                           notebook_dir=tmp_path / "nb", tables=())


@pytest.fixture
def short_files(monkeypatch):
    monkeypatch.setattr(french, "MIN_DAYS", 2)  # the real files hold sixty years of days


def test_a_file_is_read_as_decimal_returns_by_day():
    table = french.parse(five(FIVE_ROWS), french.FILES[FIVE])
    assert list(table.columns) == ["date", "mkt_rf", "smb", "hml", "rmw", "cma", "rf"]
    assert table["date"].tolist() == list(pd.to_datetime(["2024-01-02", "2024-01-03",
                                                           "2024-01-04"]))
    assert table["mkt_rf"].tolist() == pytest.approx([-0.0067, 0.0079, 0.0063])
    assert table["rf"].iloc[0] == pytest.approx(0.0002)
    gaps = french.parse(momentum(MOMENTUM_ROWS), french.FILES[MOMENTUM])
    assert gaps["mom"].isna().tolist() == [False, False, True, False]  # -99.99 is "missing"
    with pytest.raises(french.FrenchError, match="layout may have changed"):
        french.parse(momentum(MOMENTUM_ROWS), french.FILES[FIVE])
    with pytest.raises(french.FrenchError, match="isn't a zip"):
        french.parse(b"<html>moved</html>", french.FILES[FIVE])


def test_the_files_are_joined_on_the_days_all_of_them_have(short_files):
    table = french.combine({FIVE: five(FIVE_ROWS), MOMENTUM: momentum(MOMENTUM_ROWS)})
    # Not 29 December (no five-factor row) nor 3 January (momentum missing).
    assert table["date"].tolist() == list(pd.to_datetime(["2024-01-02", "2024-01-04"]))
    assert list(table.columns) == ["date", *french.COLUMNS]
    assert table["mom"].tolist() == pytest.approx([0.0055, -0.0051])


def test_refresh_loads_the_table_and_asks_the_site_once_a_week(tmp_path, short_files):
    settings = settings_for(tmp_path)
    site = Library({FIVE: five(FIVE_ROWS), MOMENTUM: momentum(MOMENTUM_ROWS)})
    assert french.refresh(settings, site) is True
    assert site.asked == [FIVE, MOMENTUM]
    assert french.span(settings.lake) == (date(2024, 1, 2), date(2024, 1, 4))
    meta = store.read_manifest(settings.lake)["tables"]["factor_returns"]
    assert meta["rows"] == 2 and meta["source"] == "french" and meta["version"].startswith(
        "2024-01-04:")
    assert (settings.raw / "french" / FIVE).read_bytes() == site.files[FIVE]

    # Checked moments ago: the nightly update doesn't ask again.
    assert french.refresh(settings, site) is False and len(site.asked) == 2
    # Asked to, it does, and finds nothing new.
    assert french.refresh(settings, site, force=True) is False and len(site.asked) == 4
    # A week on, it asks by itself, and loads what French has added.
    french._checked_file(settings).write_text("2020-01-01T00:00:00+00:00")
    site.files[FIVE] = five([*FIVE_ROWS, (20240105, 0.10, 0.20, 0.30, 0.40, 0.50, 0.02)])
    site.files[MOMENTUM] = momentum([*MOMENTUM_ROWS, (20240105, 1.25)])
    assert french.refresh(settings, site) is True
    assert french.span(settings.lake)[1] == date(2024, 1, 5)


def test_refresh_refuses_files_that_look_wrong(tmp_path, short_files, monkeypatch):
    settings = settings_for(tmp_path)
    good = {FIVE: five(FIVE_ROWS), MOMENTUM: momentum(MOMENTUM_ROWS)}
    french.refresh(settings, Library(good))
    held = store.read_manifest(settings.lake)["tables"]["factor_returns"]["version"]

    earlier = {FIVE: five(FIVE_ROWS[:2]), MOMENTUM: momentum(MOMENTUM_ROWS[:2])}
    in_percent = {FIVE: five([(d, 67.0, *rest) for d, _, *rest in FIVE_ROWS]),
                  MOMENTUM: momentum(MOMENTUM_ROWS)}
    monkeypatch.setattr(french, "MIN_DAYS", 1)
    for files, message in ((earlier, "before what is already held"),
                           (in_percent, "units may have changed"),
                           ({FIVE: good[FIVE]}, "answered 404")):
        with pytest.raises(french.FrenchError, match=message):
            french.refresh(settings, Library(files), force=True)
        assert store.read_manifest(settings.lake)["tables"]["factor_returns"]["version"] == held
    monkeypatch.setattr(french, "MIN_DAYS", 10_000)
    with pytest.raises(french.FrenchError, match="at least 10,000 were expected"):
        french.refresh(settings, Library(good), force=True)


def test_the_daily_update_fetches_them_and_reports_a_failure(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(ingest, "_client", lambda settings: None)
    monkeypatch.setattr(rates, "refresh", lambda settings: None)
    monkeypatch.setattr(finra, "refresh", lambda settings: None)
    monkeypatch.setattr(french, "refresh", lambda settings: called.append("french"))
    assert ingest.refresh_all(settings_for(tmp_path)) == [] and called == ["french"]

    def fails(settings):
        raise french.FrenchError("couldn't reach French's data library")

    monkeypatch.setattr(french, "refresh", fails)
    assert ingest.refresh_all(settings_for(tmp_path)) == ["factor_returns"]


def factor_table(dates, seed=0):
    """Made-up factor returns on the given days."""
    rng = np.random.default_rng(seed)
    table = pd.DataFrame(rng.normal(0.0002, 0.006, (len(dates), len(french.FACTORS))),
                         columns=list(french.FACTORS))
    table.insert(0, "date", dates)
    table["rf"] = 0.0001
    return table


def test_factor_returns_long_out_of_date_are_flagged(tmp_path):
    fresh = pd.bdate_range(end=date.today() - timedelta(days=60), periods=5)
    french.write(tmp_path, factor_table(fresh), version="test")
    checks = {c.name: c for c in validate.run(tmp_path)}
    assert checks["factor_returns: fresh"].ok  # two months behind is how French publishes
    old = pd.bdate_range(end=date.today() - timedelta(days=200), periods=5)
    french.write(tmp_path, factor_table(old), version="test")
    stale = {c.name: c for c in validate.run(tmp_path)}["factor_returns: fresh"]
    assert not stale.ok and stale.level == "warn"


def test_factor_alpha_finds_the_leans_and_what_is_left():
    days = pd.bdate_range("2015-01-01", periods=1500)
    factors = factor_table(days, seed=1).set_index("date")
    noise = np.random.default_rng(2).normal(0, 0.0005, len(days))
    # 5% a year of its own, on top of the market, some momentum and a lean against value.
    strategy = (factors["rf"] + 0.05 / 252 + 0.8 * factors["mkt_rf"] + 0.5 * factors["mom"]
                - 0.3 * factors["hml"] + noise)
    daily = pd.DataFrame({"strategy": strategy})
    got = significance.factor_alpha(daily, factors)
    assert got["days"] == 1500 and got["from"] == "2015-01-01"
    assert got["alpha"] == pytest.approx(0.05, abs=0.015)
    assert got["loadings"]["mkt_rf"] == pytest.approx(0.8, abs=0.03)
    assert got["loadings"]["mom"] == pytest.approx(0.5, abs=0.03)
    assert got["loadings"]["hml"] == pytest.approx(-0.3, abs=0.03)
    assert abs(got["loadings"]["smb"]) < 0.03 and abs(got["loading_t"]["smb"]) < 3
    assert got["loading_t"]["mkt_rf"] > 20 and got["explained"] > 0.8
    # The market alone leaves the momentum and value leans inside "alpha".
    expected = 0.05 + 252 * (0.5 * factors["mom"].mean() - 0.3 * factors["hml"].mean())
    assert got["market_alpha"] == pytest.approx(expected, abs=0.03)
    lines = significance.describe_factors(got)
    assert "6 standard factors" in lines[0] and "momentum +0.5" in lines[1]

    # The days both have: factor files run behind, and a strategy may start later.
    behind = significance.factor_alpha(daily, factors.iloc[:-40])
    assert behind["days"] == 1460 and behind["to"] == str(days[-41].date())
    assert significance.factor_alpha(daily, factors.iloc[:200]) is None  # under a year
    assert significance.factor_alpha(daily, None) is None
    assert significance.describe_factors(None) == []


def test_a_backtest_reports_the_attribution_when_the_lake_has_the_factors(
        tmp_path, monkeypatch):
    monkeypatch.setattr(significance, "MIN_FACTOR_DAYS", 60)  # the synthetic lake is short
    data = build_lake(tmp_path / "lake")
    strategy = strategies.make("etf-rotation")
    assert "factors" not in backtest.run(strategy, data).confidence  # no table: no attribution
    assert data.factor_returns() is None

    french.write(tmp_path / "lake", factor_table(DATES[:-30]), version="test")
    data = build_lake(tmp_path / "lake", {})  # the same lake, read again
    assert list(data.factor_returns().columns) == list(french.COLUMNS)
    result = backtest.run(strategy, data)
    factors = result.confidence["factors"]
    assert set(factors["loadings"]) == set(french.FACTORS)
    assert factors["to"] == str(DATES[-31].date()) and factors["days"] >= 60
    assert any("standard factors" in line for line in significance.describe(result.confidence))


def test_the_command_line_shows_the_factors(tmp_path, monkeypatch, capsys):
    from crispyguide import cli

    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    assert cli.main(["factors"]) == 1  # nothing loaded yet: says how to load it
    french.write(tmp_path / "lake", factor_table(pd.bdate_range("2020-01-01", periods=600)),
                 version="test")
    capsys.readouterr()
    assert cli.main(["factors"]) == 0
    out = capsys.readouterr().out
    assert "600 days, 2020-01-01 to" in out
    for name in french.FACTORS.values():
        assert name in out
