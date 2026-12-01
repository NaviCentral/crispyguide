import hashlib
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from synthetic import DATES, build_lake, rates_frame, synthetic_tables

from crispyguide import config, rates, store, validate
from crispyguide.research import backtest, strategies, sweep
from crispyguide.research.data import CASH_FEE

ARCHIVE = b"""date,1 mo,2 mo,3 mo,6 mo,1 yr,2 yr,10 yr,30 yr
01/02/1990,,,7.83,7.89,7.81,7.87,7.94,8.0
01/03/1990,,,7.89,7.94,7.85,7.94,7.99,8.04
12/29/2023,5.6,5.59,5.4,5.26,4.79,4.23,3.88,4.03
"""
YEAR_2024 = b"""Date,"1 Mo","1.5 Month","2 Mo","3 Mo","6 Mo","1 Yr","2 Yr","10 Yr","30 Yr","50 Yr"
01/03/2024,5.54,N/A,5.48,5.48,5.25,4.81,4.33,3.91,4.05,4.50
01/02/2024,5.55,N/A,5.54,5.46,5.24,4.80,4.33,3.95,4.08,4.51
"""
FOLDER = "/resource-center/data-chart-center/interest-rates/daily-treasury-rate-archives/"


def settings_for(tmp_path):
    return config.Settings(api_key=None, years="5", data_dir=tmp_path,
                           notebook_dir=tmp_path / "nb", tables=())


class Treasury:
    """Stands in for the Treasury's site: the list of files and the files."""

    def __init__(self, files, effective="2024-01-03"):
        self.files, self.effective, self.asked, self.lie_about = dict(files), effective, [], None

    def get(self, url, timeout=None, headers=None):
        path = url.removeprefix(rates.SITE)
        self.asked.append(path)
        if path == rates.MANIFEST:
            artifacts = [{"path": FOLDER + name, "bytes": len(body),
                          "sha256": hashlib.sha256(
                              b"other" if name == self.lie_about else body).hexdigest()}
                         for name, body in self.files.items()]
            # The real list carries many other files too.
            artifacts.append({"path": FOLDER + "bill-rates-2024.csv", "sha256": "0" * 64})
            body = json.dumps({"effective_date": self.effective, "artifacts": artifacts}).encode()
        else:
            body = self.files.get(path.removeprefix(FOLDER))
        return type("Response", (), {"status_code": 200 if body is not None else 404,
                                     "content": body})()


def site():
    return Treasury({"par-yield-curve-rates-1990-1999.csv": b"date,3 mo\n01/02/1990,1.0\n",
                     "par-yield-curve-rates-1990-2023.csv": ARCHIVE,
                     "par-yield-curve-rates-2024.csv": YEAR_2024})


def test_both_file_layouts_parse_to_the_same_columns():
    old, new = rates.parse(ARCHIVE), rates.parse(YEAR_2024)
    assert list(old.columns) == ["date", "yield_1m", "yield_2m", "yield_3m", "yield_6m",
                                 "yield_1y", "yield_2y", "yield_10y", "yield_30y"]
    assert old["date"].iloc[0] == pd.Timestamp("1990-01-02")
    assert pd.isna(old["yield_1m"].iloc[0]) and old["yield_3m"].iloc[0] == 7.83
    # A quoted header, "N/A", and a maturity this code has no column for.
    assert "yield_6w" in new and new["yield_6w"].isna().all()
    assert not any("50" in c for c in new.columns)
    assert new.loc[new["date"] == "2024-01-02", "yield_10y"].item() == 3.95


def test_files_are_chosen_to_cover_each_year_once():
    def listed(*names):
        return [{"path": FOLDER + n} for n in names]

    chosen = rates.choose(listed(
        "par-yield-curve-rates-1990-1999.csv", "par-yield-curve-rates-1990-2023.csv",
        "par-yield-curve-rates-2000-2009.csv", "par-yield-curve-rates-2024.csv",
        "par-yield-curve-rates-2025.csv", "par-real-yield-curve-rates-2025.csv",
        "par-yield-curve-rates-2025.xml"))
    assert [a["path"].removeprefix(FOLDER) for a in chosen] == [
        "par-yield-curve-rates-1990-2023.csv", "par-yield-curve-rates-2024.csv",
        "par-yield-curve-rates-2025.csv"]
    with pytest.raises(rates.RatesError, match="gap before 2025"):
        rates.choose(listed("par-yield-curve-rates-1990-2023.csv",
                            "par-yield-curve-rates-2025.csv"))
    with pytest.raises(rates.RatesError, match="none found"):
        rates.choose(listed("bill-rates-2024.csv"))


def test_refresh_loads_the_table_and_then_fetches_only_what_changed(tmp_path):
    settings, treasury = settings_for(tmp_path), site()
    assert rates.refresh(settings, treasury) is True
    assert treasury.asked == [rates.MANIFEST, FOLDER + "par-yield-curve-rates-1990-2023.csv",
                              FOLDER + "par-yield-curve-rates-2024.csv"]
    with store.connect(settings.lake) as con:
        rows = con.execute("SELECT date, yield_3m, yield_6w FROM rates ORDER BY date").fetchall()
    assert [r[0] for r in rows] == [date(1990, 1, 2), date(1990, 1, 3), date(2023, 12, 29),
                                    date(2024, 1, 2), date(2024, 1, 3)]
    assert rows[-1][1:] == (5.48, None)
    meta = store.read_manifest(settings.lake)["tables"]["rates"]
    assert meta["rows"] == 5 and meta["primary_key"] == ["date"]
    assert all(c.ok for c in validate.run(settings.lake) if c.name == "rates: plausible yields")

    # Nothing new: only the list is asked for.
    treasury.asked.clear()
    assert rates.refresh(settings, treasury) is False
    assert treasury.asked == [rates.MANIFEST]

    # A new day: the year's file is fetched again, the archive read from disk.
    treasury.files["par-yield-curve-rates-2024.csv"] = (
        YEAR_2024 + b"01/04/2024,5.56,N/A,5.48,5.48,5.25,4.85,4.38,3.99,4.13,4.6\n")
    treasury.effective = "2024-01-04"
    treasury.asked.clear()
    assert rates.refresh(settings, treasury) is True
    assert treasury.asked == [rates.MANIFEST, FOLDER + "par-yield-curve-rates-2024.csv"]
    assert rates.latest(settings.lake)["date"].iloc[0] == date(2024, 1, 4)
    assert "10-year 3.99%" in rates.describe(rates.latest(settings.lake).iloc[-1])
    assert "inverted" in rates.describe(rates.latest(settings.lake).iloc[-1])


def test_refresh_refuses_files_that_look_wrong(tmp_path):
    settings = settings_for(tmp_path)
    treasury = site()
    rates.refresh(settings, treasury)
    held = store.read_manifest(settings.lake)["tables"]["rates"]["version"]

    def refused(change, message, **site_changes):
        broken = site()
        broken.effective = "2024-02-01"
        broken.files.update(change)
        for name, value in site_changes.items():
            setattr(broken, name, value)
        with pytest.raises(rates.RatesError, match=message):
            rates.refresh(settings, broken)
        assert store.read_manifest(settings.lake)["tables"]["rates"]["version"] == held

    year = "par-yield-curve-rates-2024.csv"
    # Caught mid-update: the file isn't the one the list describes.
    refused({}, "checksum", lie_about=year)
    # A yield of 548 percent is a misplaced decimal point, not a market.
    refused({year: YEAR_2024.replace(b"5.48,5.48", b"5.48,548")}, "outside")
    refused({year: YEAR_2024 + b"01/03/2024,5.5,N/A,5.4,5.4,5.2,4.8,4.3,3.9,4.0,4.5\n"}, "twice")
    # Files that end before what is already held would wind the table back.
    refused({year: b'Date,"3 Mo","2 Yr","10 Yr"\n01/02/2024,5.46,4.33,3.95\n'}, "keeping what")
    del treasury.files[year]
    treasury.files["par-yield-curve-rates-2025.csv"] = YEAR_2024.replace(b"2024", b"2025")
    with pytest.raises(rates.RatesError, match="gap before 2025"):
        rates.refresh(settings, treasury)


def test_stale_rates_are_flagged(tmp_path):
    tables = {"rates": rates_frame(pd.bdate_range(end=date.today() - timedelta(days=30),
                                                  periods=5))}
    build_lake_tables(tmp_path, tables)
    checks = {c.name: c for c in validate.run(tmp_path)}
    assert not checks["rates: fresh"].ok and checks["rates: fresh"].level == "warn"
    assert checks["rates: plausible yields"].ok


def build_lake_tables(lake, tables):
    from synthetic import write_table

    for name, frame in tables.items():
        write_table(lake, name, frame)


# ---------------------------------------------------------------- what research sees

LAUNCH = 200  # the day (an index into DATES) the T-bill fund's prices begin


def late_tbill_fund(tmp_path, launch=LAUNCH, **rates_options):
    """A lake whose T-bill fund starts on day `launch`, with Treasury yields throughout."""
    tables = synthetic_tables()
    funds = tables["funds"]
    tables["funds"] = funds[~((funds["ticker"] == "BIL") & (funds["date"] < DATES[launch]))]
    tables["rates"] = rates_frame(**rates_options)
    return build_lake(tmp_path / "lake", tables)


def test_yields_are_laid_on_the_trading_calendar(tmp_path):
    data = late_tbill_fund(tmp_path, closed=(10, 11))
    table = data.rates()
    assert table.index.equals(data.calendar)
    # The bond market was shut on days 10 and 11: the last curve published stands.
    assert table["yield_10y"].iloc[9:13].tolist() == [3.5] * 4
    assert build_lake(tmp_path / "plain").rates() is None


def test_tbills_before_the_fund_are_modelled_from_the_three_month_yield(tmp_path):
    data = late_tbill_fund(tmp_path)
    real = data.query("SELECT date, closeadj FROM funds WHERE ticker = 'BIL' ORDER BY date")
    prices = data.fund_prices(["BIL", "SPY"])["BIL"]
    assert prices.notna().all()
    # From its launch the fund's own prices are untouched.
    assert prices.iloc[LAUNCH:].to_numpy() == pytest.approx(real["closeadj"].to_numpy())
    assert data.cash_modelled_before() == DATES[LAUNCH]
    # Before it, each day earns the yield (2%) less the fund's fee for the days since.
    earned = prices.pct_change().iloc[1 : LAUNCH + 1]
    days = pd.Series(DATES).diff().dt.days.iloc[1 : LAUNCH + 1].to_numpy()
    assert earned.to_numpy() == pytest.approx((0.02 - CASH_FEE) * days / 365)
    assert set(days) == {1, 3}  # weekends earn three days' interest

    # Without Treasury yields nothing is made up.
    tables = synthetic_tables()
    funds = tables["funds"]
    tables["funds"] = funds[~((funds["ticker"] == "BIL") & (funds["date"] < DATES[LAUNCH]))]
    plain = build_lake(tmp_path / "plain", tables)
    assert plain.fund_prices(["BIL"])["BIL"].iloc[:LAUNCH].isna().all()
    assert plain.cash_modelled_before() is None


def test_tbill_history_stops_where_yields_do(tmp_path):
    tables = synthetic_tables()
    funds = tables["funds"]
    tables["funds"] = funds[~((funds["ticker"] == "BIL") & (funds["date"] < DATES[LAUNCH]))]
    tables["rates"] = rates_frame().iloc[100:]  # yields known only from day 100
    data = build_lake(tmp_path / "lake", tables)
    prices = data.fund_prices(["BIL"])["BIL"]
    # Day 100's yield is the first known, and earns from day 100 to 101.
    assert prices.iloc[:100].isna().all() and prices.iloc[100:].notna().all()


def test_backtests_earn_and_measure_against_modelled_tbills(tmp_path):
    data = late_tbill_fund(tmp_path, launch=380)
    strategy = strategies.make("etf-rotation", {"lookback_months": "3"})
    result = backtest.run(strategy, data, end=DATES[370])  # all before the fund existed
    risk_free = result.daily["risk_free"]
    assert (risk_free.iloc[1:] > 0).all()
    years = (risk_free.index[-1] - risk_free.index[0]).days / 365
    # Interest compounds daily, so growth is the exponential of rate x time.
    assert (1 + risk_free).prod() - 1 == pytest.approx(np.expm1((0.02 - CASH_FEE) * years),
                                                       rel=1e-3)
    assert np.isfinite(result.stats.loc["Sharpe ratio", "strategy"])
    # Momentum is compared with what T-bills earned over the same months, not with zero.
    i = 300
    tbills = data.fund_prices(["BIL"])["BIL"]
    earned = tbills.iloc[i] / tbills.iloc[i - 63] - 1
    table = strategy.rank(data, [data.calendar[i]])[data.calendar[i]]
    assert earned == pytest.approx((0.02 - CASH_FEE) * 91 / 365, rel=0.02)
    assert table["beats_cash"].equals(table["score"] > earned)


def test_carry_adds_a_bond_funds_yield_over_tbills_to_its_score(tmp_path):
    data = late_tbill_fund(tmp_path)  # 3-month 2.0%, 7-year 3.2%, 10- and 20-year 3.5%
    date_ = data.calendar[300]
    plain = strategies.make("etf-rotation").rank(data, [date_])[date_]
    tilted = strategies.make("etf-rotation", {"carry": "2"}).rank(data, [date_])[date_]
    assert "carry" not in plain
    gain = (tilted["score"] - plain["score"]).round(6)
    assert gain[["TLT", "IEF", "LQD"]].tolist() == [0.03, 0.024, 0.03]
    assert (gain.drop(["TLT", "IEF", "LQD"]) == 0).all()
    assert tilted.loc["IEF", "carry"] == pytest.approx(0.012) and pd.isna(tilted.loc["SPY", "carry"])
    assert "carry" in strategies.make("etf-rotation", {"carry": "2"}).display_columns


def test_curve_filter_holds_tbills_for_stock_funds_while_the_curve_is_inverted(tmp_path):
    data = late_tbill_fund(tmp_path, inverted_from=280)
    strategy = strategies.make("etf-rotation", {"curve_filter": "true", "top_n": "12",
                                                "cash_filter": "false"})
    before, after = data.calendar[270], data.calendar[300]
    tables = strategy.rank(data, [before, after])
    assert not tables[before]["stand_aside"].any()
    aside = tables[after]["stand_aside"]
    assert set(aside[aside].index) == {"SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ"}
    weights = strategy.select(tables[after], pd.Index([]))
    assert weights["BIL"] == pytest.approx(6 / 12)
    assert set(weights.index) == {"BIL", "TLT", "IEF", "LQD", "HYG", "GLD", "DBC"}
    assert "BIL" not in strategy.select(tables[before], pd.Index([]))
    # With the filter off the same day holds every fund.
    off = strategies.make("etf-rotation", {"top_n": "12", "cash_filter": "false"})
    assert "BIL" not in off.select(off.rank(data, [after])[after], pd.Index([]))


def test_rates_settings_need_the_rates_table(tmp_path):
    data = build_lake(tmp_path / "lake")
    for setting in ({"carry": "1"}, {"curve_filter": "true"}):
        with pytest.raises(ValueError, match="cg rates --update"):
            strategies.make("etf-rotation", setting).rank(data, [data.calendar[300]])
    # The plain rotation never asks for them.
    assert strategies.make("etf-rotation").rank(data, [data.calendar[300]])


def test_the_rates_sweep_grid_is_valid():
    variants, skipped = sweep.expand("etf-rotation", sweep.grid_for("etf-rotation", "rates"))
    assert len(variants) == 72 and not skipped
    assert sweep.grid_for("stock-factors", "rates") is None
    assert np.isfinite(CASH_FEE)
