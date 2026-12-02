from datetime import date, timedelta

import pandas as pd
import pytest
import requests
from synthetic import DATES, build_lake, synthetic_tables

from crispyguide import config, finra, fred, french, ingest, rates, store, validate

KEY = "abcdef0123456789abcdef0123456789"
OPEN = "9999-12-31"


def settings_for(tmp_path, key=KEY):
    return config.Settings(api_key=None, years="5", data_dir=tmp_path,
                           notebook_dir=tmp_path / "nb", tables=(), fred_key=key)


def daily(days=150, end=None, gap=()):
    """A market series as FRED returns it: a value a day, "." where there is none."""
    end = pd.Timestamp(end or date.today() - timedelta(days=1))
    dates = pd.bdate_range(end=end, periods=days)
    return [{"realtime_start": "2026-12-01", "realtime_end": "2026-12-01",
             "date": f"{d:%Y-%m-%d}", "value": "." if k in gap else f"{20 + k / 100:.2f}"}
            for k, d in enumerate(dates)]


def monthly(months=120, start="2015-01-01", delay=35):
    """A release with one revision: each month's figure comes out `delay` days after
    the month begins and is revised a month later."""
    rows = []
    for k, month in enumerate(pd.date_range(start, periods=months, freq="MS")):
        out = month + pd.Timedelta(days=delay)
        revised = out + pd.Timedelta(days=28)
        rows.append({"realtime_start": f"{out:%Y-%m-%d}",
                     "realtime_end": f"{revised - pd.Timedelta(days=1):%Y-%m-%d}",
                     "date": f"{month:%Y-%m-%d}", "value": f"{100 + k}"})
        rows.append({"realtime_start": f"{revised:%Y-%m-%d}", "realtime_end": OPEN,
                     "date": f"{month:%Y-%m-%d}", "value": f"{100 + k + 0.5}"})
    return rows


class Service:
    """Stands in for FRED: answers each series, in pages if asked to."""

    def __init__(self, page=None):
        self.asked, self.broken, self.page, self.override = [], set(), page, {}

    def get(self, url, params=None, timeout=None):
        assert url == fred.API and params["api_key"] == KEY
        series = params["series_id"]
        self.asked.append({k: v for k, v in params.items() if k != "api_key"})
        if series in self.broken:
            return self._answer(400, {"error_code": 400, "error_message":
                                      f"Bad Request. The series is unwell (api_key={KEY})."})
        versions = "realtime_start" in params
        assert versions == fred.BY_ID[series].revised
        rows = self.override.get(series) or (monthly() if versions else daily())
        offset = int(params.get("offset", 0))
        size = self.page or len(rows)
        return self._answer(200, {"count": len(rows), "offset": offset,
                                  "observations": rows[offset : offset + size]})

    @staticmethod
    def _answer(status, body):
        return type("Response", (), {"status_code": status, "json": lambda self: body})()


def test_market_series_are_known_the_next_business_day():
    rows = fred.market_rows(fred.BY_ID["VIXCLS"], [
        {"date": "2024-03-14", "value": "14.40"}, {"date": "2024-03-15", "value": "14.41"},
        {"date": "2024-03-18", "value": "."}, {"date": "2024-03-19", "value": "13.82"}])
    assert rows["date"].dt.strftime("%m-%d").tolist() == ["03-14", "03-15", "03-19"]
    # Friday's close is in hand on Monday.
    assert rows["known_from"].dt.strftime("%m-%d").tolist() == ["03-15", "03-18", "03-20"]
    assert rows["known_until"].isna().all() and rows["date_estimated"].all()
    assert rows["value"].tolist() == [14.40, 14.41, 13.82]
    assert list(rows.columns) == fred.COLUMNS


def test_every_version_of_a_release_is_kept_with_the_dates_it_stood():
    rows = fred.release_rows(fred.BY_ID["PAYEMS"], [
        {"realtime_start": "2015-02-06", "realtime_end": "2015-03-05", "date": "2015-01-01",
         "value": "140849"},
        {"realtime_start": "2015-03-06", "realtime_end": OPEN, "date": "2015-01-01",
         "value": "140831"},
        {"realtime_start": "2015-03-06", "realtime_end": OPEN, "date": "2015-02-01",
         "value": "141126"},
        {"realtime_start": "2015-04-03", "realtime_end": OPEN, "date": "2015-03-01",
         "value": "."},
    ])
    assert len(rows) == 3 and not rows["date_estimated"].any()
    first, revised, february = rows.to_dict("records")
    assert (first["value"], f"{first['known_until']:%Y-%m-%d}") == (140849, "2015-03-05")
    assert revised["value"] == 140831 and pd.isna(revised["known_until"])
    assert f"{february['known_from']:%Y-%m-%d}" == "2015-03-06"


def test_figures_older_than_freds_record_get_the_usual_delay():
    # FRED began keeping versions of this weekly release on 2009-05-28, so every
    # earlier week shows that day as its first publication.
    weeks = pd.date_range("2009-01-03", "2009-08-29", freq="W-SAT")
    rows = []
    for week in weeks:
        out = max(week + pd.Timedelta(days=5), pd.Timestamp("2009-05-28"))
        rows.append({"realtime_start": f"{out:%Y-%m-%d}", "realtime_end": OPEN,
                     "date": f"{week:%Y-%m-%d}", "value": "600000"})
    # One week came out seven weeks late (a government shutdown): that is on record.
    rows[-3]["realtime_start"] = "2009-10-01"
    table = fred.release_rows(fred.BY_ID["ICSA"], rows).set_index("date")
    waited = (table["known_from"] - table.index).dt.days
    assert waited["2009-01-03"] == 5 and table.loc["2009-01-03", "date_estimated"]
    assert table.loc[:"2009-05-09", "date_estimated"].all() and (waited[:"2009-05-09"] == 5).all()
    # The weeks just before the record began waited no more than usual: left as recorded.
    assert not table.loc["2009-05-16":, "date_estimated"].any()
    assert waited["2009-05-23"] == 5 and waited["2009-08-15"] == 47


def test_the_key_is_sent_but_never_repeated(tmp_path):
    class Down:
        def get(self, url, params=None, timeout=None):
            raise requests.ConnectionError(f"failed: {url}?api_key={params['api_key']}")

    with pytest.raises(fred.FredError) as failure:
        fred.Fred(KEY, Down(), pause=0).observations("VIXCLS")
    assert KEY not in str(failure.value) and "ConnectionError" in str(failure.value)
    assert failure.value.__cause__ is None and failure.value.__suppress_context__

    service = Service()
    service.broken.add("VIXCLS")
    with pytest.raises(fred.FredError) as failure:
        fred.Fred(KEY, service, pause=0).observations("VIXCLS")
    assert KEY not in str(failure.value) and "unwell" in str(failure.value)
    assert KEY not in repr(settings_for(tmp_path))


def test_long_answers_are_read_page_by_page():
    service = Service(page=100)
    rows = fred.Fred(KEY, service, pause=0).observations("UNRATE", versions=True)
    assert len(rows) == 240 and [a["offset"] for a in service.asked] == [0, 100, 200]
    assert service.asked[0]["realtime_start"] == "1776-07-04"


def test_refresh_loads_every_series_and_keeps_what_it_has_when_one_fails(tmp_path):
    settings, service = settings_for(tmp_path), Service()
    assert fred.refresh(settings, service, pause=0) is True
    with store.connect(settings.lake) as con:
        counts = dict(con.execute("SELECT series, count(*) FROM macro GROUP BY 1").fetchall())
        kinds = con.execute("SELECT typeof(date), typeof(known_until), typeof(date_estimated), "
                            "count(*) FILTER (WHERE known_until IS NULL) FROM macro "
                            "GROUP BY 1, 2, 3").fetchall()
    assert set(counts) == set(fred.BY_ID) and counts["VIXCLS"] == 150 and counts["UNRATE"] == 240
    assert kinds == [("DATE", "DATE", "BOOLEAN", 6 * 150 + 6 * 120)]
    assert store.read_manifest(settings.lake)["tables"]["macro"]["primary_key"] == [
        "series", "date", "known_from"]
    checks = {c.name: c for c in validate.run(settings.lake)}
    assert checks["macro: fresh"].ok and checks["macro: one value at a time"].ok
    assert checks["macro: unique primary key"].ok
    version = store.read_manifest(settings.lake)["tables"]["macro"]["version"]

    # The same answers again: nothing is rewritten.
    assert fred.refresh(settings, service, pause=0) is False

    # One series fails and another comes back short: both keep their rows, the rest
    # are updated, and the failure is reported without the key.
    service.broken.add("VIXCLS")
    service.override["DFF"] = daily(days=120, end=date.today() - timedelta(days=30))
    service.override["BAA10Y"] = daily(days=151)
    with pytest.raises(fred.FredError, match="VIXCLS, DFF") as failure:
        fred.refresh(settings, service, pause=0)
    assert KEY not in str(failure.value)
    table = fred.held(settings.lake)
    sizes = table.groupby("series").size()
    assert (sizes["VIXCLS"], sizes["DFF"], sizes["BAA10Y"]) == (150, 150, 151)
    assert store.read_manifest(settings.lake)["tables"]["macro"]["version"] != version

    summary = fred.summary(settings.lake).set_index("series")
    assert summary.loc["UNRATE", "latest"] == 219.5  # the revised figure stands today
    assert summary.loc["UNRATE", "a year before"] == 207.5
    assert str(summary.loc["UNRATE", "for"]) == "2024-12-01"

    with pytest.raises(fred.FredError, match="FRED_API_KEY is not set"):
        fred.refresh(settings_for(tmp_path, key=None), service)


def test_the_daily_update_uses_fred_only_when_there_is_a_key(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(ingest, "_client", lambda settings: None)
    monkeypatch.setattr(rates, "refresh", lambda settings: called.append("rates"))
    monkeypatch.setattr(french, "refresh", lambda settings: None)
    monkeypatch.setattr(finra, "refresh", lambda settings: None)
    monkeypatch.setattr(fred, "refresh", lambda settings: called.append("fred"))
    assert ingest.refresh_all(settings_for(tmp_path, key=None)) == []
    assert called == ["rates"]
    assert ingest.refresh_all(settings_for(tmp_path)) == []
    assert called == ["rates", "rates", "fred"]

    def fails(settings):
        raise fred.FredError("couldn't refresh VIXCLS")

    monkeypatch.setattr(fred, "refresh", fails)
    assert ingest.refresh_all(settings_for(tmp_path)) == ["macro"]


# ---------------------------------------------------------------- what research sees


def macro_lake(tmp_path):
    """A lake with one release (three months, the first revised twice) and one
    market series."""
    def row(series, day, value, known_from, known_until=None, estimated=False):
        return {"series": series, "date": DATES[day], "value": value,
                "known_from": DATES[known_from],
                "known_until": None if known_until is None else DATES[known_until],
                "date_estimated": estimated}

    tables = synthetic_tables()
    tables["macro"] = pd.DataFrame([
        row("UNRATE", 0, 5.0, 25, 44), row("UNRATE", 0, 5.2, 45, 99), row("UNRATE", 0, 5.1, 100),
        row("UNRATE", 21, 5.4, 45, 66), row("UNRATE", 21, 5.5, 67),
        row("UNRATE", 42, 5.8, 67),
        *[row("VIXCLS", k, 20.0 + k, k + 1, estimated=True) for k in range(0, 60)],
    ])
    return build_lake(tmp_path / "lake", tables)


def test_a_series_reads_as_it_stood_on_any_day(tmp_path):
    data = macro_lake(tmp_path)
    assert data.macro_asof("UNRATE", DATES[24]).empty  # nothing published yet
    assert data.macro_asof("UNRATE", DATES[30]).to_dict() == {DATES[0]: 5.0}
    # The day the second month comes out, the first is revised with it.
    assert data.macro_asof("UNRATE", DATES[45]).to_dict() == {DATES[0]: 5.2, DATES[21]: 5.4}
    assert data.macro_asof("UNRATE", DATES[44]).to_dict() == {DATES[0]: 5.0}
    assert data.macro_asof("UNRATE", DATES[-1]).tolist() == [5.1, 5.5, 5.8]
    with pytest.raises(ValueError, match="no series"):
        data.macro_asof("NOPE", DATES[50])
    with pytest.raises(ValueError, match="cg macro --update"):
        build_lake(tmp_path / "plain").macro("UNRATE")


def test_the_headline_figure_is_the_newest_period_as_last_published(tmp_path):
    data = macro_lake(tmp_path)
    headline = data.macro("UNRATE", max_age_days=10_000)
    assert headline.index.equals(data.calendar)
    assert headline.iloc[:25].isna().all()
    assert headline.iloc[[25, 44, 45, 66, 67]].tolist() == [5.0, 5.0, 5.4, 5.4, 5.8]
    # Day 100 revises the first month, which is no longer the newest: no change.
    assert headline.iloc[100] == 5.8 and headline.iloc[-1] == 5.8
    # A series with nothing new for a long time stops counting.
    assert data.macro("UNRATE").iloc[150:].isna().all() and data.macro("UNRATE").iloc[125] == 5.8
    vix = data.macro("VIXCLS")
    assert pd.isna(vix.iloc[0]) and vix.iloc[1] == 20.0 and vix.iloc[60] == 79.0


def test_the_command_line_shows_each_series(tmp_path, monkeypatch, capsys):
    from crispyguide import cli

    settings = settings_for(tmp_path)
    fred.refresh(settings, Service(), pause=0)
    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    assert cli.main(["macro"]) == 0
    out = capsys.readouterr().out
    assert "UNRATE" in out and "219.50" in out and "a year before 207.50" in out
    assert "not endorsed or certified" in out
    assert cli.main(["macro", "--update"]) == 1  # no key: says so, and changes nothing
