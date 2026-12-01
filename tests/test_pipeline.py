from datetime import date
from pathlib import Path

import duckdb
import pytest

from crispyguide import store, validate
from crispyguide.mirror import mirror
from crispyguide.sharadar import parse_schema

STOCKS_DDL = """
CREATE TABLE IF NOT EXISTS stocks (
  ticker text NOT NULL,
  date date NOT NULL,
  close double precision,
  volume bigint,
  PRIMARY KEY (ticker, date)
);
CREATE INDEX IF NOT EXISTS stocks_date_idx ON public.stocks USING btree (date);
"""

TICKERS_DDL = """
CREATE TABLE IF NOT EXISTS tickers (
  "table" text NOT NULL,
  ticker text NOT NULL,
  isdelisted text,
  PRIMARY KEY ("table", ticker)
);
"""


def load(tmp_path, ddl, name, csv_text):
    schema = parse_schema(name, ddl)
    csv_path = tmp_path / f"{name}.csv"
    csv_path.write_text(csv_text, encoding="utf-8")
    rows = store.csv_to_parquet(csv_path, schema, tmp_path / "lake")
    store.record_table(tmp_path / "lake", schema, rows=rows, version="v1", source="test")
    return rows


def test_parse_schema_handles_quoted_names_and_keys():
    schema = parse_schema("tickers", TICKERS_DDL)
    assert schema.columns == {"table": "VARCHAR", "ticker": "VARCHAR", "isdelisted": "VARCHAR"}
    assert schema.primary_key == ("table", "ticker")


def test_csv_load_keeps_awkward_tickers_and_types(tmp_path):
    today = date.today().isoformat()
    rows = load(
        tmp_path,
        STOCKS_DDL,
        "stocks",
        f"ticker,date,close,volume,extra\nTRUE,{today},10.5,1.0E3,x\nNA,{today},2,5,y\n",
    )
    assert rows == 2
    con = store.connect(tmp_path / "lake")
    got = con.execute("SELECT ticker, volume, extra FROM stocks ORDER BY ticker").fetchall()
    assert got == [("NA", 5, "y"), ("TRUE", 1000, "x")]
    types = con.execute("SELECT typeof(volume), typeof(date) FROM stocks LIMIT 1").fetchone()
    assert types == ("BIGINT", "DATE")


def test_validation_flags_duplicates_and_stale_prices(tmp_path):
    load(
        tmp_path,
        STOCKS_DDL,
        "stocks",
        "ticker,date,close,volume\nA,2020-01-02,1,1\nA,2020-01-02,1,1\nB,2020-01-02,-1,1\n",
    )
    load(tmp_path, TICKERS_DDL, "tickers", "table,ticker,isdelisted\nstocks,A,N\n")
    results = {c.name: c for c in validate.run(tmp_path / "lake")}
    assert not results["stocks: unique primary key"].ok
    assert not results["stocks: fresh"].ok
    assert not results["stocks: positive closes"].ok
    assert not results["tickers: delisted companies present"].ok
    assert not results["stocks: tickers have metadata"].ok
    assert results["tickers: unique primary key"].ok


def test_sandbox_blocks_files_outside_the_lake(tmp_path):
    load(tmp_path, TICKERS_DDL, "tickers", "table,ticker,isdelisted\nstocks,A,Y\n")
    secret = tmp_path / "secret.csv"
    secret.write_text("a\n1\n")
    con = store.connect(tmp_path / "lake", sandbox=True)
    assert con.execute("SELECT count(*) FROM tickers").fetchone()[0] == 1
    with pytest.raises(duckdb.Error):
        con.execute(f"SELECT * FROM read_csv('{secret.as_posix()}')").fetchall()
    with pytest.raises(duckdb.Error):
        con.execute(f"COPY tickers TO '{(tmp_path / 'out.csv').as_posix()}'")


def test_mirror_rejects_path_traversal(tmp_path, monkeypatch):
    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"tables": {"x": {"file": "../evil.parquet", "size": 1, "version": "v"}}}

    monkeypatch.setattr("crispyguide.mirror.requests.get", lambda *a, **k: Resp())
    with pytest.raises(ValueError):
        mirror("http://server", tmp_path / "lake")


def test_mirror_waits_for_a_lake_server_that_is_starting(monkeypatch):
    import requests

    from crispyguide import mirror as mirror_module

    calls, slept = [], []

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"tables": {}}

    def get(*args, **kwargs):
        calls.append(1)
        if len(calls) < 3:
            raise requests.ConnectTimeout("still starting")
        return Resp()

    monkeypatch.setattr(mirror_module.requests, "get", get)
    assert mirror_module._manifest("http://server", sleep=slept.append) == {"tables": {}}
    assert len(calls) == 3 and slept == [10, 10]

    def down(*args, **kwargs):
        raise requests.ConnectTimeout("not there")

    monkeypatch.setattr(mirror_module.requests, "get", down)
    slept.clear()
    with pytest.raises(requests.ConnectionError):  # gives up after the wait
        mirror_module._manifest("http://server", wait=20, sleep=slept.append)
    assert slept == [10, 10]


def test_nas_is_used_only_when_it_is_really_mounted(tmp_path, monkeypatch):
    import os

    from crispyguide import config

    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    monkeypatch.setenv("CG_NAS_DIR", str(tmp_path / "nas"))
    settings = config.load()
    (tmp_path / "nas").mkdir()
    # An ordinary folder at the mount point isn't the share: nothing is written there.
    assert settings.nas() is None
    assert config.nas_status(settings) == (False, f"not mounted at {tmp_path / 'nas'}")

    monkeypatch.setattr(os.path, "ismount", lambda p: str(p) == str(tmp_path / "nas"))
    assert settings.nas() == tmp_path / "nas"
    usable, text = config.nas_status(settings)
    assert usable and "TB free" in text
    monkeypatch.delenv("CG_NAS_DIR")
    assert config.load().nas_dir == Path.home() / "nas"
