"""The annual reports kept on the NAS, and the measurements made from them.

    <filings dir>/raw/<cik>/<accession>.gz    each report as downloaded, compressed
    <filings dir>/parts/<cik>/<accession>.json.gz    its risk and discussion sections
    <filings dir>/index.parquet               one row per report held
    <data dir>/filings/changes.parquet        each report against the year before
    <lake>/filing_changes.parquet             the same, as a table in the lake

The raw reports and their sections are bulk data and live on the NAS; the small
table of measurements is copied to the data directory, so everything that uses it
works with the NAS switched off, and published in the lake, where the models, SQL
and the assistant read it and from where workers mirror it.

Fetching resumes: a report already on disk is never downloaded again.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from .. import store
from ..research.data import STOCK_CATEGORIES, Dataset
from ..sharadar import TableSchema
from . import changes as measures
from . import text as texts
from .edgar import ANNUAL, Edgar, EdgarError

PILOT_SINCE = "2010-01-01"  # companies in the S&P 500 at any time from here on
REPORTS_SINCE = "2009-01-01"  # their annual reports from here: 2010's needs 2009's to compare
# The full corpus starts earlier. Annual reports have had a risk-factors section
# since those for 2005, filed in 2006, so the first year-on-year comparison is 2007.
FULL_SINCE = "2006-01-01"
FULL_MIN_MCAP = 300.0  # USD millions: the floor of the universe the models rank
RELIST_DAYS = 5  # a company fetched in full this recently isn't asked about again
MAX_FAILURES_IN_A_ROW = 10  # then the SEC is refusing us or down: stop, don't hammer it
INDEX_COLUMNS = ["ticker", "cik", "accession", "form", "filed", "period", "document", "bytes"]


def folder(settings) -> Path:
    """Where the reports live: CG_FILINGS_DIR, or filings/ on the NAS."""
    if settings.filings_dir is not None:
        return settings.filings_dir
    nas = settings.nas()
    if nas is None:
        raise ValueError(f"the NAS isn't mounted at {settings.nas_dir}, and that is where the "
                         "filings are kept; mount it, or set CG_FILINGS_DIR")
    return nas / "filings"


def pilot_universe(data: Dataset, since: str = PILOT_SINCE) -> pd.DataFrame:
    """Companies in the S&P 500 at any time since `since`, delisted ones included,
    with the SEC's number for each (from the link Sharadar keeps): ticker, cik, name."""
    found = data.query(
        """
        WITH members AS (SELECT DISTINCT ticker FROM sp500
                         WHERE action IN ('current', 'historical') AND date >= $since)
        SELECT t.ticker, CAST(regexp_extract(t.secfilings, 'CIK=(\\d+)', 1) AS BIGINT) AS cik,
               t.name
        FROM members JOIN tickers t ON t.ticker = members.ticker AND t."table" = 'stocks'
        WHERE regexp_matches(t.secfilings, 'CIK=\\d+')
        ORDER BY t.ticker
        """, {"since": pd.Timestamp(since).date()})
    return found.drop_duplicates("cik")


def full_universe(data: Dataset, since: str = FULL_SINCE,
                  min_mcap: float = FULL_MIN_MCAP) -> pd.DataFrame:
    """Every company the models could have ranked: ordinary US shares worth at least
    `min_mcap` (USD millions) on some day since `since`, delisted ones included, with
    the SEC's number for each: ticker, cik, name."""
    found = data.query(
        """
        WITH big AS (SELECT DISTINCT ticker FROM daily
                     WHERE marketcap >= $floor AND date >= $since)
        SELECT t.ticker, CAST(regexp_extract(t.secfilings, 'CIK=(\\d+)', 1) AS BIGINT) AS cik,
               t.name
        FROM big JOIN tickers t ON t.ticker = big.ticker AND t."table" = 'stocks'
        WHERE list_contains($categories, t.category) AND coalesce(t.exchange, '') <> 'OTC'
          AND regexp_matches(t.secfilings, 'CIK=\\d+')
        ORDER BY t.ticker
        """, {"floor": float(min_mcap), "since": pd.Timestamp(since).date(),
              "categories": list(STOCK_CATEGORIES)})
    return found.drop_duplicates("cik")


def index(root: Path) -> pd.DataFrame:
    file = root / "index.parquet"
    return pd.read_parquet(file) if file.exists() else pd.DataFrame(columns=INDEX_COLUMNS)


def _save_index(root: Path, rows: pd.DataFrame) -> None:
    tmp = root / "index.parquet.tmp"
    rows.to_parquet(tmp, index=False)
    os.replace(tmp, root / "index.parquet")


def raw_path(root: Path, cik: int, accession: str) -> Path:
    return root / "raw" / f"{int(cik):010d}" / f"{accession}.gz"


def fetch(root: Path, universe: pd.DataFrame, edgar: Edgar, since: str = REPORTS_SINCE,
          limit: int | None = None, progress=None, relist_days: int = RELIST_DAYS,
          max_failures: int = MAX_FAILURES_IN_A_ROW) -> dict:
    """Download every annual report since `since` for the companies in `universe`
    that isn't on disk yet. `limit` stops after that many companies (to try it out).

    A company whose reports were all fetched in the past `relist_days`, from a
    start date at least as early as this one, isn't asked about again, so a run
    that was interrupted picks up where it stopped. If the
    SEC fails `max_failures` requests running, the run stops instead of
    asking thousands more times: what it has is kept."""
    root.mkdir(parents=True, exist_ok=True)
    rows = index(root)
    have = set(rows["accession"])
    done_file = root / "companies.json"
    listed = json.loads(done_file.read_text()) if done_file.exists() else {}
    state = {"rows": rows, "new": [], "size": 0}
    failed, in_a_row = [], 0
    todo = universe if limit is None else universe.head(limit)
    started = pd.Timestamp.now(tz="UTC")

    def save():  # keep what's done if it is interrupted
        if state["new"]:
            state["rows"] = pd.concat([state["rows"], pd.DataFrame(state["new"])],
                                      ignore_index=True)
            state["new"] = []
            _save_index(root, state["rows"])
        done_file.write_text(json.dumps(listed))

    def trouble(what: str) -> None:
        nonlocal in_a_row
        failed.append(what)
        in_a_row += 1
        if in_a_row >= max_failures:
            save()
            raise EdgarError(f"stopped after {in_a_row} requests in a row failed, the last: "
                             f"{what[:200]}. What was fetched is kept; run it again later.")

    for n, company in enumerate(todo.itertuples(), start=1):
        when, covered = _listing(listed.get(str(company.cik)))
        fresh = (when is not None and (started - when).days < relist_days
                 and covered <= since)
        if not fresh:
            try:
                filings = edgar.filings(company.cik, ANNUAL, since)
            except Exception as exc:  # one company's trouble shouldn't stop the rest
                trouble(f"{company.ticker}: {exc}")
                filings = None
            complete = filings is not None
            for f in filings or []:
                if f.accession in have:
                    continue
                path = raw_path(root, f.cik, f.accession)
                if not path.exists():
                    try:
                        body = edgar.document(f)
                    except Exception as exc:
                        trouble(f"{company.ticker} {f.accession}: {exc}")
                        complete = False
                        continue
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(".tmp")
                    with gzip.open(tmp, "wb", compresslevel=6) as out:
                        out.write(body)
                    os.replace(tmp, path)
                in_a_row = 0
                have.add(f.accession)
                state["size"] += path.stat().st_size
                state["new"].append(
                    {"ticker": company.ticker, "cik": f.cik, "accession": f.accession,
                     "form": f.form, "filed": f.filed, "period": f.period,
                     "document": f.document, "bytes": path.stat().st_size})
            if complete:
                in_a_row = 0
                listed[str(company.cik)] = {
                    "at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
                    "since": since}
        if n % 25 == 0 or n == len(todo):
            save()
            if progress:
                progress(n, len(todo), len(state["rows"]), state["size"])
    return {"companies": len(todo), "reports": len(state["rows"]), "new_bytes": state["size"],
            "failed": failed}


def _listing(entry) -> tuple[pd.Timestamp | None, str]:
    """When a company's reports were last fetched in full, and from what start date.
    Runs before the start date was recorded all began at REPORTS_SINCE."""
    if entry is None:
        return None, ""
    if isinstance(entry, str):
        return pd.Timestamp(entry), REPORTS_SINCE
    return pd.Timestamp(entry["at"]), entry.get("since", REPORTS_SINCE)


def _parts_path(root: Path, cik: int, accession: str) -> Path:
    return root / "parts" / f"{int(cik):010d}" / f"{accession}.json.gz"


def parts(root: Path, cik: int, accession: str) -> dict:
    """A report's text broken into what gets compared: its word count and its risk
    and discussion sections. Parsed once and kept beside the raw report."""
    cached = _parts_path(root, cik, accession)
    if cached.exists():
        with gzip.open(cached, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    with gzip.open(raw_path(root, cik, accession), "rb") as fh:
        text = texts.to_text(fh.read())
    found = {"words": dict(texts.words(text)), **texts.sections(text)}
    cached.parent.mkdir(parents=True, exist_ok=True)
    tmp = cached.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(found, fh)
    os.replace(tmp, cached)
    return found


def _measure_company(job) -> list[dict]:
    """Every report of one company against its previous year's."""
    from collections import Counter

    root, reports = Path(job[0]), job[1]
    out, before, before_period = [], None, None
    for r in reports:  # oldest first
        try:
            p = parts(root, r["cik"], r["accession"])
        except Exception as exc:
            out.append({**r, "error": f"{type(exc).__name__}: {exc}"})
            before = None
            continue
        now = {"all": Counter(p["words"]), "risk": texts.words(p["risk"]),
               "mdna": texts.words(p["mdna"])}
        row = {**r, "words": sum(now["all"].values()), "risk_words": sum(now["risk"].values()),
               "mdna_words": sum(now["mdna"].values()), "error": None}
        period = pd.Timestamp(r["period"] or r["filed"])
        if before is not None and \
                measures.MIN_GAP_DAYS <= (period - before_period).days <= measures.MAX_GAP_DAYS:
            row.update(measures.compare(now, before))
        out.append(row)
        before, before_period = now, period
    return out


def measure(root: Path, data_dir: Path, workers: int | None = None, progress=None) -> pd.DataFrame:
    """Compare every report held with the same company's previous one, and save the
    result as <data dir>/filings/changes.parquet."""
    rows = index(root).sort_values(["cik", "period", "filed"])
    jobs = [(str(root), group.to_dict("records")) for _, group in rows.groupby("cik")]
    workers = workers if workers is not None else max(1, min((os.cpu_count() or 2) - 2, 12))
    results, done = [], 0
    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            results.extend(_measure_company(job))
            done += 1
            if progress:
                progress(done, len(jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for got in pool.map(_measure_company, jobs, chunksize=4):
                results.extend(got)
                done += 1
                if progress and done % 20 == 0:
                    progress(done, len(jobs))
    table = pd.DataFrame(results)
    for column in ("words", "risk_words", "mdna_words", *measures.MEASURES):
        if column not in table:
            table[column] = float("nan")
    table["filed"] = pd.to_datetime(table["filed"])
    semantic = root / "semantic.parquet"  # the GPU worker's measures, if it has run
    if semantic.exists():
        table = table.merge(pd.read_parquet(semantic)[["accession", *measures.SEMANTIC]],
                            on="accession", how="left")
    out = data_dir / "filings"
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "changes.parquet.tmp"
    table.to_parquet(tmp, index=False)
    os.replace(tmp, out / "changes.parquet")
    publish(data_dir / "lake", table)
    return table


LAKE_TABLE = "filing_changes"
LAKE_COLUMNS = {
    "ticker": "VARCHAR", "cik": "BIGINT", "accession": "VARCHAR", "form": "VARCHAR",
    "filed": "DATE", "period": "VARCHAR", "words": "DOUBLE", "risk_words": "DOUBLE",
    "mdna_words": "DOUBLE",
    **{name: "DOUBLE" for name in (*measures.MEASURES, *measures.SEMANTIC)},
}


def publish(lake: Path, table: pd.DataFrame) -> bool:
    """Put the measurements in the lake as the filing_changes table: one row per
    report that could be read. Does nothing where there is no lake. Returns whether
    the table changed."""
    if not (lake / store.MANIFEST).exists():
        return False
    out = table[table["error"].isna()] if "error" in table else table
    out = out.reindex(columns=list(LAKE_COLUMNS)).sort_values(["ticker", "filed", "accession"])
    numeric = [c for c, kind in LAKE_COLUMNS.items() if kind == "DOUBLE"]
    out[numeric] = out[numeric].astype(float)
    out["cik"] = out["cik"].astype("int64")
    out["filed"] = pd.to_datetime(out["filed"]).dt.date  # DuckDB reads these as DATE
    out = out.reset_index(drop=True)
    digest = hashlib.sha256(
        pd.util.hash_pandas_object(out.astype({"filed": str}), index=False)
        .to_numpy().tobytes()).hexdigest()
    version = f"{out['filed'].max()}:{digest[:12]}" if len(out) else "empty"
    if store.read_manifest(lake)["tables"].get(LAKE_TABLE, {}).get("version") == version:
        return False
    tmp = lake / f"{LAKE_TABLE}.parquet.tmp"
    out.to_parquet(tmp, index=False, compression="zstd")
    store.replace_file(tmp, lake / f"{LAKE_TABLE}.parquet")
    store.record_table(lake, TableSchema(LAKE_TABLE, LAKE_COLUMNS, ("accession",)),
                       rows=len(out), version=version, source="edgar")
    return True


def changes(data_dir: Path) -> pd.DataFrame:
    file = data_dir / "filings" / "changes.parquet"
    if not file.exists():
        raise ValueError("no filings have been measured yet: run `cg filings fetch`, then "
                         "`cg filings measure`")
    return pd.read_parquet(file)
