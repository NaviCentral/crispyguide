"""The annual reports kept on the NAS, and the measurements made from them.

    <filings dir>/raw/<cik>/<accession>.gz    each report as downloaded, compressed
    <filings dir>/parts/<cik>/<accession>.json.gz    its risk and discussion sections
    <filings dir>/index.parquet               one row per report held
    <data dir>/filings/changes.parquet        each report against the year before

The raw reports and their sections are bulk data and live on the NAS; the small
table of measurements is copied to the data directory, so everything that uses it
works with the NAS switched off.

Fetching resumes: a report already on disk is never downloaded again.
"""

from __future__ import annotations

import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from ..research.data import Dataset
from . import changes as measures
from . import text as texts
from .edgar import ANNUAL, Edgar

PILOT_SINCE = "2010-01-01"  # companies in the S&P 500 at any time from here on
REPORTS_SINCE = "2009-01-01"  # their annual reports from here: 2010's needs 2009's to compare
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
          limit: int | None = None, progress=None) -> dict:
    """Download every annual report since `since` for the companies in `universe`
    that isn't on disk yet. `limit` stops after that many companies (to try it out)."""
    root.mkdir(parents=True, exist_ok=True)
    rows = index(root)
    have = set(rows["accession"])
    done_file = root / "companies.json"
    listed = json.loads(done_file.read_text()) if done_file.exists() else {}
    new, size, failed = [], 0, []
    todo = universe if limit is None else universe.head(limit)
    for n, company in enumerate(todo.itertuples(), start=1):
        try:
            filings = edgar.filings(company.cik, ANNUAL, since)
        except Exception as exc:  # one company's trouble shouldn't stop the rest
            failed.append(f"{company.ticker}: {exc}")
            continue
        for f in filings:
            if f.accession in have:
                continue
            path = raw_path(root, f.cik, f.accession)
            if not path.exists():
                try:
                    body = edgar.document(f)
                except Exception as exc:
                    failed.append(f"{company.ticker} {f.accession}: {exc}")
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                with gzip.open(tmp, "wb", compresslevel=6) as out:
                    out.write(body)
                os.replace(tmp, path)
            have.add(f.accession)
            size += path.stat().st_size
            new.append({"ticker": company.ticker, "cik": f.cik, "accession": f.accession,
                        "form": f.form, "filed": f.filed, "period": f.period,
                        "document": f.document, "bytes": path.stat().st_size})
        listed[str(company.cik)] = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
        if n % 25 == 0 or n == len(todo):  # keep what's done if it is interrupted
            if new:
                rows = pd.concat([rows, pd.DataFrame(new)], ignore_index=True)
                new = []
                _save_index(root, rows)
            done_file.write_text(json.dumps(listed))
            if progress:
                progress(n, len(todo), len(rows), size)
    return {"companies": len(todo), "reports": len(rows), "new_bytes": size, "failed": failed}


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
    return table


def changes(data_dir: Path) -> pd.DataFrame:
    file = data_dir / "filings" / "changes.parquet"
    if not file.exists():
        raise ValueError("no filings have been measured yet: run `cg filings fetch`, then "
                         "`cg filings measure`")
    return pd.read_parquet(file)
