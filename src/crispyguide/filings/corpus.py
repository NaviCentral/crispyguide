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
INDEX_COLUMNS = ["ticker", "cik", "accession", "form", "filed", "period", "document", "bytes",
                 "filer"]
RETRIES = (2, 10, 30)  # seconds to wait before reading from the NAS again
MAX_UNREADABLE = 0.01  # more of the reports than this unreadable: nothing is kept
OTHER_ANNUAL = ("20-F", "40-F", "10KSB", "10-KSB", "10KSB40")  # annual reports not read
MIN_EARLIER = 2  # annual reports that must match before another SEC number is the company's
WORD_EARLIER = 3  # this many when the names only share their first word
SURE_EARLIER = 4  # and this many when the names don't match at all
STOPPED_DAYS = 400  # a company this long off the market no longer owns a joint report
MATCHED = 0.8  # the share of dates, in the years it covers, that must match
SETTLED_DAYS = 10  # days after a quarter ends before the SEC's list of it is final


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
    the SEC's number for each: ticker, cik, name. A company the data vendor lists
    under several tickers (one from before a bankruptcy, one after) is listed once,
    under the one still trading, or failing that the one that traded last: KODK, not
    EKDKQ."""
    found = data.query(
        """
        WITH big AS (SELECT DISTINCT ticker FROM daily
                     WHERE marketcap >= $floor AND date >= $since),
             last AS (SELECT ticker, max(date) AS day FROM daily GROUP BY ticker)
        SELECT t.ticker, CAST(regexp_extract(t.secfilings, 'CIK=(\\d+)', 1) AS BIGINT) AS cik,
               t.name, CASE WHEN t.isdelisted = 'Y' THEN last.day END AS until
        FROM big JOIN tickers t ON t.ticker = big.ticker AND t."table" = 'stocks'
                 LEFT JOIN last ON last.ticker = big.ticker
        WHERE list_contains($categories, t.category) AND coalesce(t.exchange, '') <> 'OTC'
          AND regexp_matches(t.secfilings, 'CIK=\\d+')
        ORDER BY coalesce(t.isdelisted, 'N') = 'Y', last.day DESC NULLS LAST, t.ticker
        """, {"floor": float(min_mcap), "since": pd.Timestamp(since).date(),
              "categories": list(STOCK_CATEGORIES)})
    return found.drop_duplicates("cik").sort_values("ticker", ignore_index=True)


def index(root: Path) -> pd.DataFrame:
    """Every report held. `cik` is the company's SEC number today, under which the
    report is kept; `filer` the number it was filed under, which differs for a
    company that has since registered afresh (Alphabet's reports before 2016 were
    Google's)."""
    file = root / "index.parquet"
    held = pd.read_parquet(file) if file.exists() else pd.DataFrame(columns=INDEX_COLUMNS)
    if "filer" not in held:
        held["filer"] = held["cik"]
    held["filer"] = held["filer"].fillna(held["cik"]).astype("int64")
    return held


def patiently(read, waits=None):
    """Call `read`, trying again when the NAS doesn't answer. A file that isn't there
    is not waited for."""
    import time

    for wait in (*(RETRIES if waits is None else waits), None):
        try:
            return read()
        except FileNotFoundError:
            raise
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)


def _save_index(root: Path, rows: pd.DataFrame) -> None:
    tmp = root / "index.parquet.tmp"
    rows.to_parquet(tmp, index=False)
    os.replace(tmp, root / "index.parquet")


def retick(root: Path, universe: pd.DataFrame) -> int:
    """Give every report the ticker its company has in `universe`, so that one
    company's reports aren't split between tickers: those fetched before a company
    came out of bankruptcy, or under another share class, and those since. Reports
    of a company not in it keep theirs. Returns how many reports changed."""
    rows = index(root)
    now = rows["cik"].astype("int64").map(
        dict(zip(universe["cik"].astype("int64"), universe["ticker"])))
    change = now.notna() & (now != rows["ticker"])
    if change.any():
        rows.loc[change, "ticker"] = now[change]
        _save_index(root, rows)
    return int(change.sum())


def raw_path(root: Path, cik: int, accession: str) -> Path:
    return root / "raw" / f"{int(cik):010d}" / f"{accession}.gz"


def fetch(root: Path, universe: pd.DataFrame, edgar: Edgar, since: str = REPORTS_SINCE,
          limit: int | None = None, progress=None, relist_days: int = RELIST_DAYS,
          max_failures: int = MAX_FAILURES_IN_A_ROW, forms=ANNUAL) -> dict:
    """Download every annual report since `since` for the companies in `universe`
    that isn't on disk yet (or every report of the kinds in `forms`: the quarterly
    corpus is fetched the same way, into a folder of its own). `limit` stops after
    that many companies (to try it out).

    A company whose reports were all fetched in the past `relist_days`, from a
    start date at least as early as this one, isn't asked about again, so a run
    that was interrupted picks up where it stopped. If the
    SEC fails `max_failures` requests running, the run stops instead of
    asking thousands more times: what it has is kept."""
    root.mkdir(parents=True, exist_ok=True)
    rows = index(root)
    have = dict(zip(rows["accession"], rows["cik"].astype("int64")))
    until = ({int(c.cik): str(c.until)[:10] for c in universe.itertuples() if pd.notna(c.until)}
             if "until" in universe else {})

    def stopped(cik: int, filed: str) -> bool:
        """Whether a company had long left the market when a report was filed."""
        last = until.get(int(cik))
        return bool(last) and (pd.Timestamp(filed) - pd.Timestamp(last)).days > STOPPED_DAYS

    done_file = root / "companies.json"
    listed = json.loads(done_file.read_text()) if done_file.exists() else {}
    state = {"rows": rows, "new": [], "size": 0}
    failed, in_a_row = [], 0
    todo = universe if limit is None else universe.head(limit)
    started = pd.Timestamp.now(tz="UTC")

    def save():  # keep what's done if it is interrupted
        if state["new"] or state.get("moved"):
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
                filings = edgar.filings(company.cik, forms, since)
            except Exception as exc:  # one company's trouble shouldn't stop the rest
                trouble(f"{company.ticker}: {exc}")
                filings = None
            complete = filings is not None
            for f in filings or []:
                holder = have.get(f.accession)
                if holder is not None:
                    # Held already. But a report two companies filed jointly (Southern
                    # Company with the gas company it bought) goes to the one whose
                    # shares still trade, not to whichever was asked first.
                    if holder == f.cik or not stopped(holder, f.filed) \
                            or stopped(f.cik, f.filed):
                        continue
                    state["rows"] = state["rows"][state["rows"]["accession"] != f.accession]
                    state["moved"] = state.get("moved", 0) + 1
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
                have[f.accession] = f.cik
                state["size"] += path.stat().st_size
                state["new"].append(
                    {"ticker": company.ticker, "cik": f.cik, "accession": f.accession,
                     "form": f.form, "filed": f.filed, "period": f.period,
                     "document": f.document, "bytes": path.stat().st_size, "filer": f.cik})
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


# ------------------------------------------------- reports under an earlier number
#
# A company that reorganises (a new holding company, a merger of equals) registers
# with the SEC afresh, and its earlier reports stay under the old number. The data
# vendor lists only the number in use today. But the fundamentals record the day each
# annual report was filed, and the SEC publishes a list of every filing by day: a
# registrant that filed its annual report on those same days, year after year, is
# the company under its earlier number.


def forms(root: Path, edgar: Edgar, since: str = FULL_SINCE, today=None,
          progress=None) -> pd.DataFrame:
    """Every annual report filed with the SEC since `since`, by anyone: cik, name,
    form, filed, accession. The kinds that aren't read (OTHER_ANNUAL) are listed
    too, to know that a company filed one. Kept in <filings dir>/forms.parquet a
    quarter at a time; a quarter is asked for again only until it has ended and
    settled."""
    today = pd.Timestamp(today or pd.Timestamp.now().date())
    kinds = sorted({*ANNUAL, *OTHER_ANNUAL})
    file, state_file = root / "forms.parquet", root / "forms.json"
    columns = ["cik", "name", "form", "filed", "accession", "quarter"]
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    if not isinstance(state, dict) or state.get("forms") != kinds or not file.exists():
        state = {"forms": kinds, "final": []}  # a different list of kinds: start again
        held = pd.DataFrame(columns=columns)
    else:
        held = pd.read_parquet(file)
    final = set(state["final"])
    wanted = [str(p) for p in pd.period_range(pd.Timestamp(since), today, freq="Q")]
    todo = [q for q in wanted if q not in final]
    fresh = []
    for n, quarter in enumerate(todo, start=1):
        period = pd.Period(quarter, freq="Q")
        rows = edgar.quarter(period.year, period.quarter, kinds)
        fresh.append(pd.DataFrame(rows, columns=columns[:-1]).assign(quarter=quarter))
        if (today - period.end_time.normalize()).days > SETTLED_DAYS:
            final.add(quarter)
        if progress:
            progress(n, len(todo))
    if fresh:
        held = pd.concat([held[~held["quarter"].isin(todo)], *fresh], ignore_index=True)
        held["cik"] = held["cik"].astype("int64")
        root.mkdir(parents=True, exist_ok=True)
        tmp = root / "forms.parquet.tmp"
        held.to_parquet(tmp, index=False)
        os.replace(tmp, file)
        state_file.write_text(json.dumps({"forms": kinds, "final": sorted(final)}))
    return held[held["filed"] >= since].drop(columns="quarter").reset_index(drop=True)


def annual_dates(data: Dataset, since: str = FULL_SINCE) -> pd.DataFrame:
    """The day each company's annual report was filed, as the fundamentals have it:
    ticker, filed."""
    return data.query(
        "SELECT DISTINCT ticker, CAST(date AS VARCHAR) AS filed FROM fundamentals "
        "WHERE dimension = 'ARY' AND date >= $since ORDER BY ticker, filed",
        {"since": pd.Timestamp(since).date()})


_ENDINGS = frozenset("""inc incorporated corp corporation co company companies ltd limited plc
lp llc sa nv ag se holdings holding group trust the of and new""".split())
_COMMON = frozenset("""international technologies technology pharmaceuticals pharmaceutical
therapeutics financial bancorp bancshares bank industries energy resources communications
systems partners capital global first american national united general services solutions
sciences medical health healthcare products materials networks software""".split())


def _name_words(name: str) -> list[str]:
    """A company's name as words, without legal endings or the SEC's state marks
    ("/DE/")."""
    name = name.lower().replace("\\", "/").split("/")[0].replace("'", "").replace(".", "")
    words = "".join(c if c.isalnum() else " " for c in name).split()
    while words and words[-1] in _ENDINGS:
        words.pop()
    return [w for w in words if w != "the"]


def names_alike(a: str, b: str) -> str:
    """How far two names could be one company's. "same": run together, one is the
    other or begins with it ("EXXONMOBIL HOLDINGS CORP" and "EXXON MOBIL CORP",
    "WALGREENS BOOTS ALLIANCE" and "WALGREEN CO"). "word": they share their first
    word, and it isn't one that many names have ("NORTHWEST BANCSHARES" and "NORTHWEST
    BANCORP"; but so do Eagle Nuclear Energy and Eagle Financial Services). "": neither
    ("TRANE TECHNOLOGIES" and "TESSERA TECHNOLOGIES"; "ALPHABET INC" and "Google Inc.",
    though those are one company)."""
    first, second = _name_words(a), _name_words(b)
    a, b = "".join(first), "".join(second)
    if min(len(a), len(b)) >= 5 and (a.startswith(b) or b.startswith(a)):
        return "same"
    own = [[w for w in words if w not in _COMMON] for words in (first, second)]
    if own[0] and own[1] and own[0][0] == own[1][0] and len(own[0][0]) >= 5:
        return "word"
    return ""


def earlier(universe: pd.DataFrame, annual: pd.DataFrame, filed: pd.DataFrame) -> pd.DataFrame:
    """The SEC numbers companies may have filed their annual reports under before
    the one they have today. `universe` has ticker, cik and name; `annual` the days
    the fundamentals say each ticker's annual reports were filed; `filed` every
    annual report the SEC took (forms()). Returns ticker, cik, filer, name, first,
    last, reports (how many of its filing days matched), missing (how many of the
    company's days in those years had nothing under its own number) and by.

    A day is missing when the company's own number filed no annual report of any
    kind on it. Another registrant is a candidate when it filed on at least
    MIN_EARLIER of the missing days, on MATCHED of them in the years it covers, and
    filed little else in those years. With the company's name it is taken (by
    "name"); sharing only the name's first word, it needs WORD_EARLIER days. With
    another name (Google, for Alphabet) it needs SURE_EARLIER days and is only
    proposed (by "dates"): companies that file on the last day allowed share their
    days with many others, so confirm() looks for the name in the company's own
    report. A number that is some other company's today is never taken."""
    taken = set(universe["cik"].astype("int64"))
    filed = filed[["cik", "name", "form", "filed"]].drop_duplicates()
    of_own = {int(cik): set(part["filed"]) for cik, part in filed.groupby("cik")}
    read = filed[filed["form"].isin(ANNUAL)]
    on_day = {day: part["cik"].tolist() for day, part in read.groupby("filed")}
    of_filer = {int(cik): sorted(set(part["filed"])) for cik, part in read.groupby("cik")}
    names = read.groupby("cik")["name"].agg(lambda s: sorted(set(s)))
    known = annual.groupby("ticker")["filed"].apply(lambda s: sorted(set(s)))
    rows = []
    for company in universe.itertuples():
        own = of_own.get(int(company.cik), set())
        lost = [day for day in known.get(company.ticker, ()) if day not in own]
        if len(lost) < MIN_EARLIER:
            continue
        seen: dict[int, set[str]] = {}
        for day in lost:
            for cik in on_day.get(day, ()):
                if cik not in taken:
                    seen.setdefault(int(cik), set()).add(day)
        for filer, days in seen.items():
            if len(days) < MIN_EARLIER:
                continue
            first, last = min(days), max(days)
            missing = sum(first <= day <= last for day in lost)
            theirs = sum(first <= day <= last for day in of_filer[filer])
            if len(days) < MATCHED * missing or len(days) < MATCHED * theirs:
                continue
            alike = {names_alike(company.name, name) for name in names[filer]}
            named = "same" in alike or ("word" in alike and len(days) >= WORD_EARLIER)
            if named or len(days) >= SURE_EARLIER:
                rows.append({"ticker": company.ticker, "cik": int(company.cik), "filer": filer,
                             "name": names[filer][-1], "first": first, "last": last,
                             "reports": len(days), "missing": missing,
                             "by": "name" if named else "dates"})
    found = pd.DataFrame(rows, columns=["ticker", "cik", "filer", "name", "first", "last",
                                        "reports", "missing", "by"])
    return found.sort_values(["ticker", "reports"], ascending=[True, False], ignore_index=True)


def confirm(root: Path, found: pd.DataFrame, said=None) -> pd.DataFrame:
    """Keep the candidates of earlier() that hold up. One with a name like the
    company's does. One with another name must be named in the first annual report
    the company filed under its own number, which is read for it: Alphabet's first
    report says "Google" throughout, and no report of Teva's says "Pharmos". Where
    two candidates cover the same years, the one matching more days is kept, and
    of two that match as many, the one with the company's name, then the plainer
    name (Apache Corp before Apache Offshore Investment Partnership).

    `said(cik)` gives that report's sections as corpus.parts() does (words, risk,
    mdna), or None if the company has none; by default it is read from the corpus
    at `root`."""
    held = index(root)

    def first_report(cik: int):
        own = held[(held["cik"] == cik) & (held["filer"] == cik)].sort_values("filed")
        if own.empty:
            return None
        row = own.iloc[0]
        return patiently(lambda: parts(root, cik, row["accession"]))

    def spoken(report: dict, name: str) -> bool:
        """Whether a report uses a name: each of its distinctive words twice or more
        ("Aaron's" counts for Aarons), or the whole name as a phrase in the risk
        factors or discussion ("I.D. Systems", whose words are all common ones)."""
        every = _name_words(name)
        own = [w for w in every if w not in _COMMON and len(w) >= 4]
        used = report["words"]
        if own and all(max(used.get(w, 0), used.get(w.removesuffix("s"), 0)) >= 2 for w in own):
            return True
        text = " ".join(_name_words(report.get("risk", "") + " " + report.get("mdna", "")))
        phrase = " ".join(every)
        return len(phrase) >= 6 and f" {phrase} " in f" {text} "

    said = said or first_report
    reports: dict[int, dict | None] = {}
    order = found.assign(
        _named=(found["by"] != "name").astype(int),
        _plain=found["name"].map(lambda name: len(_name_words(name)))).sort_values(
        ["cik", "reports", "_named", "_plain", "filer"],
        ascending=[True, False, True, True, True])
    kept, spans = [], {}
    for link in order.itertuples():
        if link.by != "name":
            if link.cik not in reports:
                reports[link.cik] = said(link.cik)
            if not reports[link.cik] or not spoken(reports[link.cik], link.name):
                continue
        if any(link.first <= last and first <= link.last for first, last in spans.get(link.cik, ())):
            continue  # those years already have an earlier number
        spans.setdefault(link.cik, []).append((link.first, link.last))
        kept.append({column: getattr(link, column) for column in found.columns})
    return pd.DataFrame(kept, columns=list(found.columns))


def fetch_earlier(root: Path, found: pd.DataFrame, edgar: Edgar, since: str = FULL_SINCE,
                  progress=None, max_failures: int = MAX_FAILURES_IN_A_ROW,
                  forms=ANNUAL) -> dict:
    """Download the annual reports (or the kinds in `forms`) each company filed under
    an earlier SEC number (`found`, from confirm()), and keep them as the company's
    own: under its number of today, with the number they were filed under beside
    them."""
    rows = index(root)
    have = set(rows["accession"])
    new, failed, in_a_row, size, added = [], [], 0, 0, 0

    def save():
        nonlocal rows, new
        if new:
            rows = pd.concat([rows, pd.DataFrame(new)], ignore_index=True)
            new = []
            _save_index(root, rows)

    def trouble(what: str) -> None:
        nonlocal in_a_row
        failed.append(what)
        in_a_row += 1
        if in_a_row >= max_failures:
            save()
            raise EdgarError(f"stopped after {in_a_row} requests in a row failed, the last: "
                             f"{what[:200]}. What was fetched is kept; run it again later.")

    for n, link in enumerate(found.itertuples(), start=1):
        try:
            filings = [f for f in edgar.filings(link.filer, forms, since)
                       if link.first <= f.filed <= link.last and f.accession not in have]
        except Exception as exc:
            trouble(f"{link.ticker} (as {link.filer}): {exc}")
            filings = []
        for f in filings:
            path = raw_path(root, link.cik, f.accession)
            if not path.exists():
                try:
                    body = edgar.document(f)
                except Exception as exc:
                    trouble(f"{link.ticker} {f.accession}: {exc}")
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                with gzip.open(tmp, "wb", compresslevel=6) as out:
                    out.write(body)
                os.replace(tmp, path)
            in_a_row = 0
            have.add(f.accession)
            size += path.stat().st_size
            added += 1
            new.append({"ticker": link.ticker, "cik": int(link.cik), "accession": f.accession,
                        "form": f.form, "filed": f.filed, "period": f.period,
                        "document": f.document, "bytes": path.stat().st_size,
                        "filer": int(link.filer)})
        if n % 10 == 0 or n == len(found):
            save()
            if progress:
                progress(n, len(found), len(rows), size)
    save()
    return {"companies": int(found["cik"].nunique()) if len(found) else 0, "added": added,
            "reports": len(rows), "new_bytes": size, "failed": failed}


def mend(root: Path, universe: pd.DataFrame, annual: pd.DataFrame, edgar: Edgar,
         since: str = FULL_SINCE, today=None, progress=None) -> dict:
    """Find the companies whose earlier annual reports sit under another SEC number,
    and fetch those reports. The numbers found are kept in <filings dir>/earlier.json.
    First every report held is given its company's ticker of today (retick)."""
    renamed = retick(root, universe)
    filed = forms(root, edgar, since, today)
    found = confirm(root, earlier(universe, annual, filed))
    done = fetch_earlier(root, found, edgar, since, progress)
    (root / "earlier.json").write_text(json.dumps(
        {"at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
         "found": found.to_dict("records")}, indent=1))
    return {**done, "found": found, "renamed": renamed}


def earlier_found(root: Path) -> pd.DataFrame:
    """The earlier numbers found the last time mend() ran."""
    try:
        return pd.DataFrame(json.loads((root / "earlier.json").read_text())["found"])
    except (OSError, ValueError, KeyError):
        return pd.DataFrame()


def coverage(root: Path, universe: pd.DataFrame, annual: pd.DataFrame) -> dict:
    """Of the days the fundamentals say each company filed an annual report, how many
    have a report held (filed that day or within a week of it), and how many the
    SEC's list explains otherwise: a kind of report that isn't read."""
    held = index(root)
    days = held.groupby("cik")["filed"].agg(lambda s: sorted(pd.to_datetime(s)))
    listed = root / "forms.parquet"
    other = {}
    if listed.exists():
        table = pd.read_parquet(listed, columns=["cik", "form", "filed"])
        table = table[table["form"].isin(OTHER_ANNUAL)]
        other = table.groupby("cik")["filed"].agg(set).to_dict()
    known = annual.groupby("ticker")["filed"].agg(sorted)
    total = have = unread = 0
    week = pd.Timedelta(days=7)
    for company in universe.itertuples():
        got = days.get(company.cik, [])
        for day in known.get(company.ticker, ()):
            total += 1
            when = pd.Timestamp(day)
            if any(abs(when - d) <= week for d in got):
                have += 1
            elif day in other.get(company.cik, ()):
                unread += 1
    return {"known": total, "held": have, "unread": unread}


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
            p = patiently(lambda r=r: parts(root, r["cik"], r["accession"]))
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
    result as <data dir>/filings/changes.parquet. If more than MAX_UNREADABLE of the
    reports can't be read (the NAS has stopped answering), nothing is saved: a ValueError."""
    rows = index(root).sort_values(["cik", "period", "filed"])
    jobs = [(str(root), group.to_dict("records")) for _, group in rows.groupby("cik")]
    # Few at once: the NAS serves small files no faster to more, and drops when pressed.
    workers = workers if workers is not None else max(1, min((os.cpu_count() or 2) - 2, 4))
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
    unread = table[table["error"].notna()] if "error" in table else table.head(0)
    if len(unread) > MAX_UNREADABLE * len(table):
        raise ValueError(
            f"{len(unread):,} of {len(table):,} reports couldn't be read, so the measurements "
            f"are left as they were. Is the NAS answering? The first: {unread['ticker'].iloc[0]} "
            f"{unread['accession'].iloc[0]}: {unread['error'].iloc[0][:120]}")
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
