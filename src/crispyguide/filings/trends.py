"""What companies say in their annual reports, over the years.

The reports and their passage vectors live on the NAS, one small file each: fine
for measuring a company's report against its last, far too slow for asking a
question of all of them. `build` reads them once and keeps two things on the
server's own disk, under <data dir>/filings/:

    text/shard-NN.parquet   each report's risk-factor and discussion sections, in lower
                            case with single spaces: what a phrase is looked for in
    new/shard-NN.parquet    each risk passage with no close match in the same company's
    new/shard-NN.npy        report of the year before, and its vector: what is *newly said*
    reports.json            what was built, and from which state of the corpus

From those:

- `Phrase` finds every report using a phrase, and from that the share of companies
  using it each filing year, by sector, who used it first, and who added or dropped
  it in their latest report.
- `themes` groups the newly added risk passages by meaning (k-means on their
  vectors), names each group by the words that set it apart, and counts the
  companies adding to it each year: a risk that is spreading shows as a group whose
  share of companies has jumped.
- `alike` finds newly added passages close in meaning to a given set, whatever
  their wording.

A company counts once a year however many reports or passages it has. Years are
the calendar years reports were filed in; most are filed by March, so the current
year is nearly whole from spring.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import changes as measures
from . import corpus, text
from .embed import CLOSE, MAX_PASSAGES

log = logging.getLogger(__name__)

SHARDS = 32  # files the corpus is spread over, so that searching uses every core
BUILD = 2  # raise when what is kept changes
WORKERS = 4  # the NAS serves small files no faster to more, and drops reads when pressed
RETRIES = (2, 10, 30)  # seconds to wait before reading a report again
MAX_UNREADABLE = 0.01  # more of the reports than this unreadable: the index isn't kept
GIVE_UP_AFTER = 5  # unreadable reports in a row: the NAS has gone, not the reports
THEMES = 300  # groups the newly added passages are sorted into
ITERATIONS = 30
SAMPLE = 400  # passages nearest a theme's centre that its name is drawn from
TERMS = 6  # words and pairs of words in a theme's name
MIN_COMPANIES = 25  # companies adding to a theme in the latest year for it to be ranked
USUAL_YEARS = 5  # years before the latest that "usual" is the average of
EXAMPLES = 3
NAMING = (8, 4)  # passages kept for naming a theme: nearest its centre, and in the latest year
NAMING_CHARS = 800
SECTIONS = {"risk": "risk factors", "mdna": "management's discussion", "either": "either"}
MAX_PHRASE = 80
_WORD = re.compile(r"[a-z][a-z'&-]*[a-z]|[a-z]")
STOP = frozenset("""a about above after again against all also am an and any are as at be because
been before being below between both but by can could did do does doing down during each few
for from further had has have having he her here hers him his how i if in into is it its
may me might more most must my no nor not of off on once only or other our ours out over own
same she should so some such than that the their theirs them then there these they this
those through to too under until up upon us very was we were what when where which while who
whom why will with would you your yours including include includes included within without
due result results could may any certain significant significantly material materially adverse
adversely affect affected effect effects business operations financial condition company
companies ability able future current currently addition additional related relating regarding
subject various number including among whether however therefore thus although further""".split())


def folder(data_dir: Path) -> Path:
    return data_dir / "filings"


def companies(data) -> pd.DataFrame:
    """Each ticker's name and sector, from the lake: what a report's company is shown as."""
    rows = data.query("SELECT ticker, any_value(name) AS name, any_value(sector) AS sector "
                      "FROM tickers GROUP BY ticker")
    return rows.set_index("ticker")


def tidy(passage: str) -> str:
    """Lower case, single spaces: how text is kept for searching."""
    return " ".join(passage.lower().split())


# ---------------------------------------------------------------- building


def _again(read):
    """Call `read`, trying again when the NAS doesn't answer."""
    return corpus.patiently(read, RETRIES)


def _read(root: Path, cik: int, accession: str) -> dict:
    """A report's sections."""
    return _again(lambda: corpus.parts(root, cik, accession))


def _vectors(root: Path, cik: int, accession: str, passages: int) -> np.ndarray | None:
    """A report's passage vectors, if they were made and match its passages. The NAS
    going away is an error, not a report without vectors."""
    cached = root / "vectors" / f"{int(cik):010d}" / f"{accession}.npz"

    def load():
        try:
            with np.load(cached) as saved:
                return saved["vectors"].astype(np.float32)
        except FileNotFoundError:
            return None

    try:
        held = _again(load)
    except OSError:
        raise
    except Exception:  # a damaged file: as if it had no vectors
        return None
    return held if held is not None and len(held) == passages else None


def _shard(job) -> dict:
    """One shard of companies: their sections to text/, their newly said passages to new/.
    A shard already done from the same state of the corpus is not done again, so a
    build that was cut short picks up where it stopped."""
    root, out, shard, companies, stamp = Path(job[0]), Path(job[1]), job[2], job[3], job[4]
    name = f"shard-{shard:02d}"
    marker = out / "done" / f"{name}.json"
    try:
        held = json.loads(marker.read_text())
        if held.get("stamp") == stamp:
            return held["result"]
    except (OSError, ValueError):
        pass
    sections, fresh, vectors, unreadable, in_a_row = [], [], [], [], 0
    for reports in companies:
        before, before_period = None, None
        for r in reports:  # oldest first
            try:
                parts = _read(root, r["cik"], r["accession"])
                passages = text.passages(parts["risk"])[:MAX_PASSAGES]
                now = (_vectors(root, r["cik"], r["accession"], len(passages))
                       if passages else None)
                in_a_row = 0
            except Exception as exc:  # it says nothing, and nor can the next: but say so
                unreadable.append(f"{r['ticker']} {r['accession']}: {type(exc).__name__}: "
                                  f"{str(exc)[:120]}")
                before = None
                in_a_row += 1
                if in_a_row >= GIVE_UP_AFTER:  # nothing is written: the shard isn't done
                    return {"reports": 0, "compared": 0, "new": 0, "unreadable": unreadable,
                            "gave_up": True}
                continue
            row = {"cik": int(r["cik"]), "accession": r["accession"], "ticker": r["ticker"],
                   "filed": r["filed"], "risk": tidy(parts["risk"]), "mdna": tidy(parts["mdna"]),
                   "compared": False}
            period = pd.Timestamp(r["period"] or r["filed"])
            usable = (now is not None and before is not None and measures.MIN_GAP_DAYS
                      <= (period - before_period).days <= measures.MAX_GAP_DAYS)
            if usable:
                row["compared"] = True
                closest = (now @ before.T).max(axis=1)
                for k in np.flatnonzero(closest < CLOSE):
                    fresh.append({"cik": row["cik"], "accession": row["accession"],
                                  "ticker": row["ticker"], "filed": row["filed"],
                                  "passage": int(k), "words": len(passages[k].split()),
                                  "closest": float(closest[k]), "text": passages[k]})
                    vectors.append(now[k])
            sections.append(row)
            before, before_period = now, period
    for kind in ("text", "new"):
        (out / kind).mkdir(parents=True, exist_ok=True)
    # A part with nothing in it is left out (and an old one removed): an empty file has
    # no column types, and the search reads every part as one table.
    if sections:
        columns = ["cik", "accession", "ticker", "filed", "risk", "mdna", "compared"]
        table = pd.DataFrame(sections, columns=columns)
        table["filed"] = pd.to_datetime(table["filed"]).dt.date
        _write(table, out / "text" / f"{name}.parquet")
    else:
        (out / "text" / f"{name}.parquet").unlink(missing_ok=True)
    if fresh:
        columns = ["cik", "accession", "ticker", "filed", "passage", "words", "closest", "text"]
        table = pd.DataFrame(fresh, columns=columns)
        table["filed"] = pd.to_datetime(table["filed"]).dt.date
        _write(table, out / "new" / f"{name}.parquet")
        tmp = out / "new" / f"{name}.{os.getpid()}.tmp.npy"
        np.save(tmp, np.vstack(vectors).astype(np.float16))
        os.replace(tmp, out / "new" / f"{name}.npy")
    else:
        for kind in ("parquet", "npy"):
            (out / "new" / f"{name}.{kind}").unlink(missing_ok=True)
    result = {"reports": len(sections),
              "compared": int(sum(r["compared"] for r in sections)), "new": len(fresh),
              "unreadable": unreadable, "gave_up": False}
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"stamp": stamp, "result": result}))
    return result


def _write(table: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    table.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)


def corpus_stamp(root: Path) -> dict:
    """What the corpus on the NAS holds: a build from the same stamp needn't be redone.
    A company given another ticker changes it too."""
    import hashlib

    held = corpus.index(root)
    vectors = root / "semantic.parquet"
    pairs = held[["cik", "ticker"]].drop_duplicates().sort_values(["cik", "ticker"])
    return {"reports": int(len(held)), "latest": str(pd.to_datetime(held["filed"]).max().date())
            if len(held) else None,
            "embedded": int(vectors.stat().st_mtime) if vectors.exists() else None,
            "tickers": hashlib.sha256(pairs.to_csv(index=False).encode()).hexdigest()[:12],
            "build": BUILD}


def meta(data_dir: Path) -> dict | None:
    file = folder(data_dir) / "reports.json"
    try:
        return json.loads(file.read_text())
    except (OSError, ValueError):
        return None


def build(root: Path, data_dir: Path, workers: int | None = None, progress=None,
          force: bool = False) -> dict:
    """Read every report's sections and vectors from the corpus and keep what the
    questions need on local disk. Skipped when the corpus hasn't changed since."""
    stamp = corpus_stamp(root)
    held = meta(data_dir)
    if not force and held and held.get("stamp") == stamp:
        return {**held, "rebuilt": False}
    reports = corpus.index(root).sort_values(["cik", "period", "filed"])
    shards: dict[int, list] = {k: [] for k in range(SHARDS)}
    for cik, group in reports.groupby("cik"):
        rows = [{"cik": int(r.cik), "accession": r.accession, "ticker": r.ticker,
                 "filed": str(pd.Timestamp(r.filed).date()),
                 "period": None if pd.isna(r.period) else str(pd.Timestamp(r.period).date())}
                for r in group.itertuples()]
        shards[int(cik) % SHARDS].append(rows)
    out = folder(data_dir)
    if force:  # forget the parts done before
        for old in (out / "done").glob("shard-*.json"):
            old.unlink()
    jobs = [(str(root), str(out), shard, companies, stamp)
            for shard, companies in shards.items()]
    totals, unreadable, gave_up, done = Counter(), [], 0, 0
    workers = workers or min(WORKERS, os.cpu_count() or 1)
    # While it is being rebuilt there is no index: a half-written one must not be read.
    out.mkdir(parents=True, exist_ok=True)
    (out / "reports.json").unlink(missing_ok=True)
    if workers == 1:
        results = map(_shard, jobs)
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        results = pool.map(_shard, jobs)
    for result in results:
        result = dict(result)
        unreadable += result.pop("unreadable")
        gave_up += int(result.pop("gave_up"))
        totals.update(result)
        done += 1
        if progress:
            progress(done, SHARDS)
    if workers != 1:
        pool.shutdown()
    # A report that can't be read is left out. A few are (a damaged file); many means
    # the NAS wasn't answering, and an index missing most of the corpus would give
    # wrong answers that look right. So that is an error, and no index is kept.
    if gave_up:
        raise ValueError(
            f"the NAS stopped answering: {gave_up} of {SHARDS} parts were given up on after "
            f"{GIVE_UP_AFTER} unreadable reports in a row, so no index was kept. Run it "
            f"again and it carries on from the parts done. The first: "
            f"{'; '.join(unreadable[:3])}")
    if len(unreadable) > MAX_UNREADABLE * len(reports):
        raise ValueError(
            f"{len(unreadable):,} of {len(reports):,} reports couldn't be read, so no index "
            f"was kept. The first: {'; '.join(unreadable[:3])}")
    built = {"stamp": stamp, "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             **{k: int(v) for k, v in totals.items()}, "unreadable": len(unreadable),
             "problems": unreadable[:20]}
    (out / "reports.json").write_text(json.dumps(built, indent=1))
    return {**built, "rebuilt": True}


def _need(data_dir: Path) -> dict:
    held = meta(data_dir)
    if held is None:
        raise ValueError("the reports haven't been indexed yet: run `cg filings index` on "
                         "the server, with the NAS mounted")
    return held


def _glob(data_dir: Path, kind: str) -> str:
    return (folder(data_dir) / kind / "shard-*.parquet").as_posix()


# ---------------------------------------------------------------- a phrase


def pattern(phrase: str) -> str:
    """The phrase as a search pattern: whole words, in order; a trailing * on a word
    stands for any ending (tariff* finds tariffs)."""
    words = tidy(phrase).split()
    if not words:
        raise ValueError("give a word or a phrase to look for")
    if len(" ".join(words)) > MAX_PHRASE:
        raise ValueError(f"a phrase can be at most {MAX_PHRASE} characters")
    parts = []
    for word in words:
        stem = word.rstrip("*")
        if not re.fullmatch(r"[a-z0-9][a-z0-9&'./-]*", stem):
            raise ValueError(f"a phrase is letters and digits, with * for any ending: "
                             f"{word!r} isn't")
        parts.append(re.escape(stem) + ("[a-z0-9]*" if word.endswith("*") else ""))
    return r"(^|[^a-z0-9])" + " ".join(parts) + r"($|[^a-z0-9])"


@dataclass
class Phrase:
    phrase: str
    section: str
    reports: pd.DataFrame  # every report: cik, ticker, filed, year, has (the section), hit

    @property
    def companies(self) -> int:
        return int(self.reports.loc[self.reports["hit"], "cik"].nunique())

    def by_year(self) -> pd.DataFrame:
        """Each filing year: companies whose report has the section, how many of them
        use the phrase, and the share."""
        r = self.reports[self.reports["has"]]
        filing = r.groupby("year")["cik"].nunique().rename("companies")
        using = r[r["hit"]].groupby("year")["cik"].nunique().rename("using")
        out = pd.concat([filing, using], axis=1).fillna({"using": 0}).astype(int)
        out["share"] = out["using"] / out["companies"]
        return out.reset_index()

    def by_sector(self, sectors: pd.Series, years: int = 3) -> pd.DataFrame:
        """The share of each sector's companies using it in the latest filing year and
        `years` years earlier. `sectors` maps a ticker to its sector."""
        r = self.reports[self.reports["has"]].assign(
            sector=lambda f: f["ticker"].map(sectors).fillna("Unknown"))
        latest = int(r["year"].max())
        rows = []
        for year, label in ((latest, "share"), (latest - years, "share_before")):
            part = r[r["year"] == year]
            total = part.groupby("sector")["cik"].nunique()
            using = part[part["hit"]].groupby("sector")["cik"].nunique()
            rows.append((using.reindex(total.index).fillna(0) / total).rename(label))
            if label == "share":
                rows.append(total.rename("companies"))
        out = pd.concat(rows, axis=1).reset_index().sort_values("share", ascending=False)
        out = out[out["companies"].notna()]  # a sector with no one filing in the latest year
        out["companies"] = out["companies"].astype(int)
        out.attrs.update({"year": latest, "before": latest - years})
        return out[["sector", "companies", "share", "share_before"]]

    def first(self, count: int = 15) -> pd.DataFrame:
        """The earliest reports using it."""
        hits = self.reports[self.reports["hit"]].sort_values(["filed", "ticker"])
        return hits.drop_duplicates("cik").head(count)[["ticker", "cik", "filed"]]

    def changed(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Companies whose latest report (filed within the past year) uses the phrase
        when their previous one didn't, and the other way round."""
        r = self.reports[self.reports["has"]].sort_values(["cik", "filed"])
        before = r.groupby("cik")["hit"].shift(1)
        latest = r.groupby("cik")["filed"].transform("max") == r["filed"]
        recent = r["filed"] >= r["filed"].max() - pd.DateOffset(years=1)
        last = r[latest & recent & before.notna()].assign(before=before)
        added = last[last["hit"] & ~last["before"].astype(bool)]
        dropped = last[~last["hit"] & last["before"].astype(bool)]
        columns = ["ticker", "cik", "filed"]
        return (added.sort_values("filed", ascending=False)[columns],
                dropped.sort_values("filed", ascending=False)[columns])


def phrase(data_dir: Path, wanted: str, section: str = "either") -> Phrase:
    """Find every report whose risk factors, discussion, or either, uses the phrase."""
    if section not in SECTIONS:
        raise ValueError(f"section is one of {', '.join(SECTIONS)}")
    _need(data_dir)
    regex = pattern(wanted)
    columns = ["risk", "mdna"] if section == "either" else [section]
    has = " OR ".join(f"{c} <> ''" for c in columns)
    hit = " OR ".join(f"regexp_matches({c}, $pattern)" for c in columns)
    con = duckdb.connect()
    try:
        reports = con.execute(
            f"SELECT cik, ticker, filed, ({has}) AS has, ({hit}) AS hit "
            f"FROM read_parquet('{_glob(data_dir, 'text')}')", {"pattern": regex}).df()
    finally:
        con.close()
    reports["filed"] = pd.to_datetime(reports["filed"])
    reports["year"] = reports["filed"].dt.year
    return Phrase(tidy(wanted), section, reports)


def describe_phrase(found: Phrase) -> list[str]:
    """A phrase's history in sentences."""
    years = found.by_year()
    where = {"either": "risk factors or discussion"}.get(found.section, SECTIONS[found.section])
    if not found.companies:
        return [f"No report's {where} uses \"{found.phrase}\"."]
    first = years[years["using"] > 0].iloc[0]
    latest, peak = years.iloc[-1], years.loc[years["share"].idxmax()]
    lines = [f"\"{found.phrase}\" in annual reports' {where}: {found.companies:,} companies "
             f"have used it since {int(first['year'])}. Of the {int(latest['companies']):,} "
             f"filing in {int(latest['year'])}, {latest['share']:.1%} use it"
             + (f"; the most was {peak['share']:.1%} in {int(peak['year'])}."
                if int(peak["year"]) != int(latest["year"]) else ", the most of any year.")]
    if len(years) > 3:
        earlier = years.iloc[-4]
        lines.append(f"Three years earlier it was {earlier['share']:.1%}; a year earlier, "
                     f"{years.iloc[-2]['share']:.1%}.")
    added, dropped = found.changed()
    lines.append(f"In their latest report, {len(added):,} companies used it for the first "
                 f"time against their previous one, and {len(dropped):,} stopped.")
    return lines


# ---------------------------------------------------------------- what is newly said


def new_passages(data_dir: Path, columns=("cik", "ticker", "filed", "text")) -> pd.DataFrame:
    """The newly said risk passages, in the order their vectors are kept in."""
    _need(data_dir)
    frames = [pd.read_parquet(file, columns=list(columns))
              for file in sorted((folder(data_dir) / "new").glob("shard-*.parquet"))]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(columns))
    if "filed" in out:
        out["filed"] = pd.to_datetime(out["filed"])
    return out


def new_vectors(data_dir: Path) -> np.ndarray:
    """Their vectors, unit length, in the same order."""
    files = sorted((folder(data_dir) / "new").glob("shard-*.npy"))
    held = [np.load(file).astype(np.float32) for file in files]
    if not held:
        return np.zeros((0, 1), dtype=np.float32)
    x = np.vstack(held)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def compared_by_year(data_dir: Path) -> pd.Series:
    """Companies with a report that could be set against the year before, by filing year:
    what a theme's count of companies is a share of."""
    con = duckdb.connect()
    try:
        rows = con.execute(
            "SELECT year(CAST(filed AS DATE)) AS year, count(DISTINCT cik) AS companies "
            f"FROM read_parquet('{_glob(data_dir, 'text')}') WHERE compared "
            "GROUP BY 1 ORDER BY 1").df()
    finally:
        con.close()
    return rows.set_index("year")["companies"]


def kmeans(x: np.ndarray, k: int, iterations: int = ITERATIONS, seed: int = 0,
           chunk: int = 100_000, start: np.ndarray | None = None
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort unit vectors into k groups by direction, starting from the centres
    `start` if given (k of them, as long as the vectors), or else from k vectors
    picked at random. Returns each vector's group, its closeness to the group's
    centre, and the centres."""
    from scipy import sparse

    n = len(x)
    k = max(1, min(k, n))
    if start is not None and start.shape == (k, x.shape[1]):
        centres = start.astype(x.dtype, copy=True)
    else:
        rng = np.random.default_rng(seed)
        centres = x[rng.choice(n, k, replace=False)].copy()
    labels = np.zeros(n, dtype=np.int32)
    close = np.zeros(n, dtype=np.float32)
    for _ in range(iterations):
        for start in range(0, n, chunk):
            scores = x[start : start + chunk] @ centres.T
            labels[start : start + chunk] = scores.argmax(axis=1)
            close[start : start + chunk] = scores.max(axis=1)
        member = sparse.csr_matrix((np.ones(n, dtype=np.float32), (labels, np.arange(n))),
                                   shape=(k, n))
        sums = np.asarray(member @ x)
        sizes = np.asarray(member.sum(axis=1)).ravel()
        empty = sizes == 0
        if empty.any():  # restart an empty group on the passages worst served
            sums[empty] = x[np.argsort(close)[: int(empty.sum())]]
        centres = sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-9)
    return labels, close, centres


def _terms(passages: list[str]) -> Counter:
    """How many of the passages use each word, and each pair of adjacent words."""
    counts = Counter()
    for passage in passages:
        words = [w for w in _WORD.findall(passage.lower())]
        kept = {w for w in words if w not in STOP and len(w) > 2}
        pairs = {f"{a} {b}" for a, b in zip(words, words[1:])
                 if a not in STOP and b not in STOP and len(a) > 2 and len(b) > 2}
        counts.update(kept | pairs)
    return counts


def name_themes(samples: dict[int, list[str]], count: int = TERMS) -> dict[int, list[str]]:
    """Each theme's name: the words and pairs its passages use far more than the
    other themes' do. `samples` holds each theme's most typical passages."""
    used = {theme: _terms(passages) for theme, passages in samples.items()}
    spread = Counter()
    for terms in used.values():
        spread.update(terms.keys())
    names = {}
    for theme, terms in used.items():
        size = max(len(samples[theme]), 1)
        scored = []
        for term, n in terms.items():
            if n < max(2, size // 20):  # in too few of its passages to be about it
                continue
            rarity = np.log(len(used) / spread[term])
            scored.append((n / size * rarity * (1.3 if " " in term else 1.0), term))
        chosen: list[str] = []
        for _, term in sorted(scored, reverse=True):
            parts = set(term.split())
            if any(parts <= set(c.split()) or set(c.split()) <= parts for c in chosen):
                continue  # "supply chain" already says "supply"
            chosen.append(term)
            if len(chosen) == count:
                break
        names[theme] = chosen
    return names


def build_themes(data_dir: Path, k: int = THEMES, seed: int = 0, afresh: bool = False) -> dict:
    """Group the newly said passages by meaning and count the companies adding to each
    group every year. Written under <data dir>/filings/themes/.

    Built again, the groups start from the last build's centres: a month's new
    reports move a theme only as far as their passages pull it, and it keeps its
    number and its title. From scattered passages instead, a few more reports can
    sort the whole lot differently (artificial intelligence one theme one month and
    two the next). `afresh` starts from scattered passages all the same."""
    passages = new_passages(data_dir)
    x = new_vectors(data_dir)
    if len(passages) != len(x):
        raise ValueError("the passages and their vectors don't line up: run `cg filings "
                         "index --force`")
    if len(x) < 2:
        raise ValueError("there are no newly said passages to group yet")
    out = folder(data_dir) / "themes"
    last = None
    if not afresh:
        try:
            last = np.load(out / "centres.npy").astype(x.dtype)
        except (OSError, ValueError):
            last = None
        if last is not None and last.shape != (min(k, len(x)), x.shape[1]):
            last = None  # another number of themes, or another model's vectors
    labels, close, centres = kmeans(x, k, seed=seed, start=last)
    passages = passages.assign(theme=labels, close=close, year=passages["filed"].dt.year)
    total = compared_by_year(data_dir)
    years = (passages.groupby(["theme", "year"])["cik"].nunique().rename("companies")
             .reset_index())
    years["share"] = years["companies"] / years["year"].map(total)
    latest = int(passages["year"].max())
    samples, examples, naming = {}, {}, {}
    for theme, part in passages.groupby("theme"):
        nearest = part.sort_values("close", ascending=False)
        samples[theme] = nearest["text"].head(SAMPLE).tolist()
        shown = nearest[nearest["year"] == latest].drop_duplicates("cik").head(EXAMPLES)
        if shown.empty:
            shown = nearest.drop_duplicates("cik").head(EXAMPLES)
        examples[theme] = [{"ticker": r.ticker, "filed": str(r.filed.date()), "text": r.text}
                           for r in shown.itertuples()]
        # What a name is given from (titles.py): the most typical passages, one a
        # company, and the most typical of the latest year.
        overall = nearest.drop_duplicates("cik").head(NAMING[0])
        recent = nearest[(nearest["year"] == latest) & ~nearest["cik"].isin(overall["cik"])]
        chosen = pd.concat([overall, recent.drop_duplicates("cik").head(NAMING[1])])
        naming[theme] = [{"year": int(r.year), "text": r.text[:NAMING_CHARS]}
                         for r in chosen.itertuples()]
    names = name_themes(samples)
    wide = years.pivot(index="theme", columns="year", values="share").fillna(0.0)
    count = years.pivot(index="theme", columns="year", values="companies").fillna(0)
    before = [y for y in wide.columns if latest - USUAL_YEARS <= y < latest]
    rows = []
    for theme in sorted(names):
        now = float(wide.loc[theme].get(latest, 0.0))
        usual = float(wide.loc[theme, before].mean()) if before else 0.0
        rows.append({
            "theme": int(theme), "name": ", ".join(names[theme]),
            "passages": int((labels == theme).sum()),
            "companies": int(count.loc[theme].get(latest, 0)), "share": now, "usual": usual,
            "last_year": float(wide.loc[theme].get(latest - 1, 0.0)),
            "peak_year": int(wide.loc[theme].idxmax()), "peak": float(wide.loc[theme].max()),
            "examples": json.dumps(examples[theme]), "sample": json.dumps(naming[theme])})
    table = pd.DataFrame(rows)
    members = (passages.sort_values("close", ascending=False)
               .drop_duplicates(["theme", "cik", "year"])
               [["theme", "cik", "ticker", "year", "filed", "close"]])
    out.mkdir(parents=True, exist_ok=True)
    _write(table, out / "themes.parquet")
    _write(years, out / "years.parquet")
    _write(members, out / "members.parquet")
    np.save(out / "centres.npy", centres.astype(np.float32))
    np.save(out / "labels.npy", labels.astype(np.int16))
    from uuid import uuid4

    built = {"themes": len(table), "passages": int(len(passages)), "latest": latest,
             "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "id": uuid4().hex[:12], "stamp": _need(data_dir)["stamp"], "seed": seed,
             "start": "last" if last is not None else "random"}
    (out / "themes.json").write_text(json.dumps(built, indent=1))
    return built


@dataclass
class Themes:
    table: pd.DataFrame  # one row per theme; title and summary are None until named
    years: pd.DataFrame  # theme, year, companies, share
    members: pd.DataFrame  # theme, cik, ticker, year, filed, close: one a company and year
    meta: dict


def themes(data_dir: Path) -> Themes:
    out = folder(data_dir) / "themes"
    try:
        held = json.loads((out / "themes.json").read_text())
    except (OSError, ValueError):
        raise ValueError("the reports' themes haven't been worked out yet: run `cg filings "
                         "themes --build` on the server") from None
    from . import titles

    members = pd.read_parquet(out / "members.parquet")
    members["filed"] = pd.to_datetime(members["filed"])
    table = pd.read_parquet(out / "themes.parquet")
    named = titles.load(data_dir, held.get("id") or held["built_at"])
    if named is not None:
        table = table.merge(named[["theme", "title", "summary"]], on="theme", how="left")
    else:
        table = table.assign(title=None, summary=None)
    table["title"] = table["title"].astype(object).where(table["title"].notna(), None)
    return Themes(table, pd.read_parquet(out / "years.parquet"), members, held)


def label(row) -> str:
    """A theme as it is shown: its title, or failing one, its distinctive words."""
    title = row["title"] if isinstance(row, dict) else getattr(row, "title", None)
    words = row["name"] if isinstance(row, dict) else getattr(row, "name")
    return title if isinstance(title, str) and title else words


def spreading(held: Themes, fading: bool = False) -> pd.DataFrame:
    """Themes ranked by how far the share of companies adding to them this year stands
    above (or, with `fading`, below) the average of the five years before."""
    t = held.table.copy()
    t["lift"] = t["share"] / t["usual"].where(t["usual"] > 0)
    t["change"] = t["share"] - t["usual"]
    if fading:
        return t[t["usual"] > 0].sort_values("change").reset_index(drop=True)
    return t[t["companies"] >= MIN_COMPANIES].sort_values(
        "change", ascending=False).reset_index(drop=True)


def theme(held: Themes, number: int, sectors: pd.Series | None = None) -> dict:
    """One theme: its row, its companies by year, who raised it early in the past five
    years, and (given each ticker's sector) where it is concentrated this year."""
    row = held.table[held.table["theme"] == number]
    if row.empty:
        raise ValueError(f"no theme numbered {number}; there are {len(held.table)}")
    row = row.iloc[0].to_dict()
    latest = held.meta["latest"]
    members = held.members[held.members["theme"] == number]
    recent = members[members["year"] >= latest - USUAL_YEARS + 1]
    early = (recent.sort_values(["filed", "ticker"]).drop_duplicates("cik").head(15)
             [["ticker", "cik", "filed"]])
    out = {"row": row, "examples": json.loads(row["examples"]),
           "years": held.years[held.years["theme"] == number][["year", "companies", "share"]],
           "early": early, "sectors": None}
    if sectors is not None:
        now = members[members["year"] == latest].assign(
            sector=lambda f: f["ticker"].map(sectors).fillna("Unknown"))
        out["sectors"] = (now.groupby("sector")["cik"].nunique().rename("companies")
                          .sort_values(ascending=False).reset_index())
    return out


def _parts(data_dir: Path) -> list[tuple[Path, int, int]]:
    """Each part of the newly said passages: its vector file, the row it starts at in
    the passages' own order, and how many rows it holds."""
    out, start = [], 0
    for file in sorted((folder(data_dir) / "new").glob("shard-*.npy")):
        rows = int(np.load(file, mmap_mode="r").shape[0])
        out.append((file, start, rows))
        start += rows
    return out


def rows_using(data_dir: Path, wanted: str) -> np.ndarray:
    """Which of the newly said passages use a phrase: their rows, in the passages' order."""
    _need(data_dir)
    starts = {file.stem: start for file, start, _ in _parts(data_dir)}
    if not starts:
        return np.zeros(0, dtype=np.int64)
    con = duckdb.connect()
    try:
        found = con.execute(
            "SELECT filename, file_row_number AS row "
            f"FROM read_parquet('{_glob(data_dir, 'new')}', filename = true, "
            "file_row_number = true) WHERE regexp_matches(lower(text), $pattern)",
            {"pattern": pattern(wanted)}).df()
    finally:
        con.close()
    base = found["filename"].map(lambda name: starts[Path(name).stem])
    return np.sort((base + found["row"]).to_numpy(dtype=np.int64))


def _vectors_at(data_dir: Path, rows: np.ndarray) -> np.ndarray:
    out = []
    for file, start, count in _parts(data_dir):
        local = rows[(rows >= start) & (rows < start + count)] - start
        if len(local):
            out.append(np.load(file, mmap_mode="r")[local].astype(np.float32))
    return np.vstack(out)


def _closeness(data_dir: Path, centre: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    """Every newly said passage's closeness to a direction, read a piece at a time so
    the vectors never have to be held in memory at once."""
    out = []
    for file, _, _ in _parts(data_dir):
        held = np.load(file, mmap_mode="r")
        for start in range(0, len(held), chunk):
            out.append(held[start : start + chunk].astype(np.float32) @ centre)
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def _texts(data_dir: Path, rows: np.ndarray) -> list[str]:
    """The text of a few passages, by row."""
    wanted = {}
    for file, start, count in _parts(data_dir):
        local = rows[(rows >= start) & (rows < start + count)] - start
        if len(local):
            listed = ", ".join(str(int(r)) for r in local)
            con = duckdb.connect()
            try:
                found = con.execute(
                    f"SELECT file_row_number AS row, text FROM read_parquet("
                    f"'{file.with_suffix('.parquet').as_posix()}', file_row_number = true) "
                    f"WHERE file_row_number IN ({listed})").df()
            finally:
                con.close()
            wanted.update({int(r) + start: text for r, text in zip(found["row"], found["text"])})
    return [wanted[int(r)] for r in rows]


MAX_SEEDS = 2000  # passages a meaning is averaged from


def alike(data_dir: Path, seeds: np.ndarray, threshold: float = 0.6,
          count: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Newly said passages close in meaning to the centre of `seeds` (rows of the
    passages' own order): by filing year, the companies adding one; and the closest
    passages, one a company, that are not among the seeds."""
    seeds = np.asarray(seeds, dtype=np.int64)
    if not len(seeds):
        raise ValueError("nothing to compare with")
    if len(seeds) > MAX_SEEDS:
        seeds = np.sort(np.random.default_rng(0).choice(seeds, MAX_SEEDS, replace=False))
    centre = _vectors_at(data_dir, seeds).mean(axis=0)
    centre /= max(float(np.linalg.norm(centre)), 1e-9)
    passages = new_passages(data_dir, columns=("cik", "ticker", "filed"))
    passages["close"] = _closeness(data_dir, centre)
    near = passages[passages["close"] >= threshold].assign(year=lambda f: f["filed"].dt.year)
    total = compared_by_year(data_dir)
    years = near.groupby("year")["cik"].nunique().rename("companies").reset_index()
    years["share"] = years["companies"] / years["year"].map(total)
    others = (near.drop(index=near.index.intersection(seeds))
              .sort_values("close", ascending=False).drop_duplicates("cik").head(count))
    others = others.assign(text=_texts(data_dir, others.index.to_numpy()))
    return years, others[["ticker", "filed", "close", "text"]]
