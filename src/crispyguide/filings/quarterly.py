"""What companies say each quarter: their quarterly reports (10-Q).

The annual reports show what is changing once a year, and most arrive by March. A
quarterly report carries management's discussion of the quarter, and a section of
risk factors that mostly says nothing has changed materially. Where it says more,
it either repeats the annual report's risk factors (some companies do every
quarter) or adds a risk in the middle of the year.

    fetch        every 10-Q since 2006 of the companies the models could rank, into a
                 corpus of its own on the NAS (<filings dir>/quarterly/), the same way
                 the annual reports are fetched, those filed under an earlier SEC
                 number included
    gather       each report's discussion (in lower case, for searching) and risk
                 factors (as written) kept on the server's own disk, read once
    newly_said   the risk passages a quarterly report adds: those not in the
                 company's latest annual report or its quarterly reports since. Most
                 repeated passages are repeated word for word and are told by their
                 runs of five words; the rest are told by meaning, against the annual
                 report's passage vectors and what earlier quarters added
    build_themes each added passage goes to the nearest of the annual reports' themes,
                 and the companies adding to each theme are counted quarter by quarter

A phrase is followed quarter by quarter through management's discussion: each
company's report of the quarter, the annual report in the quarter it is filed in.
Quarters are those reports were filed in. Kept under <data dir>/filings/quarterly/.
"""

from __future__ import annotations

import gzip
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import corpus, trends
from . import text as texts
from .edgar import QUARTERLY, Edgar
from .embed import CLOSE, MAX_PASSAGES

BUILD = 1  # raise when what is kept of a report changes: every report is read again
JUDGED = 1  # raise when how an added risk is told changes: every report is judged again
SHARDS = trends.SHARDS
SAVE_EVERY = 500  # reports read between saves of a part
SHINGLE = 5  # words in a run
SAID = 0.6  # a passage with this share of its runs of words said before was said before
REFERENCE_DAYS = 400  # the annual report a quarterly one is set against: filed this recently
USUAL_YEARS = 3  # a quarter is set against the same quarter of this many years before
MIN_COMPANIES = 10  # companies adding to a theme in the latest quarter for it to be ranked
EXAMPLES = 3
COLUMNS = ["cik", "accession", "filed", "period", "mdna", "risk", "build"]
NEW_COLUMNS = ["cik", "accession", "filed", "passage", "words", "closest", "text"]
_WORDS = re.compile(r"[a-z0-9]+")
DONE_COLUMNS = ["cik", "accession", "filed", "compared", "passages", "candidates", "new",
                "build"]


def folder(root: Path) -> Path:
    """The quarterly corpus on the NAS, beside the annual one."""
    return root / "quarterly"


def local(data_dir: Path) -> Path:
    """What is kept of it on the server's own disk."""
    return trends.folder(data_dir) / "quarterly"


def _part(out: Path, kind: str, shard: int, ext: str = "parquet") -> Path:
    return out / kind / f"shard-{shard:02d}.{ext}"


def quarter(dates) -> pd.Series:
    """The calendar quarter each date is in: 2025Q3."""
    return pd.to_datetime(pd.Series(dates)).dt.to_period("Q").astype(str)


# ---------------------------------------------------------------- fetching


def fetch(root: Path, universe: pd.DataFrame, edgar: Edgar, since: str = corpus.FULL_SINCE,
          limit: int | None = None, progress=None) -> dict:
    """Download every quarterly report not held yet, for the companies in `universe`
    and under the earlier SEC numbers the annual corpus found for them (earlier.json).
    Resumes as the annual fetch does; each report gets its company's ticker of today."""
    held = folder(root)
    got = corpus.fetch(held, universe, edgar, since, limit=limit, progress=progress,
                       forms=QUARTERLY)
    earlier = corpus.earlier_found(root)
    more = (corpus.fetch_earlier(held, earlier, edgar, since, forms=QUARTERLY)
            if len(earlier) and limit is None else {"added": 0, "failed": []})
    renamed = corpus.retick(held, universe)
    return {"reports": len(corpus.index(held)), "added": more["added"], "renamed": renamed,
            "failed": got["failed"] + more["failed"]}


# ---------------------------------------------------------------- reading


def read(root: Path, cik: int, accession: str) -> dict:
    """What is kept of one quarterly report (`root` is the annual corpus): its
    discussion in lower case, and its risk factors as written ("" for none)."""
    with gzip.open(corpus.raw_path(folder(root), cik, accession), "rb") as fh:
        found = texts.quarterly_sections(texts.to_text(fh.read()))
    return {"mdna": trends.tidy(found["mdna"]), "risk": found["risk"]}


def _empty(columns, ints=("cik", "build")) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="int64" if c in ints else object)
                         for c in columns})


def _gather_shard(job) -> dict:
    """Read the reports of one part's companies that it doesn't hold yet."""
    root, out, shard, reports = Path(job[0]), Path(job[1]), job[2], job[3]
    file = _part(out, "text", shard)
    held = pd.read_parquet(file) if file.exists() else _empty(COLUMNS)
    held = held[held["build"] == BUILD]
    have = set(held["accession"])
    todo = [r for r in reports if r["accession"] not in have]
    rows, unreadable, in_a_row, gave_up, read_now = [], [], 0, False, 0

    def save():
        nonlocal held, rows
        if rows:
            held = pd.concat([held, pd.DataFrame(rows, columns=COLUMNS)], ignore_index=True)
            rows = []
            file.parent.mkdir(parents=True, exist_ok=True)
            trends._write(held, file)

    for r in todo:
        try:
            got = corpus.patiently(lambda r=r: read(root, r["cik"], r["accession"]),
                                   trends.RETRIES)
            in_a_row = 0
        except Exception as exc:  # one damaged report says nothing; many, that the NAS went
            unreadable.append(f"{r['ticker']} {r['accession']}: {type(exc).__name__}: "
                              f"{str(exc)[:120]}")
            in_a_row += 1
            if in_a_row >= trends.GIVE_UP_AFTER:
                gave_up = True
                break
            continue
        rows.append({"cik": int(r["cik"]), "accession": r["accession"], "filed": r["filed"],
                     "period": r["period"], **got, "build": BUILD})
        read_now += 1
        if len(rows) >= SAVE_EVERY:
            save()
    save()
    return {"held": len(held), "read": read_now, "unreadable": unreadable, "gave_up": gave_up}


def gather(root: Path, data_dir: Path, workers: int | None = None, progress=None) -> dict:
    """Read every quarterly report not read before. Those that can't be read are left
    for the next run; more than trends.MAX_UNREADABLE of them, or the NAS going away,
    is a ValueError, after what was read has been kept."""
    reports = corpus.index(folder(root))
    shards: dict[int, list] = {k: [] for k in range(SHARDS)}
    for r in reports.itertuples():
        shards[int(r.cik) % SHARDS].append(
            {"cik": int(r.cik), "accession": r.accession, "ticker": r.ticker,
             "filed": str(pd.Timestamp(r.filed).date()),
             "period": None if pd.isna(r.period) or not r.period else str(r.period)[:10]})
    out = local(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(str(root), str(out), shard, rows) for shard, rows in shards.items() if rows]
    workers = workers or min(trends.WORKERS, os.cpu_count() or 1)
    held = read_now = gave_up = done = 0
    unreadable: list[str] = []
    if workers == 1:
        results = map(_gather_shard, jobs)
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        results = pool.map(_gather_shard, jobs)
    for result in results:
        held += result["held"]
        read_now += result["read"]
        unreadable += result["unreadable"]
        gave_up += int(result["gave_up"])
        done += 1
        if progress:
            progress(done, len(jobs))
    if workers != 1:
        pool.shutdown()
    if gave_up or len(unreadable) > trends.MAX_UNREADABLE * max(len(reports), 1):
        raise ValueError(
            f"{len(unreadable):,} quarterly reports couldn't be read"
            + (" and the NAS stopped answering" if gave_up else "")
            + f"; the {read_now:,} read are kept, so running it again carries on. The first: "
            + "; ".join(unreadable[:3]))
    built = {"reports": held, "read": read_now, "unreadable": len(unreadable),
             "problems": unreadable[:20], "build": BUILD,
             "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "text.json").write_text(json.dumps(built, indent=1))
    return built


# ---------------------------------------------------------------- what is newly said


def words(text: str) -> list[str]:
    """A text's words, in lower case, without the punctuation."""
    return _WORDS.findall(text.lower())


def _runs(words: list[str]) -> set[str]:
    """A passage's runs of SHINGLE words (one run, if it is shorter)."""
    if len(words) < SHINGLE:
        return {" ".join(words)} if words else set()
    return {" ".join(words[k : k + SHINGLE]) for k in range(len(words) - SHINGLE + 1)}


def said_before(passage: str, before: set[str]) -> float:
    """The share of a passage's runs of words found in what was said before."""
    runs = _runs(words(passage))
    return len(runs & before) / len(runs) if runs else 1.0


def _annual_vectors(root: Path, cik: int, accession: str) -> np.ndarray | None:
    """An annual report's risk passage vectors (embed.py), if they were made."""
    file = root / "vectors" / f"{int(cik):010d}" / f"{accession}.npz"

    def load():
        try:
            with np.load(file) as saved:
                return saved["vectors"].astype(np.float32)
        except FileNotFoundError:
            return None

    return corpus.patiently(load, trends.RETRIES)


def _judge_shard(root: Path, data_dir: Path, shard: int, encode) -> dict:
    out = local(data_dir)
    text_file = _part(out, "text", shard)
    if not text_file.exists():
        return Counter()
    mine = pd.read_parquet(text_file, columns=["cik", "accession", "filed", "risk", "build"])
    mine = mine[mine["build"] == BUILD].drop(columns="build")
    mine["filed"] = pd.to_datetime(mine["filed"])
    done_file = _part(out, "done", shard)
    done = pd.read_parquet(done_file) if done_file.exists() else _empty(DONE_COLUMNS)
    done = done[done["build"] == JUDGED]
    pending = mine[~mine["accession"].isin(set(done["accession"]))]
    if pending.empty:
        return Counter()
    annual_file = trends.folder(data_dir) / "text" / f"shard-{shard:02d}.parquet"
    annual = (pd.read_parquet(annual_file, columns=["cik", "accession", "filed", "risk"])
              if annual_file.exists() else pd.DataFrame(columns=["cik", "accession", "filed",
                                                                 "risk"]))
    annual["filed"] = pd.to_datetime(annual["filed"])
    annual = annual[annual["risk"] != ""]
    new_file, vector_file = _part(out, "new", shard), _part(out, "new", shard, "npy")
    if new_file.exists() and vector_file.exists():
        held = pd.read_parquet(new_file)
        held_vectors = np.load(vector_file).astype(np.float32)
        keep = held["accession"].isin(set(done["accession"])).to_numpy()
        held, held_vectors = held[keep].reset_index(drop=True), held_vectors[keep]
    else:
        held, held_vectors = _empty(NEW_COLUMNS, ("cik", "passage", "words")), None
    held["filed"] = pd.to_datetime(held["filed"])

    # By wording first: most of what a quarterly report repeats, it repeats word for word.
    plans, wanted, runs_of = [], [], {}

    def runs(accession: str, written: str) -> set[str]:
        if accession not in runs_of:
            runs_of[accession] = _runs(words(written))
        return runs_of[accession]

    reports_of = dict(iter(mine.sort_values("filed").groupby("cik")))
    annual_of = dict(iter(annual.sort_values("filed").groupby("cik")))
    for r in pending.sort_values(["cik", "filed"]).itertuples():
        theirs = annual_of.get(r.cik)
        ref = None
        if theirs is not None:
            before = theirs[(theirs["filed"] < r.filed)
                            & (theirs["filed"] >= r.filed - pd.Timedelta(days=REFERENCE_DAYS))]
            ref = before.iloc[-1] if len(before) else None
        if ref is None:
            plans.append((r, None, [], []))
            continue
        said = set(runs(ref["accession"], ref["risk"]))
        earlier = reports_of[r.cik]
        earlier = earlier[(earlier["filed"] >= ref["filed"]) & (earlier["filed"] < r.filed)]
        for e in earlier.itertuples():
            if e.risk:
                said |= runs(e.accession, e.risk)
        passages = texts.passages(r.risk)[:MAX_PASSAGES] if r.risk else []
        picked = [k for k, p in enumerate(passages) if said_before(p, said) < SAID]
        plans.append((r, ref, passages, picked))
        wanted.extend(passages[k] for k in picked)

    # Then by meaning, against the annual report and what the year's quarters added.
    vectors = encode(wanted) if wanted else None
    added: dict[int, list] = {}
    for row, vector in zip(held.itertuples(), held_vectors if held_vectors is not None else []):
        added.setdefault(row.cik, []).append((row.filed, vector))
    annual_vectors, new_rows, new_vectors, done_rows = {}, [], [], []
    offset, totals = 0, Counter()
    for r, ref, passages, picked in plans:
        totals["reports"] += 1
        if ref is None:
            done_rows.append({"cik": int(r.cik), "accession": r.accession, "filed": r.filed,
                              "compared": False, "passages": 0, "candidates": 0, "new": 0,
                              "build": JUDGED})
            continue
        totals["compared"] += 1
        totals["with_risk"] += bool(passages)
        found = 0
        if picked:
            these = vectors[offset : offset + len(picked)]
            offset += len(picked)
            if ref["accession"] not in annual_vectors:
                annual_vectors[ref["accession"]] = _annual_vectors(root, r.cik, ref["accession"])
            against = [v for v in [annual_vectors[ref["accession"]]] if v is not None and len(v)]
            prior = [v for filed, v in added.get(r.cik, []) if ref["filed"] <= filed < r.filed]
            if prior:
                against.append(np.vstack(prior))
            closest = ((these @ np.vstack(against).T).max(axis=1) if against
                       else np.zeros(len(picked), dtype=np.float32))
            for j, k in enumerate(picked):
                if closest[j] < CLOSE:
                    new_rows.append({"cik": int(r.cik), "accession": r.accession,
                                     "filed": r.filed, "passage": int(k),
                                     "words": len(passages[k].split()),
                                     "closest": float(closest[j]), "text": passages[k]})
                    new_vectors.append(these[j])
                    added.setdefault(r.cik, []).append((r.filed, these[j]))
                    found += 1
        totals["candidates"] += len(picked)
        totals["new"] += found
        done_rows.append({"cik": int(r.cik), "accession": r.accession, "filed": r.filed,
                          "compared": True, "passages": len(passages),
                          "candidates": len(picked), "new": found, "build": JUDGED})
    if new_rows:
        held = pd.concat([held, pd.DataFrame(new_rows, columns=NEW_COLUMNS)], ignore_index=True)
        stacked = np.vstack(new_vectors).astype(np.float16)
        held_vectors = (stacked if held_vectors is None or not len(held_vectors)
                        else np.vstack([held_vectors.astype(np.float16), stacked]))
    if len(held):
        held["filed"] = pd.to_datetime(held["filed"]).dt.date
        new_file.parent.mkdir(parents=True, exist_ok=True)
        trends._write(held, new_file)
        tmp = new_file.parent / f"shard-{shard:02d}.{os.getpid()}.tmp.npy"
        np.save(tmp, np.asarray(held_vectors, dtype=np.float16))
        os.replace(tmp, vector_file)
    done = pd.concat([done, pd.DataFrame(done_rows, columns=DONE_COLUMNS)], ignore_index=True)
    done["filed"] = pd.to_datetime(done["filed"]).dt.date
    done_file.parent.mkdir(parents=True, exist_ok=True)
    trends._write(done, done_file)
    return totals


def newly_said(root: Path, data_dir: Path, encode, progress=None) -> dict:
    """Judge every quarterly report not judged before: which of its risk passages are
    new since the company's latest annual report. Needs the annual index
    (trends.build) and, on the NAS, the annual reports' passage vectors (embed.run);
    `encode` is the same model's (embed.encoder). A report judged is not judged again."""
    trends._need(data_dir)
    totals = Counter()
    for shard in range(SHARDS):
        totals.update(_judge_shard(root, data_dir, shard, encode))
        if progress:
            progress(shard + 1, SHARDS)
    out = {k: int(totals[k]) for k in ("reports", "compared", "with_risk", "candidates", "new")}
    (local(data_dir) / "judged.json").write_text(json.dumps(
        {**out, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=1))
    return out


def _glob(data_dir: Path, kind: str) -> str:
    return (local(data_dir) / kind / "shard-*.parquet").as_posix()


def _read_all(data_dir: Path, kind: str, columns=None) -> pd.DataFrame:
    frames = [pd.read_parquet(f, columns=columns)
              for f in sorted((local(data_dir) / kind).glob("shard-*.parquet"))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


def new_passages(data_dir: Path, columns=("cik", "accession", "filed", "passage", "text")
                 ) -> tuple[pd.DataFrame, np.ndarray]:
    """The risk passages quarterly reports added, and their vectors, in the same order."""
    frames, vectors = [], []
    for file in sorted((local(data_dir) / "new").glob("shard-*.parquet")):
        frames.append(pd.read_parquet(file, columns=list(columns)))
        vectors.append(np.load(file.with_suffix(".npy")).astype(np.float32))
    if not frames:
        return pd.DataFrame(columns=list(columns)), np.zeros((0, 1), dtype=np.float32)
    x = np.vstack(vectors)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    out = pd.concat(frames, ignore_index=True)
    out["filed"] = pd.to_datetime(out["filed"])
    return out, x


# ---------------------------------------------------------------- themes by quarter


def build_themes(data_dir: Path) -> dict:
    """Put each added passage in the nearest of the annual reports' themes, and count
    the companies adding to each theme every quarter, as a share of the companies
    whose quarterly report could be set against an annual one that quarter."""
    held = trends.themes(data_dir)
    centres = np.load(trends.folder(data_dir) / "themes" / "centres.npy").astype(np.float32)
    passages, x = new_passages(data_dir)
    done = _read_all(data_dir, "done", ["cik", "filed", "compared"])
    if done.empty:
        raise ValueError("no quarterly report has been judged yet: run `cg filings quarterly "
                         "--build` on the server")
    done = done[done["compared"].astype(bool)]
    total = done.assign(quarter=quarter(done["filed"])).groupby("quarter")["cik"].nunique()
    if len(x) and x.shape[1] != centres.shape[1]:
        raise ValueError("the quarterly passages and the themes were made by different "
                         "models: judge the quarterly reports again")
    labels = np.zeros(len(x), dtype=np.int32)
    close = np.zeros(len(x), dtype=np.float32)
    for start in range(0, len(x), 100_000):
        scores = x[start : start + 100_000] @ centres.T
        labels[start : start + 100_000] = scores.argmax(axis=1)
        close[start : start + 100_000] = scores.max(axis=1)
    members = passages.drop(columns="text").assign(
        theme=labels, close=close, quarter=quarter(passages["filed"]).to_numpy())
    counts = (members.groupby(["theme", "quarter"])["cik"].nunique().rename("companies")
              .reset_index())
    counts["share"] = counts["companies"] / counts["quarter"].map(total)
    out = local(data_dir)
    trends._write(counts, out / "themes.parquet")
    trends._write(members.assign(filed=members["filed"].dt.date), out / "members.parquet")
    trends._write(total.rename("companies").reset_index(), out / "compared.parquet")
    built = {"passages": int(len(members)), "quarters": int(len(total)),
             "latest": str(total.index.max()) if len(total) else None,
             "themes": held.meta.get("id"),
             "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "themes.json").write_text(json.dumps(built, indent=1))
    return built


def current(data_dir: Path) -> bool:
    """Whether the counts by quarter were made from the themes as they now are."""
    try:
        built = json.loads((local(data_dir) / "themes.json").read_text())
        return built.get("themes") == trends.themes(data_dir).meta.get("id")
    except (OSError, ValueError):
        return False


class Quarters:
    """The themes counted quarter by quarter."""

    def __init__(self, data_dir: Path):
        out = local(data_dir)
        try:
            self.meta = json.loads((out / "themes.json").read_text())
        except (OSError, ValueError):
            raise ValueError("the quarterly reports' risks haven't been counted yet: run "
                             "`cg filings quarterly --build` on the server") from None
        self.data_dir = data_dir
        self.counts = pd.read_parquet(out / "themes.parquet")
        self.compared = pd.read_parquet(out / "compared.parquet").set_index("quarter")[
            "companies"]
        self.members = pd.read_parquet(out / "members.parquet")
        self.members["filed"] = pd.to_datetime(self.members["filed"])

    @property
    def latest(self) -> str:
        return self.meta["latest"]

    def usual_quarters(self, at: str | None = None) -> list[str]:
        """The same quarter in each of the USUAL_YEARS years before."""
        period = pd.Period(at or self.latest, freq="Q")
        return [str(period - 4 * k) for k in range(1, USUAL_YEARS + 1)]

    def spreading(self, held: trends.Themes, fading: bool = False) -> pd.DataFrame:
        """Themes ranked by how far the share of companies adding to them in the latest
        quarter stands above (or below) the same quarter in the years before."""
        wide = self.counts.pivot(index="theme", columns="quarter", values="share").fillna(0.0)
        count = self.counts.pivot(index="theme", columns="quarter",
                                  values="companies").fillna(0)
        latest = self.latest
        before = [q for q in self.usual_quarters() if q in wide.columns]
        last = str(pd.Period(latest, freq="Q") - 1)
        t = held.table[["theme", "name", "title"]].set_index("theme")
        t = t.assign(
            share=wide.get(latest, pd.Series(dtype=float)).reindex(t.index).fillna(0.0),
            usual=(wide[before].mean(axis=1) if before else pd.Series(0.0, index=wide.index))
            .reindex(t.index).fillna(0.0),
            last_quarter=wide.get(last, pd.Series(dtype=float)).reindex(t.index).fillna(0.0),
            companies=count.get(latest, pd.Series(dtype=float)).reindex(t.index).fillna(0)
            .astype(int))
        t["change"] = t["share"] - t["usual"]
        t = t.reset_index()
        if fading:
            return t[t["usual"] > 0].sort_values("change").reset_index(drop=True)
        return t[t["companies"] >= MIN_COMPANIES].sort_values(
            "change", ascending=False).reset_index(drop=True)

    def theme(self, number: int) -> dict:
        """One theme by quarter (every quarter with reports to compare, none added being
        none), and the passages most typical of it in the latest one."""
        quarters = (self.counts[self.counts["theme"] == number].set_index("quarter")
                    .reindex(self.compared.index).fillna({"companies": 0, "share": 0.0})
                    .rename_axis("quarter").reset_index()[["quarter", "companies", "share"]])
        quarters["companies"] = quarters["companies"].astype(int)
        latest = self.members[(self.members["theme"] == number)
                              & (self.members["quarter"] == self.latest)]
        top = latest.sort_values("close", ascending=False).drop_duplicates("cik").head(EXAMPLES)
        return {"quarters": quarters.sort_values("quarter").reset_index(drop=True),
                "examples": _texts(self.data_dir, top)}


def _texts(data_dir: Path, rows: pd.DataFrame) -> list[dict]:
    """The text of some added passages (cik, accession, passage, filed)."""
    if rows.empty:
        return []
    con = duckdb.connect()
    try:
        con.register("wanted", rows[["accession", "passage"]])
        found = con.execute(
            f"SELECT n.accession, n.passage, n.text FROM read_parquet('{_glob(data_dir, 'new')}')"
            " n JOIN wanted USING (accession, passage)").df()
    finally:
        con.close()
    text = {(r.accession, r.passage): r.text for r in found.itertuples()}
    return [{"cik": int(r.cik), "filed": str(r.filed.date()),
             "text": text.get((r.accession, r.passage), "")} for r in rows.itertuples()]


# ---------------------------------------------------------------- a phrase by quarter


def phrase(data_dir: Path, wanted: str) -> pd.DataFrame:
    """Each filing quarter: the companies whose report of the quarter has a discussion
    (the quarterly report's, or the annual report's in the quarter it was filed), how
    many of them use the phrase, and the share."""
    trends._need(data_dir)
    if not (local(data_dir) / "text").exists():
        raise ValueError("the quarterly reports haven't been read yet: run `cg filings "
                         "quarterly --build` on the server")
    regex = trends.pattern(wanted)
    con = duckdb.connect()
    try:
        rows = con.execute(
            f"SELECT cik, filed, regexp_matches(mdna, $pattern) AS hit "
            f"FROM read_parquet('{trends._glob(data_dir, 'text')}') WHERE mdna <> '' "
            f"UNION ALL SELECT cik, filed, regexp_matches(mdna, $pattern) AS hit "
            f"FROM read_parquet('{_glob(data_dir, 'text')}') WHERE mdna <> '' AND build = $build",
            {"pattern": regex, "build": BUILD}).df()
    finally:
        con.close()
    rows["quarter"] = quarter(rows["filed"]).to_numpy()
    each = rows.groupby(["quarter", "cik"])["hit"].any().reset_index()
    out = each.groupby("quarter").agg(companies=("cik", "size"), using=("hit", "sum"))
    out["using"] = out["using"].astype(int)
    out["share"] = out["using"] / out["companies"]
    return out.reset_index()


def status(data_dir: Path) -> dict:
    """What has been done, for `cg filings quarterly` and the status line."""
    out = {}
    for name in ("text", "judged", "themes"):
        try:
            out[name] = json.loads((local(data_dir) / f"{name}.json").read_text())
        except (OSError, ValueError):
            out[name] = None
    return out
