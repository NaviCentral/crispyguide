"""Companies connected by what their annual reports say.

From each company's latest report in the local index (filings/trends.py), its risk
factors and management's discussion:

- Who reads alike. Each report becomes the words that set it apart (rare across
  reports, frequent in this one), and two companies are alike as far as those words
  overlap. A company's closest readers-alike are usually its industry; when they
  are mostly another sector, the official label is hiding what it does.
- Who names whom. Another company's name in a report is a customer, a supplier, a
  rival or a partner. It counts where it is written as a name: with capitals, in
  running text, and not as part of a longer name ("Vertex Pharmaceuticals" is not
  Vertex, "First Bancorp" is not The Bancorp). The index keeps lower case only, so
  for this each company's latest report is read again from the corpus, as written.
  A company whose name is mostly used as ordinary words ("Waste Management",
  "Root") counts only where it is written out with its legal ending ("Root, Inc.").

Who reads alike comes from the risk and discussion sections. Who names whom also
reads the description of the business, where most customers and competitors are
named, once customers.gather has kept it. The wording matches are not hand-checked.

Kept under <data dir>/filings/kinship/.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import trends

PEERS = 10  # readers-alike kept for each company
MIN_REPORTS = 5  # a word in fewer reports than this says nothing general
MAX_SHARE = 0.20  # a word in more of the reports than this is everyone's
PROPER = 0.6  # of the places a name's words appear, the share where they must be a name
NAME_SHARE = 0.10  # a name in more of the reports than this is everyone's, not a link
MIN_WORDS = 400  # a report with less text than this isn't compared
STALE_YEARS = 3  # a company whose latest report is older than this is left out
READERS = 4  # reports read from the corpus at once: the NAS serves no more
_TOKEN = re.compile(r"[a-z0-9&]+")
_WORD = re.compile(r"[A-Za-z0-9&]+")
_END = re.compile(r"[.!?:;]\s|[\u2022\u00b7]")  # what a sentence or a list item ends with
_LEGAL = frozenset("""inc incorporated corp corporation co company ltd limited plc lp llc sa
nv ag se""".split())
_SUFFIXES = _LEGAL | frozenset("""companies holdings holding group trust the of and class
common stock shares fund partners partnership international industries enterprises worldwide
global com""".split())
_LINKS = frozenset("a an and as at by for from in of on or the to with".split())
_SMALL = _LINKS | {"com"}  # words of a name that are written small: "Bank of America"
_KINDS = {"word": 0, "name": 1, "formal": 2, "leading": 3, "capitals": 4}
RARELY_A_WORD = 0.1  # a word in small letters in fewer of its places than this is a name's


def folder(data_dir: Path) -> Path:
    return trends.folder(data_dir) / "kinship"


def latest(data_dir: Path) -> pd.DataFrame:
    """Each company's latest report in the index, if recent: ticker, cik, accession,
    filed, text."""
    held = trends._need(data_dir)
    since = pd.Timestamp(held["stamp"]["latest"]) - pd.DateOffset(years=STALE_YEARS)
    con = duckdb.connect()
    try:
        rows = con.execute(
            "SELECT cik, arg_max(ticker, filed) AS ticker, "
            "arg_max(accession, filed) AS accession, max(filed) AS filed, "
            "arg_max(risk || ' ' || mdna, filed) AS text "
            f"FROM read_parquet('{trends._glob(data_dir, 'text')}') GROUP BY cik "
            "HAVING max(filed) >= $since", {"since": since.date()}).df()
    finally:
        con.close()
    rows["filed"] = pd.to_datetime(rows["filed"])
    return rows.sort_values("ticker", ignore_index=True)


def name_tokens(name: str, legal_only: bool = False) -> tuple[str, ...]:
    """A company's name as the words a report would use for it: "EXXON MOBIL CORP" is
    exxon mobil. With `legal_only` nothing goes but the legal ending: "LIBERTY GLOBAL
    LTD" is liberty global, where the short form is liberty."""
    drop = _LEGAL if legal_only else _SUFFIXES
    tokens = _TOKEN.findall(name.lower().replace("'", "").replace(".", ""))
    while tokens:
        if len(tokens) >= 2 and tokens[-2] == "class":  # "class a"
            del tokens[-2:]
        elif tokens[-1] in drop or tokens[-1] == "&":
            tokens.pop()
        else:
            break
    while tokens and tokens[0] == "the":
        tokens.pop(0)
    return tuple(tokens[: 6 if legal_only else 4])


def alike(counts: list[Counter], peers: int = PEERS) -> tuple[np.ndarray, np.ndarray]:
    """For each report, the rows of the `peers` reports most like it in distinctive
    words, and how alike (0 to 1)."""
    from scipy import sparse

    n = len(counts)
    spread = Counter()
    for count in counts:
        spread.update(count.keys())
    least, most = min(MIN_REPORTS, max(n // 4, 1)), max(MAX_SHARE * n, 2)
    words = {w: k for k, w in enumerate(sorted(
        w for w, d in spread.items() if least <= d <= most and len(w) >= 3 and w.isalpha()))}
    rows, columns, values = [], [], []
    for row, count in enumerate(counts):
        for word, times in count.items():
            column = words.get(word)
            if column is not None:
                rows.append(row)
                columns.append(column)
                values.append((1 + math.log(times)) * math.log(n / spread[word]))
    x = sparse.csr_matrix((values, (rows, columns)), shape=(n, max(len(words), 1)),
                          dtype=np.float32)
    size = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    x = sparse.diags(1 / np.where(size > 0, size, 1.0)) @ x
    keep = min(peers, n - 1)
    near = np.zeros((n, keep), dtype=np.int32)
    close = np.zeros((n, keep), dtype=np.float32)
    for start in range(0, n, 500):
        scores = (x[start : start + 500] @ x.T).toarray()
        scores[np.arange(len(scores)), np.arange(start, start + len(scores))] = -1  # not itself
        top = np.argsort(-scores, axis=1)[:, :keep]
        near[start : start + len(scores)] = top
        close[start : start + len(scores)] = np.take_along_axis(scores, top, axis=1)
    return near, close


def originals(root: Path, reports: pd.DataFrame, data_dir: Path | None = None) -> list[str]:
    """Each report's risk factors and discussion as they were written, capitals and
    all, from the corpus, and its description of the business where that has been
    kept under `data_dir` (customers.gather). A report that can't be read stops the
    building: an OSError."""
    from concurrent.futures import ThreadPoolExecutor

    from . import customers

    business = customers.business_texts(data_dir, reports["accession"]) if data_dir else {}

    def read(row) -> str:
        parts = trends._read(root, int(row.cik), row.accession)
        return "\n\n".join([parts["risk"], parts["mdna"], business.get(row.accession, "")])

    with ThreadPoolExecutor(READERS) as pool:
        return list(pool.map(read, reports.itertuples()))


def _split(text: str) -> tuple[list[str], list[str], list[str]]:
    """A text's words as written, the same in lower case, and what stands before each."""
    words, gaps, end = [], [], 0
    for found in _WORD.finditer(text):
        gaps.append(text[end : found.start()])
        words.append(found.group())
        end = found.end()
    return words, [w.lower() for w in words], gaps


def _lettered(word: str) -> bool:
    return any(c.isalpha() for c in word)


def _capital(word: str) -> bool:
    """Whether a word begins with a capital. "&" and "66" pass: they have no letters."""
    for c in word:
        if c.isalpha():
            return c.isupper()
    return True


def _runs_on(words: list[str], gaps: list[str], at: int) -> bool:
    """Whether a word follows the one before with only a space between, or the full
    stop of an initial ("U.S. Bancorp"): the two could be one name."""
    gap = gaps[at]
    return at > 0 and (gap.isspace() or (gap.strip() == "." and len(words[at - 1]) <= 2))


def _opens(gaps: list[str], at: int) -> bool:
    """Whether a word opens a sentence or a line, where any word has a capital."""
    return at == 0 or "\n" in gaps[at] or bool(_END.search(gaps[at]))


def _written(words: list[str], lower: list[str], gaps: list[str], at: int, size: int,
             small: set[str] | frozenset[str] = frozenset()) -> str | None:
    """How a name's words are written at one place. "name": as a name, standing alone
    ("capitals" if wholly in capitals). "formal": with a legal ending after ("Root,
    Inc."). "leading": at the head of a longer name ("Vertex Pharmaceuticals",
    "JPMorgan Chase Bank"). "word": as ordinary words, or after another name's word
    ("First Bancorp"). None where it can't be told: a line of capitals, or one word
    opening a sentence. `small` holds the words the report somewhere writes small: one
    of those opening a sentence before the name ("While Apple") is no part of it."""
    end = at + size
    if any(len(gaps[k]) > 2 for k in range(at + 1, end)):
        return None  # the words are there, but not together
    own = [w for w, low in zip(words[at:end], lower[at:end]) if low not in _SMALL]
    if not all(_capital(w) for w in own):
        return "word"
    shouted = all(w.isupper() for w in own if _lettered(w)) and any(
        sum(c.isalpha() for c in w) > 1 for w in own)
    if shouted:
        around = words[max(at - 3, 0) : at] + words[end : end + 3]
        if sum(w.isupper() and len(w) >= 3 and w.lower() not in _LEGAL for w in around) >= 2:
            return None  # a heading in capitals
    before = at - 1
    if before >= 1 and lower[before] == "s" and gaps[before] in ("'", "\u2019"):
        before -= 1  # "People's Bancorp": the word before is People
    elif (before >= 1 and not _lettered(words[before]) and words[before] != "&"
          and _runs_on(words, gaps, before)):
        before -= 1  # "Centre 1 Bancorp"
    if (at > 0 and _runs_on(words, gaps, at) and lower[before] not in _LINKS
            and _lettered(words[before]) and _capital(words[before])
            and not (_opens(gaps, before) and lower[before] in small)):
        return "word"
    if end < len(words):
        after = words[end]
        if lower[end] in _LEGAL and len(gaps[end]) <= 2 and _capital(after):
            return "formal"
        if (lower[end] in ("&", "and") and end + 1 < len(words) and lower[end + 1] in _LEGAL
                and _capital(words[end + 1]) and len(gaps[end]) <= 2
                and len(gaps[end + 1]) <= 2):
            return "formal"  # "Merck & Co.", "Eli Lilly and Company"
        if size == 1 and _opens(gaps, at):
            return None
        if (_runs_on(words, gaps, end) and lower[end] not in _LINKS and _lettered(after)
                and _capital(after)):
            return "leading"
    elif size == 1 and _opens(gaps, at):
        return None
    return "capitals" if shouted else "name"


def named(texts: list[str], names: dict[str, str],
          tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Which reports name which companies. `texts` holds each report as written,
    `tickers` whose report each is, `names` each company's name. Returns the links
    (ticker, names, times, sure) and how each company's name was looked for (ticker,
    written, how, seen, proper).

    A company is looked for by its short name ("liberty"), failing that by its name
    less the legal ending ("liberty global"), and failing that only where the name is
    followed by a legal ending ("Root, Inc."). A form fails when two companies share
    it, or when across the other companies' reports its words are a name in fewer than
    PROPER of the places they appear. A name of several words, one of them never an
    ordinary word ("JPMorgan Chase"), also counts at the head of a longer name
    ("JPMorgan Chase Bank"); other names don't ("Principal Financial Officer").

    A link is sure when the name has several words or the report somewhere writes it
    out ("Chevron Corporation"). One word alone may be something else: "Chevron" is
    also a legal doctrine and "Miami" a city, and nothing in the wording tells."""
    n = len(texts)
    forms = {t: (name_tokens(name), name_tokens(name, legal_only=True))
             for t, name in names.items()}
    owners: dict[tuple[str, ...], set[str]] = {}
    for ticker, pair in forms.items():
        for form in set(pair):
            if any(len(w) >= 2 and w not in _LINKS for w in form):
                owners.setdefault(form, set()).add(ticker)
    by_first: dict[str, list[tuple[str, ...]]] = {}
    for form in owners:
        by_first.setdefault(form[0], []).append(form)
    vocabulary = {w for form in owners for w in form}
    # One reading of each report: where each form's words appear, and how written.
    tallies, small, large = [], Counter(), Counter()
    for text in texts:
        words, lower, gaps = _split(text)
        written_small = {w for w in words if w[0].islower()}
        tally: dict[tuple[str, ...], list[int]] = {}
        for at, word in enumerate(lower):
            if word in vocabulary and not _opens(gaps, at) and _lettered(word):
                (large if _capital(words[at]) else small)[word] += 1
            for form in by_first.get(word, ()):
                size = len(form)
                if size > 1 and tuple(lower[at : at + size]) != form:
                    continue
                kind = _written(words, lower, gaps, at, size, written_small)
                if kind is not None:
                    tally.setdefault(form, [0] * len(_KINDS))[_KINDS[kind]] += 1
        tallies.append(tally)
    # The words of each report's own company's name: there, "Bancorp" is itself.
    mine = [{w for form in forms.get(t, ()) for w in form} for t in tickers]
    # How each company writes its own name: "Snap" is not SNAP, but NVIDIA is Nvidia.
    mixed = {}
    for row, tally in enumerate(tallies):
        for form, (_, name, _, _, capitals) in tally.items():
            if tickers[row] in owners[form] and name + capitals:
                mixed[form] = name > capitals

    def unmistakable(form) -> bool:
        """Several words, one of them (almost) never written small: a name's own word."""
        return len(form) > 1 and any(
            len(w) >= 4 and large[w] and small[w] < RARELY_A_WORD * (small[w] + large[w])
            for w in form if w not in _LINKS)

    def count(form, tally) -> int:
        """The places in a report where a form stands as the company's name."""
        _, name, formal, leading, capitals = tally
        return (name + formal + (leading if unmistakable(form) else 0)
                + (0 if mixed.get(form) else capitals))

    # How each form is used in reports other than its owners'. One word is asked only
    # whether it is a word at all ("Visa Direct" is still Visa's); several words,
    # whether they stand as the name ("Principal Financial Officer" doesn't).
    seen, proper = Counter(), Counter()
    for row, tally in enumerate(tallies):
        for form, counts in tally.items():
            if tickers[row] not in owners[form] and not (len(form) == 1 and form[0] in mine[row]):
                seen[form] += sum(counts)
                proper[form] += count(form, counts) + (
                    counts[_KINDS["leading"]] if len(form) == 1 else 0)
    chosen: dict[str, tuple[tuple[str, ...], str]] = {}
    looked = []
    for ticker, (short, full) in forms.items():
        pick = None
        for form in dict.fromkeys((short, full)):
            if (form in owners and len(owners[form]) == 1
                    and (len(form) > 1 or len(form[0]) >= 4)
                    and proper[form] > 0 and proper[form] >= PROPER * seen[form]):
                pick = (form, "name")
                break
        if pick is None and full in owners and len(owners[full]) == 1:
            pick = (full, "formal")
        if pick:
            chosen[ticker] = pick
        looked.append({"ticker": ticker, "written": " ".join(pick[0] if pick else short),
                       "how": pick[1] if pick else "", "seen": seen[short],
                       "proper": proper[short]})
    longer: dict[str, list[tuple[str, ...]]] = {}
    for form in owners:
        if len(form) > 1:
            longer.setdefault(form[0], []).append(form)
    nothing = [0] * len(_KINDS)
    rows = []
    for row, tally in enumerate(tallies):
        for ticker in {t for form in tally for t in owners[form]} - {tickers[row]}:
            form, how = chosen.get(ticker, ((), ""))
            if not form or (len(form) == 1 and form[0] in mine[row]):
                continue
            counts = tally.get(form, nothing)
            if how == "formal":
                times, sure = counts[_KINDS["formal"]], True
            else:
                # Its own longer name ("PayPal Holdings") is the company too.
                fuller = 0 if unmistakable(form) else sum(
                    count(other, tally[other]) for other in set(forms[ticker])
                    if len(other) > len(form) and other in tally and len(owners[other]) == 1)
                times = count(form, counts) + fuller
                sure = len(form) > 1 or fuller > 0 or counts[_KINDS["formal"]] > 0
                # In a report that writes "Vertex Pharmaceuticals", "Vertex" alone is
                # that company.
                if not sure and any(
                        other in tally and count(other, tally[other])
                        and ticker not in owners[other] for other in longer.get(form[0], ())):
                    continue
            if times:
                rows.append({"ticker": tickers[row], "names": ticker, "times": times,
                             "sure": sure})
    out = pd.DataFrame(rows, columns=["ticker", "names", "times", "sure"]).astype(
        {"times": int, "sure": bool})
    # A name in a great many reports ("Nasdaq") is everyone's, not a link.
    spread = out.groupby("names")["ticker"].nunique()
    common = set(spread[spread > NAME_SHARE * n].index)
    looked = pd.DataFrame(looked, columns=["ticker", "written", "how", "seen", "proper"])
    looked.loc[looked["ticker"].isin(common), "how"] = "everywhere"
    return (out[~out["names"].isin(common)].sort_values(["ticker", "names"], ignore_index=True),
            looked)


def build(root: Path, data_dir: Path, known: pd.DataFrame, progress=None) -> dict:
    """Work out who reads alike, from the local index, and who names whom, from the
    reports as written in the corpus at `root`. `known` gives each ticker's name and
    sector (trends.companies)."""
    reports = latest(data_dir)
    tokens = [_TOKEN.findall(text) for text in reports["text"]]
    reports = reports.drop(columns="text")
    enough = [len(t) >= MIN_WORDS for t in tokens]
    reports, tokens = reports[enough].reset_index(drop=True), [
        t for t, ok in zip(tokens, enough) if ok]
    if len(reports) < 3:
        raise ValueError("too few reports are indexed to compare")
    if progress:
        progress(f"{len(reports):,} companies' latest reports read")
    tickers = reports["ticker"].tolist()
    near, close = alike([Counter(t) for t in tokens])
    sector = reports["ticker"].map(known["sector"]).fillna("Unknown").to_numpy()
    rows = []
    for row in range(len(reports)):
        for rank in range(near.shape[1]):
            other = near[row, rank]
            rows.append({"ticker": tickers[row], "peer": tickers[other], "rank": rank + 1,
                         "alike": float(close[row, rank]), "peer_sector": sector[other]})
    peers = pd.DataFrame(rows)
    # The sector most of a company's readers-alike belong to.
    counted = peers.groupby(["ticker", "peer_sector"]).size().rename("n").reset_index()
    top = counted.sort_values("n", ascending=False).drop_duplicates("ticker").set_index("ticker")
    companies = reports.assign(
        name=reports["ticker"].map(known["name"]), sector=sector,
        reads_like=reports["ticker"].map(top["peer_sector"]),
        reads_like_share=reports["ticker"].map(top["n"]) / near.shape[1],
        closest=close[:, 0])
    if progress:
        progress("readers-alike found")
    try:
        texts = originals(root, reports, data_dir)
    except OSError as exc:
        raise ValueError(f"a report couldn't be read from the corpus at {root} "
                         f"({type(exc).__name__}: {str(exc)[:120]}): is the NAS "
                         "mounted?") from None
    if progress:
        progress("the same reports read as written, from the corpus")
    names = {t: str(known["name"].get(t, "")) for t in tickers}
    mentions, looked = named(texts, names, tickers)
    out = folder(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    trends._write(peers, out / "peers.parquet")
    trends._write(companies, out / "companies.parquet")
    trends._write(mentions, out / "mentions.parquet")
    trends._write(looked, out / "names.parquet")
    from . import customers

    built = {"companies": len(companies), "mentions": len(mentions),
             "with_business": len(customers.business_texts(data_dir, reports["accession"])),
             "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "stamp": trends._need(data_dir)["stamp"], "business": customers.stamp(data_dir)}
    (out / "kinship.json").write_text(json.dumps(built, indent=1))
    return built


def current(data_dir: Path) -> bool:
    """Whether who names whom was worked out with the descriptions of the business
    held now."""
    from . import customers

    try:
        held = json.loads((folder(data_dir) / "kinship.json").read_text())
    except (OSError, ValueError):
        return False
    return held.get("business") == customers.stamp(data_dir)


@dataclass
class Kinship:
    companies: pd.DataFrame  # ticker, cik, filed, name, sector, reads_like, ...
    peers: pd.DataFrame  # ticker, peer, rank, alike, peer_sector
    mentions: pd.DataFrame  # ticker, names (another ticker), times, sure
    names: pd.DataFrame  # ticker, written, how ("name", "formal", "everywhere", ""), ...
    meta: dict


def load(data_dir: Path) -> Kinship:
    out = folder(data_dir)
    try:
        meta = json.loads((out / "kinship.json").read_text())
    except (OSError, ValueError):
        raise ValueError("who reads alike and who names whom hasn't been worked out yet: "
                         "run `cg filings kinship --build` on the server") from None
    try:
        names = pd.read_parquet(out / "names.parquet")
    except OSError:  # built before names were looked for this way
        names = pd.DataFrame(columns=["ticker", "written", "how", "seen", "proper"])
    mentions = pd.read_parquet(out / "mentions.parquet")
    if "sure" not in mentions:
        mentions["sure"] = True
    return Kinship(pd.read_parquet(out / "companies.parquet"),
                   pd.read_parquet(out / "peers.parquet"), mentions, names, meta)


def one(held: Kinship, ticker: str) -> dict:
    """A company's readers-alike, the companies its report names, and those naming it.
    The sure links come first."""
    ticker = ticker.upper()
    row = held.companies[held.companies["ticker"] == ticker]
    if row.empty:
        raise ValueError(f"{ticker} has no recent annual report in the index")
    info = held.companies.set_index("ticker")[["name", "sector"]]

    def described(frame, column):
        return frame.assign(name=frame[column].map(info["name"]),
                            sector=frame[column].map(info["sector"]))

    peers = described(held.peers[held.peers["ticker"] == ticker], "peer")
    order = {"by": ["sure", "times"], "ascending": False}
    names = described(held.mentions[held.mentions["ticker"] == ticker]
                      .sort_values(**order), "names")
    named_by = described(held.mentions[held.mentions["names"] == ticker]
                         .sort_values(**order), "ticker")
    looked = held.names[held.names["ticker"] == ticker]
    return {"row": row.iloc[0].to_dict(),
            "looked": looked.iloc[0].to_dict() if len(looked) else None,
            "peers": peers[["peer", "name", "sector", "alike"]],
            "names": names[["names", "name", "sector", "times", "sure"]],
            "named_by": named_by[["ticker", "name", "sector", "times", "sure"]]}


def unlike_their_sector(held: Kinship, share: float = 0.6) -> pd.DataFrame:
    """Companies most of whose readers-alike belong to another sector."""
    c = held.companies
    odd = c[(c["reads_like"] != c["sector"]) & (c["reads_like_share"] >= share)
            & (c["sector"] != "Unknown") & (c["reads_like"] != "Unknown")]
    return odd.sort_values("reads_like_share", ascending=False)[
        ["ticker", "name", "sector", "reads_like", "reads_like_share"]]


def most_named(held: Kinship, count: int = 30) -> pd.DataFrame:
    """The companies named in the most other companies' reports: `reports` counts the
    sure links, `more` those by one word alone."""
    m = held.mentions
    sure = m[m["sure"]].groupby("names")["ticker"].nunique().rename("reports")
    every = m.groupby("names")["ticker"].nunique().rename("every")
    out = pd.concat([sure, every], axis=1).fillna(0).astype(int)
    out["more"] = out["every"] - out["reports"]
    out = out[out["reports"] > 0].sort_values(["reports", "more"], ascending=False)
    out = out.head(count).rename_axis("names").reset_index()
    info = held.companies.set_index("ticker")[["name", "sector"]]
    return out.assign(name=out["names"].map(info["name"]), sector=out["names"].map(info["sector"]))[
        ["names", "name", "sector", "reports", "more"]]


def describe(held: Kinship, ticker: str) -> list[str]:
    found = one(held, ticker)
    row = found["row"]
    lines = [f"{row['ticker']} ({row['name']}, {row['sector']}), from its annual report filed "
             f"{pd.Timestamp(row['filed']):%Y-%m-%d}: the reports that read most like it are "
             + ", ".join(f"{r.peer} ({r.alike:.2f})" for r in found["peers"].head(6).itertuples())
             + "."]
    if isinstance(row["reads_like"], str) and row["reads_like"] != row["sector"]:
        lines.append(f"{row['reads_like_share']:.0%} of its ten closest are in "
                     f"{row['reads_like']}, not its own sector.")
    def listed(frame, column):
        return ", ".join(f"{getattr(r, column)} ({r.times})"
                         for r in frame.head(12).itertuples())

    names, by = found["names"], found["named_by"]
    if names["sure"].any():
        lines.append("Its report names: " + listed(names[names["sure"]], "names") + ".")
    if (~names["sure"]).any():
        lines.append("By one word alone, which may mean something else: "
                     + listed(names[~names["sure"]], "names") + ".")
    sure, loose = int(by["sure"].sum()), int((~by["sure"]).sum())
    if sure:
        lines.append(f"It is named in {sure:,} other "
                     + ("company's report" if sure == 1 else "companies' reports")
                     + ", most often by: " + listed(by[by["sure"]], "ticker") + ".")
    if loose:
        word = str((found["looked"] or {}).get("written", ""))
        word = word.upper() if "&" in word else word.title()
        lines.append(f"{loose:,} more " + ("report uses" if loose == 1 else "reports use")
                     + f" the word \"{word}\" alone, which may mean something else: "
                     + listed(by[~by["sure"]], "ticker") + ".")
    how = (found["looked"] or {}).get("how")
    if how == "formal":
        lines.append("Its name is mostly used as ordinary words or within other names, so "
                     "another report counts as naming it only where the name is written "
                     "out with its legal ending (Inc, Corp and the like).")
    elif how == "everywhere":
        lines.append("Its name is in so many reports that naming it says nothing: it isn't "
                     "counted.")
    elif how == "":
        lines.append("Its name can't be told from another company's, so who names it isn't "
                     "counted.")
    return lines
