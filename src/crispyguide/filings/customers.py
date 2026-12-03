"""Who sells to whom: the customers annual reports name, and the share of revenue each
brings in.

A company must say which customers bring in 10% or more of its revenue, and many
name them: "Sales to Walmart Inc. accounted for 26% of net sales." Every report in
the corpus is read once (`gather`) for the sentences that may say so (a percentage,
sales or revenue, and the words that go with a customer, wherever in the report
they are), for sentences that may name a supplier, and for its description of the
business (Item 1). They are kept on the server's own disk, a part for every 32nd
company, and a report is never read twice:

    <data dir>/filings/business/shard-NN.parquet

From those sentences come the links (`build`): each company the models could rank
that a report names there, with the share of revenue it gives that company when
the sentence says which share is whose. A company is looked for under every name
it has filed under ("Wal-Mart Stores" before 2018, "Walmart" after), under the
short name the report itself gives it ('General Motors Company ("GM")'), and by
its first word alone where no other listed company's name starts with it
("Costco"). A name more than one company has used goes to the one listed when the
report was filed, or to none. A name that is also an ordinary word (Target,
Regions, Under Armour's "Under") counts only where the report writes it out with
its legal ending somewhere ("Target Corporation") or lists it beside another
company; one inside a longer name ("National Grid", "Coca-Cola European
Partners") doesn't count, nor one whose products are what is sold ("sales of
Microsoft products").

These are a supplier's own account of its largest customers, so a company's
suppliers here are the companies that name it: those that depend on it, not
everyone it buys from. The links are kept under <data dir>/filings/customers/, and
in the lake as customer_links for the test bench. Nothing is checked by hand: each
link carries the sentence it came from.
"""

from __future__ import annotations

import gzip
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from .. import store
from ..sharadar import TableSchema
from . import corpus, kinship, trends
from . import text as texts

BUILD = 1  # raise when what is read from a report changes: every report is read again
LINKS_BUILD = 5  # raise when how links are found changes
SHARDS = trends.SHARDS
WORKERS = trends.WORKERS
SAVE_EVERY = 500  # reports read between saves of a part, so a run cut short loses little
MAX_SENTENCE = 900  # characters: longer is a table run together, not a sentence
TABLE_LINES = 30  # lines kept after a sentence ending in a colon: the table it introduces
TABLE_WORDS = 12  # a line with more words than this is prose again, not the table
MAX_NAME_WORDS = 6
ASSUMED_SHARE = 10.0  # percent: a customer named without a share brings in at least this
STALE_YEARS = kinship.STALE_YEARS  # a company whose latest report is older is left out
EARLY_YEARS = 1.0  # a company counts as listed from this long before its first price
LATE_YEARS = 1.5  # and until this long after its last: a report looks back over a year
WORDY = 0.1  # a name's word written small in more of its places than this is a word too
MIN_SEEN = 5  # places a word must be seen in to be judged
MAX_SHARE_GAP = 300  # characters: a share further from its company than this isn't its
COLUMNS = ["cik", "accession", "filed", "business", "customers", "suppliers", "build"]
LINK_COLUMNS = ["ticker", "cik", "accession", "filed", "customer", "customer_cik", "share",
                "sentence"]

# ---------------------------------------------------------------- reading a report

_STOP = re.compile(r"[.!?;](?=\s+[\"“(]?[A-Z0-9])")
_BEFORE = re.compile(r"([A-Za-z]+)$")
_ABBREVIATIONS = frozenset("""inc corp co ltd llc lp plc no nos mr mrs ms dr st jr sr vs etc
approx fig jan feb mar apr jun jul aug sep sept oct nov dec intl bros dept govt assn""".split())
_PERCENT = re.compile(r"(?<![\d.,])(\d{1,3}(?:\.\d+)?)\s*(?:%|percent\b|per\s+cent\b)", re.I)
_REVENUE = re.compile(r"\b(?:sales|revenues?)\b", re.I)
_CUSTOMER = re.compile(r"customer|client|account(?:s|ed|ing)? for|represent|derived|"
                       r"attributable|comprised|amounted|sales to|revenues? from|"
                       r"purchase[sd]? by", re.I)
_SUPPLIER = re.compile(r"\bsuppl(?:ier|iers|y|ies|ied)\b|\bvendors?\b|\bsole[- ]source|"
                       r"\bsingle[- ]source|\bfoundr(?:y|ies)\b|\bcontract manufactur|"
                       r"\bmanufactured (?:for us|by)\b|\bsourced? from\b|"
                       r"\b(?:purchase[sd]?|buy|bought)\b(?:\s+\S+){0,5}\s+from\b", re.I)
_NAME_INSIDE = re.compile(r"\s(?:[A-Z][a-z]|[A-Z]{2,})")


def sentences(line: str) -> list[str]:
    """A line of a report cut into sentences: not after "Inc." or an initial."""
    out, start = [], 0
    for stop in _STOP.finditer(line):
        word = _BEFORE.search(line, max(start, stop.start() - 20), stop.start())
        if stop.group() == "." and word and (len(word.group(1)) == 1
                                             or word.group(1).lower() in _ABBREVIATIONS):
            continue
        out.append(line[start : stop.end()].strip())
        start = stop.end()
    rest = line[start:].strip()
    if rest:
        out.append(rest)
    return out


def candidates(text: str) -> dict[str, list[str]]:
    """The sentences of a report that may name a customer and its share of revenue,
    and those that may name a supplier, each once. A sentence ending in a colon
    brings the short lines after it: the table it introduces."""
    lines = text.split("\n")
    found: dict[str, list[str]] = {"customers": [], "suppliers": []}
    seen = set()
    for n, line in enumerate(lines):
        for sentence in sentences(line):
            if sentence in seen or len(sentence) > MAX_SENTENCE:
                continue
            seen.add(sentence)
            if (_PERCENT.search(sentence) and _REVENUE.search(sentence)
                    and _CUSTOMER.search(sentence)):
                if sentence.endswith(":"):
                    table = []
                    for later in lines[n + 1 : n + 1 + TABLE_LINES]:
                        if len(later.split()) > TABLE_WORDS:
                            break
                        table.append(later)
                    sentence = " ".join([sentence, *table])[: 2 * MAX_SENTENCE]
                found["customers"].append(sentence)
            elif _SUPPLIER.search(sentence) and _NAME_INSIDE.search(sentence):
                found["suppliers"].append(sentence)
    return found


def read(root: Path, cik: int, accession: str) -> dict:
    """What is kept of one report: its description of the business and the sentences
    that may name customers or suppliers."""
    with gzip.open(corpus.raw_path(root, cik, accession), "rb") as fh:
        text = texts.to_text(fh.read())
    return {"business": texts.business(text), **candidates(text)}


# ---------------------------------------------------------------- the store


def folder(data_dir: Path) -> Path:
    return trends.folder(data_dir) / "business"


def links_folder(data_dir: Path) -> Path:
    return trends.folder(data_dir) / "customers"


def _part(out: Path, shard: int) -> Path:
    return out / f"shard-{shard:02d}.parquet"


def _empty() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="int64" if c in ("cik", "build") else object)
                         for c in COLUMNS})


def _gather_shard(job) -> dict:
    """Read the reports of one part's companies that it doesn't hold yet."""
    root, out, shard, reports = Path(job[0]), Path(job[1]), job[2], job[3]
    file = _part(out, shard)
    held = pd.read_parquet(file) if file.exists() else _empty()
    held = held[held["build"] == BUILD]
    have = set(held["accession"])
    todo = [r for r in reports if r["accession"] not in have]
    rows, unreadable, in_a_row, gave_up, read_now = [], [], 0, False, 0

    def save():
        nonlocal held, rows
        if rows:
            held = pd.concat([held, pd.DataFrame(rows, columns=COLUMNS)], ignore_index=True)
            rows = []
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
                     **got, "build": BUILD})
        read_now += 1
        if len(rows) >= SAVE_EVERY:
            save()
    save()
    return {"held": len(held), "read": read_now, "unreadable": unreadable, "gave_up": gave_up}


def stamp(data_dir: Path) -> dict | None:
    """What the store held when it was last brought up to date."""
    try:
        held = json.loads((folder(data_dir) / "business.json").read_text())
    except (OSError, ValueError):
        return None
    return {"reports": held.get("reports"), "build": held.get("build")}


def gather(root: Path, data_dir: Path, workers: int | None = None, progress=None) -> dict:
    """Read every report in the corpus not read before. Reports that can't be read are
    left for the next run; more than trends.MAX_UNREADABLE of them, or the NAS going
    away, is a ValueError, after what was read has been kept."""
    reports = corpus.index(root)
    shards: dict[int, list] = {k: [] for k in range(SHARDS)}
    for r in reports.itertuples():
        shards[int(r.cik) % SHARDS].append(
            {"cik": int(r.cik), "accession": r.accession, "ticker": r.ticker,
             "filed": str(pd.Timestamp(r.filed).date())})
    out = folder(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(str(root), str(out), shard, rows) for shard, rows in shards.items()]
    workers = workers or min(WORKERS, os.cpu_count() or 1)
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
            progress(done, SHARDS)
    if workers != 1:
        pool.shutdown()
    built = {"reports": held, "read": read_now, "unreadable": len(unreadable),
             "problems": unreadable[:20], "build": BUILD,
             "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if gave_up or len(unreadable) > trends.MAX_UNREADABLE * len(reports):
        raise ValueError(
            f"{len(unreadable):,} reports couldn't be read"
            + (f" and the NAS stopped answering in {gave_up} of {SHARDS} parts" if gave_up
               else "")
            + f"; the {read_now:,} read are kept, so running it again carries on. The first: "
            + "; ".join(unreadable[:3]))
    (out / "business.json").write_text(json.dumps(built, indent=1))
    return built


def business_texts(data_dir: Path, accessions) -> dict[str, str]:
    """The description of the business of each report asked for that has been read."""
    files = sorted(folder(data_dir).glob("shard-*.parquet"))
    wanted = pd.DataFrame({"accession": list(accessions)})
    if not files or wanted.empty:
        return {}
    con = duckdb.connect()
    try:
        con.register("wanted", wanted)
        rows = con.execute(
            f"SELECT b.accession, b.business FROM read_parquet('{folder(data_dir).as_posix()}"
            "/shard-*.parquet') b JOIN wanted USING (accession) WHERE b.build = $build",
            {"build": BUILD}).df()
    finally:
        con.close()
    return dict(zip(rows["accession"], rows["business"].fillna("")))


# ---------------------------------------------------------------- names

# One word on its own that is never taken for a company's name here.
_GENERIC = frozenset("""customer customers client clients company companies corporation
distributor distributors dealer dealers retailer retailers government governments federal
state states united national international global american america americas north south east
west central europe european asia asian pacific china chinese japan japanese canada canadian
mexico mexican india germany german korea korean taiwan brazil latin middle africa segment
segments product products service services sales net revenue revenues total fiscal year years
consolidated operations business group division retail consumer commercial industrial energy
health healthcare medical financial bank capital technology technologies systems solutions
general first new department defense army navy air force medicare medicaid our the we its
other one two three four five ten top largest major direct partners partner holdings trust
power electric gas oil water home office club stores store wholesale online digital network
networks food foods brands brand md us uk eu usa llc lp ceo cfo fda dod cms ice it ai ip na
pc tv hr oem odm ems gpo gpos dot dots rms apac emea
alabama alaska arizona arkansas california colorado connecticut delaware florida georgia
hawaii idaho illinois indiana iowa kansas kentucky louisiana maine maryland massachusetts
michigan minnesota mississippi missouri montana nebraska nevada hampshire jersey york
carolina dakota ohio oklahoma oregon pennsylvania rhode tennessee texas utah vermont virginia
washington wisconsin wyoming atlantic gulf coastal mountain valley river northern southern
eastern western midwest midwestern northeast northwest southeast southwest boston chicago
houston dallas denver atlanta miami phoenix seattle detroit oxford cambridge london paris
tokyo toronto ontario quebec alberta australia england britain british france french italy
spain ireland israel russia singapore""".split())
# A name made only of these is a place: "New York" is not New York & Company.
_PLACES = frozenset("""new york jersey mexico england hampshire orleans san los angeles
francisco diego santa st saint city county great lakes bay area north south east west central
northern southern eastern western""".split()) | (_GENERIC - frozenset(
    """customer customers client clients company companies corporation""".split()))
# Words a sentence can start with before a name: "Including Walmart", "Customer Avnet".
_OPENERS = frozenset("""in during for from including include includes both also additionally
through with of and as at by while since following to the our its their such like namely only
each when whereas although however furthermore moreover then customer customers client clients
distributor distributors""".split())
# What may follow a one-word name without making it another, longer name: "Verizon Wireless".
_DIVISIONS = frozenset("""wireless mobility web services stores store cloud retail pharmaceutical
pharmaceuticals pharmacy health healthcare aerospace defense communications networks
technologies technology usa us america americas international global worldwide enterprise
enterprises energy motor motors automotive commercial semiconductor labs laboratories corporate
federal government supply distribution logistics wholesale club marketplace canada mexico
europe japan china uk""".split())
_LEGAL_WORDS = frozenset("""inc incorporated corp corporation co company companies ltd limited
llc lp plc nv sa ag se holdings holding group trust""".split())
_LINKING = frozenset({"of", "and", "the", "&", "de", "du", "la", "for"})
_TEXT_WORD = re.compile(r"[A-Za-z0-9&](?:[A-Za-z0-9&.'’\-]*[A-Za-z0-9&])?")
_TAKEN_OVER = re.compile(r"\b(?:acqui\w*|merger|merged|divest\w*|spin-?off|spun off|"
                         r"disposition)\b[^.;]{0,90}$", re.I)
# The company's products are what is sold, not the company the sales are to.
_SUPPLIED = re.compile(r"\b(?:(?:sales?|resales?|purchases?|licen[sc]es?) (?:of|in)|"
                       r"pa(?:y|ys|id|ying)(?: to)?|fees? (?:paid )?to|"
                       r"(?:purchase[sd]?|bought|buy) (?:[\w-]+ ){0,4}from|supplied by|"
                       r"manufactured by|licensed from|brands? (?:of|from|such as|including)|"
                       r"products? (?:of|from|such as|including))\s+"
                       r"(?-i:(?:[A-Z][\w&'’.-]*,?\s+(?:and\s+|or\s+)?){0,4})$", re.I)
# Named as a source or a rival, not a customer.
_NOT_A_CUSTOMER = re.compile(r"\b(?:according to|source:|competitors?\b[^.;]{0,40}?\b(?:is|are|"
                             r"include|includes|including|such as))\s+$", re.I)
_BRANDED = re.compile(r"^(?:’s|'s)?(?:[\s-]+(?i:brand|brands|branded)|\s+products)\b")
_LISTED_WITH = re.compile(r"^(?:\s*,?\s*(?:inc|corp|corporation|co|company|ltd|llc)\.?)?"
                          r"\s*,?\s*(?:and\s+|or\s+|&\s+)?(?:the\s+)?$", re.I)
_FORMAL = re.compile(r"([A-Z][\w&'’.-]*)\s*,?\s+(?:Inc|Incorporated|Corp|Corporation|Co|"
                     r"Company|Ltd|Limited|LLC|L\.P|plc|N\.V|S\.A|AG|SE|Holdings)\b")
_PLAIN_WORD = re.compile(r"[A-Za-z][A-Za-z'’\-]*")
_DEFINED = re.compile(r"\(\s*(?:the\s+)?[\"“”']\s*([A-Z][A-Za-z0-9&.'’\- ]{0,30}?)\s*[\"“”']\s*\)"
                      r"|\(\s*([A-Z][A-Z0-9&]{1,7})\s*\)")
_FILLER = re.compile(r"^(?:[\s,]|\b(?:inc|incorporated|corp|corporation|co|company|ltd|limited|"
                     r"llc|lp|l\.p|plc|n\.v|nv|s\.a|sa|ag|se|and|its|their|together|with|"
                     r"subsidiaries|affiliates|affiliated|companies|consolidated)\b\.?)*$", re.I)


def _key(word: str) -> str:
    return re.sub(r"[.'’\-]", "", word.lower())


def _variants(word: str) -> list[str]:
    """A word as a name may end with it: "Lowe's" is lowes or lowe, "Amazon.com" is
    amazoncom or amazon."""
    out = [_key(word)]
    low = word.lower()
    if low.endswith(("'s", "’s")):
        out.append(_key(word[:-2]))
    if "." in word and len(word.split(".")[0]) >= 3:
        out.append(_key(word.split(".")[0]))
    return list(dict.fromkeys(out))


def _capital(word: str) -> bool:
    return word == "&" or word[0].isupper() or word[0].isdigit()


def _within(sentence: str, words, i: int, j: int) -> bool:
    """Whether words i to j are part of a longer name: after a capitalised word that
    doesn't open a phrase ("National Grid", "U.S. Regions"), or, for one word, before
    one that doesn't name a part of the company ("Coca-Cola European Partners", but
    "Verizon Wireless")."""
    if i > 0:
        before, gap = words[i - 1][2], sentence[words[i - 1][1] : words[i][0]]
        runs_on = gap.isspace() or (gap.strip() == "." and ("." in before or len(before) <= 2))
        if (runs_on and len(gap) <= 2 and before[0].isupper()
                and before.lower() not in _OPENERS and before.lower() not in _LINKING):
            return True
    if i == j and j + 1 < len(words):
        after, gap = words[j + 1][2], sentence[words[j][1] : words[j + 1][0]]
        if (gap.isspace() and len(gap) <= 2 and (after[0].isupper() or after[0].isdigit())
                and _key(after) not in _LEGAL_WORDS and after.lower() not in _LINKING
                and _key(after) not in _DIVISIONS):
            return True
    return False


def _forms(name: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """A name as filed ("WAL MART STORES INC /DE/") as a report would write it: short
    (wal mart stores) and with only the legal ending gone."""
    name = name.replace("\\", "/").split("/")[0]
    return kinship.name_tokens(name), kinship.name_tokens(name, legal_only=True)


def _usable(tokens: tuple[str, ...]) -> bool:
    key = "".join(tokens)
    if len(key) < 2 or key.isdigit() or all(t in _PLACES for t in tokens):
        return False
    return len(tokens) > 1 or key not in _GENERIC


@dataclass
class Directory:
    """The companies customers are looked for among, and the names each goes by."""

    keys: dict[str, set[tuple[int, str]]]  # a name run together -> (cik, "name" or "first")
    spans: dict[int, tuple[pd.Timestamp | None, pd.Timestamp | None]]  # listed from, until
    tickers: dict[int, str]
    single: set[str]  # the names that are one word
    wordy: set[str] = frozenset()  # those that are ordinary words too (judge_words)

    def judge_words(self, texts) -> set[str]:
        """Which one-word names are also ordinary words: written small in more than
        WORDY of their places in `texts` (descriptions of the business, as written)."""
        small, large = Counter(), Counter()
        for text in texts:
            for word in _PLAIN_WORD.findall(text or ""):
                key = _key(word)
                if key in self.single:
                    (small if word[0].islower() else large)[key] += 1
        self.wordy = {k for k in self.single if small[k] + large[k] >= MIN_SEEN
                      and small[k] > WORDY * (small[k] + large[k])}
        return self.wordy

    def listed(self, cik: int, filed: pd.Timestamp) -> bool:
        first, last = self.spans.get(cik, (None, None))
        if first is not None and filed < first - pd.DateOffset(months=int(EARLY_YEARS * 12)):
            return False
        return last is None or filed <= last + pd.DateOffset(months=int(LATE_YEARS * 12))

    def owner(self, key: str, filed: pd.Timestamp, local: dict[str, int] | None = None
              ) -> int | None:
        """The company a name means in a report filed on `filed`: one of those with that
        name, before any with only that first word, listed at the time; or None."""
        if local and key in local:
            return local[key]
        options = self.keys.get(key)
        if not options:
            return None
        for kind in ("name", "first"):
            listed = {c for c, k in options if k == kind and self.listed(c, filed)}
            if len(listed) == 1:
                cik = next(iter(listed))
                return cik if cik in self.tickers else None  # not one the models rank
            if listed:
                return None  # two companies by that name at once: can't tell which
        return None

    def find(self, sentence: str, filed: pd.Timestamp, own=frozenset(),
             local: dict[str, int] | None = None, formal=frozenset()
             ) -> list[tuple[int, int, int]]:
        """The companies a sentence names, in order: (start, end, cik). The longest name
        that fits wins ("Home Depot", not "Home"), and a name inside a longer one
        doesn't count ("National Grid"). Not the report's own company, one named as
        bought or merged ("the acquisition of Xilinx"), nor one whose products are
        sold ("sales of Microsoft products"). A one-word name that is also an ordinary
        word counts where `formal` holds it (the report writes it out with its legal
        ending somewhere) or where it is listed beside another company."""
        words = [(m.start(), m.end(), m.group()) for m in _TEXT_WORD.finditer(sentence)]
        hits, i = [], 0
        while i < len(words):
            start, _, first = words[i]
            if not _capital(first) or first.lower() in _LINKING:
                i += 1
                continue
            hit = None
            for j in range(min(i + MAX_NAME_WORDS, len(words)) - 1, i - 1, -1):
                last = words[j][2]
                if not _capital(last) or last == "&":
                    continue
                inside = words[i + 1 : j]
                if any(not (_capital(w) or w.lower() in _LINKING) for _, _, w in inside):
                    continue
                if any(len(sentence[words[k][1] : words[k + 1][0]]) > 2
                       or not sentence[words[k][1] : words[k + 1][0]].isspace()
                       for k in range(i, j)):
                    continue
                head = "".join(_key(w) for _, _, w in words[i:j])
                for ending in _variants(last):
                    key = head + ending
                    if i == j and (key in _GENERIC or (len(key) <= 3 and not last.isupper())):
                        continue  # one short word counts only written as capitals: "HP"
                    cik = self.owner(key, filed, local)
                    if cik is not None:
                        ordinary = (i == j and key in self.wordy and key not in formal
                                    and not (local and key in local))
                        hit = (j, cik, ordinary)
                        break
                if hit:
                    break
            if hit is None:
                i += 1
                continue
            j, cik, ordinary = hit
            end = words[j][1]
            if not (cik in own or _within(sentence, words, i, j)
                    or _TAKEN_OVER.search(sentence[max(0, start - 100) : start])
                    or _SUPPLIED.search(sentence[max(0, start - 100) : start])
                    or _NOT_A_CUSTOMER.search(sentence[max(0, start - 80) : start])
                    or _BRANDED.match(sentence[end : end + 12])):
                hits.append((start, end, cik, ordinary))
            i = j + 1
        out = []
        for k, (start, end, cik, ordinary) in enumerate(hits):
            if ordinary and not any(
                    0 <= n < len(hits) and not hits[n][3] and _LISTED_WITH.match(
                        sentence[min(hits[n][1], end) : max(hits[n][0], start)])
                    for n in (k - 1, k + 1)):
                continue
            out.append((start, end, cik))
        return out

    def defined(self, text: str, filed: pd.Timestamp, own=frozenset(),
                formal=frozenset()) -> dict[str, int]:
        """The short names a report gives companies: 'General Motors Company ("GM")'."""
        out = {}
        for m in _DEFINED.finditer(text):
            short = (m.group(1) or m.group(2)).strip()
            window = text[max(0, m.start() - 160) : m.start()]
            found = self.find(window, filed, formal=formal)
            if not found:
                continue
            _, end, cik = found[-1]
            if cik in own or not _FILLER.match(window[end:]):
                continue
            key = "".join(_key(w) for w in _TEXT_WORD.findall(short))
            if len(key) >= 2 and key not in _GENERIC:
                out[key] = cik
        return out


def make_directory(universe: pd.DataFrame, filed: pd.DataFrame, everyone: pd.DataFrame,
                   spans: pd.DataFrame) -> Directory:
    """`universe`: the companies looked for (cik, ticker, name). `filed`: names they
    have filed under (cik, name). `everyone`: the name of every listed company on
    record (cik, name): a first word stands for a company only while no other listed
    company's name begins with it. `spans`: when each was listed (cik, first, last;
    last missing while it still is)."""
    universe = universe.assign(cik=universe["cik"].astype("int64"))
    ours = set(universe["cik"])
    filed = filed.assign(cik=filed["cik"].astype("int64"))
    names = pd.concat([universe[["cik", "name"]], filed.loc[filed["cik"].isin(ours),
                                                            ["cik", "name"]]])
    names = names.dropna().drop_duplicates()
    keys: dict[str, set[tuple[int, str]]] = {}
    for cik, name in names.itertuples(index=False):
        for tokens in set(_forms(str(name))):
            if _usable(tokens):
                keys.setdefault("".join(tokens), set()).add((int(cik), "name"))
    starts: dict[str, set[int]] = {}
    every = pd.concat([everyone[["cik", "name"]], names]).dropna().drop_duplicates()
    for cik, name in every.itertuples(index=False):
        short = _forms(str(name))[0]
        if short:
            starts.setdefault(short[0], set()).add(int(cik))
    # A first word stands for every company whose name begins with it, ours or not;
    # which of them were listed when a report was filed decides (Directory.owner).
    for cik, name in names.itertuples(index=False):
        short = _forms(str(name))[0]
        if len(short) < 2:
            continue
        word = short[0]
        if (len(word) >= 4 and word.isalpha() and word not in _GENERIC
                and word not in corpus._COMMON):
            keys.setdefault(word, set()).update((c, "first") for c in starts[word])
    listed = {}
    for row in spans.itertuples(index=False):
        first = pd.Timestamp(row.first) if pd.notna(row.first) else None
        last = pd.Timestamp(row.last) if pd.notna(row.last) else None
        listed[int(row.cik)] = (first, last)
    single = {k for k, owners in keys.items()
              if any(kind == "first" for _, kind in owners)}
    for _, name in names.itertuples(index=False):
        single.update("".join(t) for t in _forms(str(name)) if len(t) == 1)
    return Directory(keys, listed, dict(zip(universe["cik"], universe["ticker"])),
                     single & set(keys))


def directory(data, root: Path) -> Directory:
    """The companies the models could rank, under every name they have filed under:
    the SEC's lists of annual reports on the NAS give the names of the past."""
    universe = corpus.full_universe(data, corpus.FULL_SINCE)
    forms_file = root / "forms.parquet"
    filed = (pd.read_parquet(forms_file, columns=["cik", "name"]).drop_duplicates()
             if forms_file.exists() else pd.DataFrame(columns=["cik", "name"]))
    everyone = data.query(
        "SELECT DISTINCT CAST(regexp_extract(secfilings, 'CIK=(\\d+)', 1) AS BIGINT) AS cik, "
        "name FROM tickers WHERE regexp_matches(secfilings, 'CIK=\\d+')")
    spans = data.query(
        "SELECT CAST(regexp_extract(secfilings, 'CIK=(\\d+)', 1) AS BIGINT) AS cik, "
        "min(firstpricedate) AS first, "
        "CASE WHEN bool_and(coalesce(isdelisted, 'N') = 'Y') THEN max(lastpricedate) END AS last "
        "FROM tickers WHERE regexp_matches(secfilings, 'CIK=\\d+') GROUP BY 1")
    return make_directory(universe, filed, everyone, spans)


# ---------------------------------------------------------------- shares of revenue

_JOIN = re.compile(r"^\s*,?\s*(?:and\s+|or\s+)?$")
_THRESHOLD_BEFORE = re.compile(r"(?:more than|greater than|in excess of|exceed(?:s|ed|ing)?|"
                               r"at least|over|less than|under|below|up to|a minimum of)\s*$",
                               re.I)
_THRESHOLD_AFTER = re.compile(r"^\s*(?:or\s+(?:more|greater|higher|above|over)\b|"
                              r"and\s+(?:above|over)\b|threshold)", re.I)
_CHANGE_BEFORE = re.compile(r"\b(?:increase[sd]?|decrease[sd]?|grew|growth|grow|declined?|"
                            r"rose|fell|rate|margins?)\b[^%]{0,30}$|\bfrom\s*$", re.I)
_CHANGE_AFTER = re.compile(r"^\s*,?\s*(?:increase|decrease|growth|decline|reduction|rise|drop|"
                           r"higher|lower)\b", re.I)
# Between a company and a share: the share is of a group of customers, not the company's.
_OTHERS = re.compile(r"\b(?:largest|top|biggest|major|significant|other)\s+(?:\w+\s+){0,2}"
                     r"(?:customers|clients|distributors|tenants|retailers|wholesalers)\b|"
                     r"\btotal of\b|\ball (?:of )?(?:our )?customers\b|\bcombined\b|"
                     r"\bcollectively\b|\bjointly\b", re.I)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
# A share of something other than revenue: "43% of the Company's total assets".
_NOT_REVENUE = re.compile(r"^(?:(?!\b(?:sales|revenues?)\b)[^.;]){0,40}?\b(?:assets|receivables?|"
                          r"employees|inventor(?:y|ies)|purchases|payables?|backlog|shares)\b",
                          re.I)
# Another company's name joined to this one before the share: theirs together.
_JOINED = re.compile(r"^\s*,?\s*(?:and|&)\s+(?:the\s+)?[A-Z]")
_EACH = re.compile(r"\beach\b", re.I)


def _groups(sentence: str) -> list[tuple[int, int, list[float]]]:
    """The lists of percentages in a sentence ("17%, 15% and 13%" is one): start, end,
    values. Thresholds ("10% or more") and changes ("increased 8%") are left out."""
    groups: list[tuple[int, int, list[float]]] = []
    for m in _PERCENT.finditer(sentence):
        before = sentence[max(0, m.start() - 45) : m.start()]
        after = sentence[m.end() : m.end() + 25]
        if (_THRESHOLD_BEFORE.search(before) or _THRESHOLD_AFTER.search(after)
                or _CHANGE_BEFORE.search(before) or _CHANGE_AFTER.search(after)):
            continue
        value = float(m.group(1))
        if _NOT_REVENUE.match(sentence[m.end() : m.end() + 80]):
            continue
        if groups and _JOIN.match(sentence[groups[-1][1] : m.start()]):
            groups[-1] = (groups[-1][0], m.end(), [*groups[-1][2], value])
        else:
            groups.append((m.start(), m.end(), [value]))
    return groups


def _latest(values: list[float], sentence: str) -> float | None:
    """Of a list of yearly shares, the latest year's: the first, unless the sentence
    gives its years oldest first. Several shares in a sentence naming fewer than two
    years are other companies' too ("Saudi Aramco and Exxon Mobil ... 21% and 17%,
    respectively"): None."""
    if len(values) == 1:
        return values[0]
    years = [int(y) for y in _YEAR.findall(sentence)]
    if len(set(years)) < 2:
        return None
    return values[-1] if years[0] < years[-1] else values[0]


def shares(sentence: str, found: list[tuple[int, int, int]]) -> dict[int, float | None]:
    """The share of revenue (percent) a sentence gives each company `found` in it, or
    None where it doesn't say which share is whose. A share follows its company
    ("Ford accounted for 12%"); several companies before one list share it out in
    order when the sentence says "respectively", or each have it when it says "each";
    otherwise the share is theirs together, and none is given."""
    names: list[tuple[int, int, int]] = []
    for start, end, cik in found:
        between = sentence[names[-1][1] : start] if names else ""
        if (names and names[-1][2] == cik and len(between) <= 40
                and not _PERCENT.search(between)):  # 'Walmart Inc. ("Walmart")' is one
            names[-1] = (names[-1][0], end, cik)
        else:
            names.append((start, end, cik))
    groups = _groups(sentence)
    out: dict[int, float | None] = {cik: None for _, _, cik in names}

    def give(cik, value):
        if out[cik] is None and value is not None and 0 < value <= 100:
            out[cik] = value

    run: list[int] = []
    for k, (_, end, cik) in enumerate(names):
        stop = names[k + 1][0] if k + 1 < len(names) else len(sentence)
        own = [g for g in groups if end <= g[0] < stop]
        run.append(cik)
        if not own:
            continue
        start, _, values = own[0]
        between = sentence[end:start]
        alone = not (_JOINED.match(between) and "respectively" not in sentence.lower()
                     and not _EACH.search(between))
        if start - end > MAX_SHARE_GAP or _OTHERS.search(between) or not alone:
            run = []  # a share further off, or of a group of customers: not theirs
            continue
        if len(run) == 1:
            give(cik, _latest(values, sentence))
        elif "respectively" in sentence.lower() and len(values) == len(run):
            for each, value in zip(run, values):
                give(each, value)
        elif _EACH.search(between):
            for each in run:
                give(each, _latest(values, sentence))
        run = []
    return out


# ---------------------------------------------------------------- the links


def _pick(rows: list[dict]) -> dict:
    """One report's mentions of one customer as one link: the share it gives most often
    (the first of equals), and the sentence that gives it."""
    given = [r["share"] for r in rows if r["share"] is not None]
    if given:
        share = Counter(given).most_common(1)[0][0]
        sentence = next(r["sentence"] for r in rows if r["share"] == share)
    else:
        share, sentence = None, rows[0]["sentence"]
    return {**rows[0], "share": share, "sentence": sentence}


def links_of(names: Directory, report: dict, own=frozenset()) -> list[dict]:
    """The customers one report names: customer_cik, share, sentence. `report` has
    filed, business and customers (its candidate sentences)."""
    filed = pd.Timestamp(report["filed"])
    sentences_ = list(report["customers"])
    business = report.get("business") or ""
    joined = " ".join(sentences_)
    formal = {_key(m.group(1)) for text in (business, joined) for m in _FORMAL.finditer(text)}
    local = names.defined(business, filed, own, formal)
    local.update(names.defined(joined, filed, own, formal))
    # A company named in full ("Ford Motor Company") goes by its first word in the rest
    # of the report ("Ford"), unless that word is another company's whole name.
    firsts: dict[str, set[int]] = {}
    for sentence in sentences_:
        for start, end, cik in names.find(sentence, filed, own, local, formal):
            written = _TEXT_WORD.findall(sentence[start:end])
            word = _key(written[0]) if len(written) > 1 else ""
            if (len(word) >= 3 and word not in _GENERIC and word not in names.wordy
                    and not any(kind == "name" for _, kind in names.keys.get(word, ()))):
                firsts.setdefault(word, set()).add(cik)
    for word, ciks in firsts.items():
        if len(ciks) == 1 and word not in local:
            local[word] = next(iter(ciks))
    found: dict[int, list[dict]] = {}
    for sentence in sentences_:
        named = names.find(sentence, filed, own, local, formal)
        if not named:
            continue
        for cik, share in shares(sentence, named).items():
            found.setdefault(cik, []).append({"customer_cik": cik, "share": share,
                                              "sentence": sentence})
    return [_pick(rows) for rows in found.values()]


def build(root: Path, data_dir: Path, data, progress=None) -> dict:
    """The links from every report read, saved and put in the lake."""
    names = directory(data, root)
    index = corpus.index(root).drop_duplicates("accession").set_index("accession")
    files = sorted(folder(data_dir).glob("shard-*.parquet"))
    if not files:
        raise ValueError("no report has been read for its customers yet: run `cg filings "
                         "customers --build` on the server, with the NAS mounted")
    latest = index.reset_index().sort_values("filed").groupby("cik").tail(1)["accession"]
    names.judge_words(business_texts(data_dir, latest).values())
    rows, reports = [], []
    for done, file in enumerate(files, start=1):
        part = pd.read_parquet(file, columns=["cik", "accession", "filed", "business",
                                              "customers", "build"])
        part = part[(part["build"] == BUILD) & part["accession"].isin(index.index)]
        for r in part.itertuples(index=False):
            info = index.loc[r.accession]
            own = {int(r.cik), int(info["filer"]) if pd.notna(info["filer"]) else int(r.cik)}
            got = (links_of(names, {"filed": r.filed, "business": r.business,
                                    "customers": r.customers}, own)
                   if len(r.customers) else [])
            reports.append({"ticker": info["ticker"], "cik": int(r.cik),
                            "accession": r.accession, "filed": r.filed,
                            "sentences": len(r.customers), "named": len(got)})
            for link in got:
                rows.append({"ticker": info["ticker"], "cik": int(r.cik),
                             "accession": r.accession, "filed": r.filed,
                             "customer": names.tickers.get(link["customer_cik"]), **link})
        if progress:
            progress(done, len(files))
    links = pd.DataFrame(rows, columns=LINK_COLUMNS)
    links = links[links["customer"].notna() & (links["customer"] != links["ticker"])]
    links = links.astype({"share": float, "cik": "int64", "customer_cik": "int64"})
    links["filed"] = pd.to_datetime(links["filed"]).dt.date
    links = links.sort_values(["ticker", "filed", "customer"], ignore_index=True)
    read = pd.DataFrame(reports, columns=["ticker", "cik", "accession", "filed", "sentences",
                                          "named"])
    read["filed"] = pd.to_datetime(read["filed"]).dt.date
    out = links_folder(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    trends._write(links, out / "links.parquet")
    trends._write(read, out / "reports.parquet")
    built = {"reports": len(read), "with_sentences": int((read["sentences"] > 0).sum()),
             "naming": int(links["accession"].nunique()), "links": len(links),
             "with_share": int(links["share"].notna().sum()),
             "suppliers": int(links["ticker"].nunique()),
             "customers": int(links["customer"].nunique()),
             "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "stamp": {**(stamp(data_dir) or {}), "links": LINKS_BUILD}}
    (out / "customers.json").write_text(json.dumps(built, indent=1))
    publish(data_dir / "lake", links)
    return built


def current(data_dir: Path) -> bool:
    """Whether the links were built from the store as it now is."""
    try:
        held = json.loads((links_folder(data_dir) / "customers.json").read_text())
    except (OSError, ValueError):
        return False
    return held.get("stamp") == {**(stamp(data_dir) or {}), "links": LINKS_BUILD}


LAKE_TABLE = "customer_links"
LAKE_COLUMNS = {"ticker": "VARCHAR", "cik": "BIGINT", "accession": "VARCHAR", "filed": "DATE",
                "customer": "VARCHAR", "customer_cik": "BIGINT", "share": "DOUBLE"}


def publish(lake: Path, links: pd.DataFrame) -> bool:
    """Put the links in the lake as customer_links, without their sentences. Does
    nothing where there is no lake. Returns whether the table changed."""
    import hashlib

    if not (lake / store.MANIFEST).exists():
        return False
    out = links.reindex(columns=list(LAKE_COLUMNS)).reset_index(drop=True)
    out["filed"] = pd.to_datetime(out["filed"]).dt.date
    digest = hashlib.sha256(
        pd.util.hash_pandas_object(out.astype({"filed": str}), index=False)
        .to_numpy().tobytes()).hexdigest()
    version = f"{out['filed'].max()}:{digest[:12]}" if len(out) else "empty"
    if store.read_manifest(lake)["tables"].get(LAKE_TABLE, {}).get("version") == version:
        return False
    tmp = lake / f"{LAKE_TABLE}.parquet.tmp"
    out.to_parquet(tmp, index=False, compression="zstd")
    store.replace_file(tmp, lake / f"{LAKE_TABLE}.parquet")
    store.record_table(lake, TableSchema(LAKE_TABLE, LAKE_COLUMNS, ("accession", "customer")),
                       rows=len(out), version=version, source="edgar")
    return True


# ---------------------------------------------------------------- asking


@dataclass
class Customers:
    links: pd.DataFrame  # ticker, cik, accession, filed, customer, customer_cik, share, sentence
    reports: pd.DataFrame  # ticker, cik, accession, filed, sentences, named
    meta: dict

    def latest(self) -> pd.DataFrame:
        """Each company's latest report, if it isn't stale: ticker, accession, filed."""
        r = self.reports.sort_values(["filed", "accession"])
        r = r.groupby("ticker").tail(1)
        since = pd.Timestamp(self.reports["filed"].max()) - pd.DateOffset(years=STALE_YEARS)
        return r[pd.to_datetime(r["filed"]) >= since]

    def current_links(self) -> pd.DataFrame:
        """The links in each company's latest report."""
        return self.links[self.links["accession"].isin(set(self.latest()["accession"]))]


def load(data_dir: Path) -> Customers:
    out = links_folder(data_dir)
    try:
        meta = json.loads((out / "customers.json").read_text())
        links = pd.read_parquet(out / "links.parquet")
        reports = pd.read_parquet(out / "reports.parquet")
    except (OSError, ValueError):
        raise ValueError("the customers reports name haven't been worked out yet: run "
                         "`cg filings customers --build` on the server") from None
    for frame in (links, reports):
        frame["filed"] = pd.to_datetime(frame["filed"])
    return Customers(links, reports, meta)


def one(held: Customers, ticker: str) -> dict:
    """A company's customers in its latest report, the shares its reports have given
    them over the years, and the companies whose latest report names it as a customer
    (its suppliers that depend on it)."""
    ticker = ticker.upper()
    mine = held.reports[held.reports["ticker"] == ticker].sort_values("filed")
    latest = mine.iloc[-1].to_dict() if len(mine) else None
    links = held.links[held.links["ticker"] == ticker]
    now = (links[links["accession"] == latest["accession"]] if latest else links.head(0))
    now = now.sort_values("share", ascending=False, na_position="last")
    history = links.assign(year=links["filed"].dt.year).pivot_table(
        index="customer", columns="year", values="share", aggfunc="max")
    named_by = held.current_links()
    named_by = named_by[named_by["customer"] == ticker].sort_values(
        "share", ascending=False, na_position="last")
    return {"latest": latest, "customers": now[["customer", "share", "sentence"]],
            "history": history, "years": sorted(links["filed"].dt.year.unique()),
            "named_by": named_by[["ticker", "filed", "share", "sentence"]]}


def most_named(held: Customers, count: int = 30) -> pd.DataFrame:
    """The customers named in the most companies' latest reports, and the total share
    of those companies' revenue they were said to bring in (where given)."""
    now = held.current_links()
    out = now.groupby("customer").agg(suppliers=("ticker", "nunique"),
                                      with_share=("share", "count"),
                                      median_share=("share", "median"))
    return out.sort_values(["suppliers", "with_share"], ascending=False).head(count) \
        .reset_index()


def most_dependent(held: Customers, count: int = 30) -> pd.DataFrame:
    """The companies whose latest report gives one named customer the largest share."""
    now = held.current_links().dropna(subset=["share"])
    top = now.sort_values("share", ascending=False).drop_duplicates("ticker")
    return top.head(count)[["ticker", "customer", "share", "filed"]].reset_index(drop=True)


def _share(value) -> str:
    return "share not given" if pd.isna(value) else f"{value:g}%"


def describe(held: Customers, ticker: str, names: pd.Series | None = None) -> list[str]:
    """A company's customers and the companies that name it as theirs, in words.
    `names` maps a ticker to its company's name."""
    found = one(held, ticker)
    called = (lambda t: f"{t} ({names.get(t, '')})" if names is not None and names.get(t)
              else t)
    latest = found["latest"]
    if latest is None:
        lines = [f"{ticker.upper()} has no annual report in the corpus."]
    else:
        day = f"{pd.Timestamp(latest['filed']):%Y-%m-%d}"
        rows = found["customers"]
        if len(rows):
            lines = [f"{ticker.upper()}'s annual report filed {day} names as large customers: "
                     + "; ".join(f"{called(r.customer)}, {_share(r.share)}"
                                 for r in rows.itertuples()) + "."]
        else:
            lines = [f"{ticker.upper()}'s annual report filed {day} names no customer that "
                     "the models could rank as bringing in a share of its revenue."]
        history = found["history"]
        if len(history.columns) > 1:
            for customer, row in history.iterrows():
                given = row.dropna()
                if len(given) > 1:
                    lines.append(f"  {customer} over the years: " + ", ".join(
                        f"{int(y)} {v:g}%" for y, v in given.items()))
    by = found["named_by"]
    if len(by):
        count = by["ticker"].nunique()
        lines.append("Named as a large customer in " + (
            "1 other company's latest report: " if count == 1 else
            f"{count:,} other companies' latest reports: ") + "; ".join(
                         f"{called(r.ticker)}, {_share(r.share)} of its revenue"
                         for r in by.head(15).itertuples()) + ".")
    return lines
