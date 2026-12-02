"""Companies connected by what their annual reports say.

From each company's latest report in the local index (filings/trends.py), its risk
factors and management's discussion:

- Who reads alike. Each report becomes the words that set it apart (rare across
  reports, frequent in this one), and two companies are alike as far as those words
  overlap. A company's closest readers-alike are usually its industry; when they
  are mostly another sector, the official label is hiding what it does.
- Who names whom. Another company's name in a report is a customer, a supplier, a
  rival or a partner. The text is kept in lower case, so a name that is also an
  ordinary word ("target", "gap") can't be told from the word and is left out, as
  is any one-word name that appears in more than a few reports in a hundred.

Both come from the risk and discussion sections, not the description of the
business, which is where most customers and competitors are named: these links are
a sample, and the wording matches are not hand-checked.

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
ONE_WORD_SHARE = 0.03  # a one-word name in more reports than this is probably a word
NAME_SHARE = 0.10  # and a longer name in more than this is probably a phrase
MIN_WORDS = 400  # a report with less text than this isn't compared
STALE_YEARS = 3  # a company whose latest report is older than this is left out
_TOKEN = re.compile(r"[a-z0-9&]+")
_SUFFIXES = frozenset("""inc incorporated corp corporation co company companies ltd limited plc
lp llc holdings holding group trust sa nv ag se the of and class common stock shares fund
partners partnership international industries enterprises worldwide global""".split())


def folder(data_dir: Path) -> Path:
    return trends.folder(data_dir) / "kinship"


def latest(data_dir: Path) -> pd.DataFrame:
    """Each company's latest report in the index, if recent: ticker, cik, filed, text."""
    held = trends._need(data_dir)
    since = pd.Timestamp(held["stamp"]["latest"]) - pd.DateOffset(years=STALE_YEARS)
    con = duckdb.connect()
    try:
        rows = con.execute(
            "SELECT cik, arg_max(ticker, filed) AS ticker, max(filed) AS filed, "
            "arg_max(risk || ' ' || mdna, filed) AS text "
            f"FROM read_parquet('{trends._glob(data_dir, 'text')}') GROUP BY cik "
            "HAVING max(filed) >= $since", {"since": since.date()}).df()
    finally:
        con.close()
    rows["filed"] = pd.to_datetime(rows["filed"])
    return rows.sort_values("ticker", ignore_index=True)


def name_tokens(name: str) -> tuple[str, ...]:
    """A company's name as the words a report would use for it: "EXXON MOBIL CORP" is
    exxon mobil."""
    tokens = _TOKEN.findall(name.lower().replace("'", "").replace(".", ""))
    while tokens:
        if len(tokens) >= 2 and tokens[-2] == "class":  # "class a"
            del tokens[-2:]
        elif tokens[-1] in _SUFFIXES:
            tokens.pop()
        else:
            break
    while tokens and tokens[0] == "the":
        tokens.pop(0)
    return tuple(tokens[:4])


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


def named(tokens: list[list[str]], names: dict[str, tuple[str, ...]],
          tickers: list[str]) -> pd.DataFrame:
    """Which reports name which companies. `tokens` holds each report's words in
    order, `tickers` whose report each is, `names` each company's name as words."""
    n = len(tokens)
    seen = [set(t) for t in tokens]
    by_first: dict[str, list[tuple[tuple[str, ...], str]]] = {}
    for ticker, words in names.items():
        if not words or (len(words) == 1 and (len(words[0]) < 4 or words[0].isdigit())):
            continue
        if len(words) == 1 and sum(words[0] in s for s in seen) > ONE_WORD_SHARE * n:
            continue  # more likely a word than a company
        by_first.setdefault(words[0], []).append((words, ticker))
    rows = []
    for row, words in enumerate(tokens):
        found = Counter()
        for at, word in enumerate(words):
            for name, ticker in by_first.get(word, ()):
                if ticker != tickers[row] and tuple(words[at : at + len(name)]) == name:
                    found[ticker] += 1
        rows += [{"ticker": tickers[row], "names": other, "times": times}
                 for other, times in found.items()]
    out = pd.DataFrame(rows, columns=["ticker", "names", "times"])
    # A longer name in a great many reports is a phrase ("first american", "national
    # bank"), not a company everyone deals with.
    spread = out.groupby("names")["ticker"].nunique()
    common = spread[spread > NAME_SHARE * n].index
    return out[~out["names"].isin(common)].reset_index(drop=True)


def build(data_dir: Path, known: pd.DataFrame, progress=None) -> dict:
    """Work out who reads alike and who names whom, from the local index. `known`
    gives each ticker's name and sector (trends.companies)."""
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
    names = {t: name_tokens(str(known["name"].get(t, ""))) for t in tickers}
    mentions = named(tokens, names, tickers)
    out = folder(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    trends._write(peers, out / "peers.parquet")
    trends._write(companies, out / "companies.parquet")
    trends._write(mentions, out / "mentions.parquet")
    built = {"companies": len(companies), "mentions": len(mentions),
             "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "stamp": trends._need(data_dir)["stamp"]}
    (out / "kinship.json").write_text(json.dumps(built, indent=1))
    return built


@dataclass
class Kinship:
    companies: pd.DataFrame  # ticker, cik, filed, name, sector, reads_like, ...
    peers: pd.DataFrame  # ticker, peer, rank, alike, peer_sector
    mentions: pd.DataFrame  # ticker, names (another ticker), times
    meta: dict


def load(data_dir: Path) -> Kinship:
    out = folder(data_dir)
    try:
        meta = json.loads((out / "kinship.json").read_text())
    except (OSError, ValueError):
        raise ValueError("who reads alike and who names whom hasn't been worked out yet: "
                         "run `cg filings kinship --build` on the server") from None
    return Kinship(pd.read_parquet(out / "companies.parquet"),
                   pd.read_parquet(out / "peers.parquet"),
                   pd.read_parquet(out / "mentions.parquet"), meta)


def one(held: Kinship, ticker: str) -> dict:
    """A company's readers-alike, the companies its report names, and those naming it."""
    ticker = ticker.upper()
    row = held.companies[held.companies["ticker"] == ticker]
    if row.empty:
        raise ValueError(f"{ticker} has no recent annual report in the index")
    info = held.companies.set_index("ticker")[["name", "sector"]]

    def described(frame, column):
        return frame.assign(name=frame[column].map(info["name"]),
                            sector=frame[column].map(info["sector"]))

    peers = described(held.peers[held.peers["ticker"] == ticker], "peer")
    names = described(held.mentions[held.mentions["ticker"] == ticker]
                      .sort_values("times", ascending=False), "names")
    named_by = described(held.mentions[held.mentions["names"] == ticker]
                         .sort_values("times", ascending=False), "ticker")
    return {"row": row.iloc[0].to_dict(),
            "peers": peers[["peer", "name", "sector", "alike"]],
            "names": names[["names", "name", "sector", "times"]],
            "named_by": named_by[["ticker", "name", "sector", "times"]]}


def unlike_their_sector(held: Kinship, share: float = 0.6) -> pd.DataFrame:
    """Companies most of whose readers-alike belong to another sector."""
    c = held.companies
    odd = c[(c["reads_like"] != c["sector"]) & (c["reads_like_share"] >= share)
            & (c["sector"] != "Unknown") & (c["reads_like"] != "Unknown")]
    return odd.sort_values("reads_like_share", ascending=False)[
        ["ticker", "name", "sector", "reads_like", "reads_like_share"]]


def most_named(held: Kinship, count: int = 30) -> pd.DataFrame:
    """The companies named in the most other companies' reports."""
    spread = held.mentions.groupby("names")["ticker"].nunique().rename("reports")
    info = held.companies.set_index("ticker")[["name", "sector"]]
    out = spread.sort_values(ascending=False).head(count).reset_index()
    return out.assign(name=out["names"].map(info["name"]), sector=out["names"].map(info["sector"]))[
        ["names", "name", "sector", "reports"]]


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
    if len(found["names"]):
        lines.append("Its report names: " + ", ".join(
            f"{r.names} ({r.times})" for r in found["names"].head(12).itertuples()) + ".")
    if len(found["named_by"]):
        lines.append(f"It is named in {len(found['named_by']):,} other companies' reports, "
                     "most often by: " + ", ".join(
                         f"{r.ticker} ({r.times})"
                         for r in found["named_by"].head(12).itertuples()) + ".")
    return lines
