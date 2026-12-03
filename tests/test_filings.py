"""Company filings against a fake SEC service and small made-up reports: the client
identifies itself and paces its requests, downloads resume, sections are found past
the table of contents, and a rewritten risk section scores as changed."""

import gzip
import math
import zlib

import numpy as np
import pandas as pd
import pytest
from synthetic import DATES, build_lake, synthetic_tables

from crispyguide.filings import changes, corpus, edgar, study, text
from crispyguide.research.data import Dataset

CONTACT = "Test Person test@example.com"


class Reply:
    def __init__(self, status=200, payload=None, content=b""):
        self.status_code, self._payload, self.content = status, payload, content

    def json(self):
        return self._payload


class FakeSec:
    """Serves the pages it is given; anything else is a 404. Records every request."""

    def __init__(self, pages):
        self.pages, self.calls = pages, []

    def get(self, url, headers=None, timeout=None):
        self.calls.append((url, headers))
        reply = self.pages.get(url, Reply(404))
        return reply.pop(0) if isinstance(reply, list) else reply


def sentences(topic: str, count: int) -> str:
    return " ".join(f"The {topic} number {k} could harm our results materially." for k in range(count))


def report(risk: str, discussion: str) -> bytes:
    return f"""<html><head><title>Annual report</title><style>p {{color: red}}</style></head>
<body><ix:header><ix:hidden>zebra hidden xbrl facts</ix:hidden></ix:header>
<div>TABLE OF CONTENTS</div>
<p>Item 1A. Risk Factors 12</p><p>Item 1B. Unresolved Staff Comments 30</p>
<p>Item 7. Management&#8217;s Discussion and Analysis 41</p><p>Item 7A. Market Risk 55</p>
<p>Item 1. Business</p><p>We make widgets &amp; gadgets.</p>
<p>Item&nbsp;1A. Risk Factors</p><div>{risk}</div>
<p>Item 1B. Unresolved Staff Comments</p><p>None.</p>
<p>Item 2. Properties</p><p>We lease an office.</p>
<p>Item 7. Management&#8217;s Discussion and Analysis</p><div>{discussion}</div>
<p>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</p><p>Rates.</p>
<p>Item 8. Financial Statements</p><table><tr><td>Revenue</td><td>100</td></tr></table>
<script>var tracking = "zebra";</script></body></html>""".encode()


def submissions(cik: int, filings, older=None) -> Reply:
    page = {"accessionNumber": [f[0] for f in filings], "form": [f[1] for f in filings],
            "filingDate": [f[2] for f in filings], "reportDate": [f[3] for f in filings],
            "primaryDocument": [f[4] for f in filings]}
    files = [{"name": name, "filingFrom": "2000-01-01", "filingTo": to} for name, to in older or []]
    return Reply(payload={"cik": str(cik), "filings": {"recent": page, "files": files}})


def test_the_client_says_who_it_is_and_paces_itself():
    with pytest.raises(edgar.EdgarError, match="CG_SEC_CONTACT"):
        edgar.Edgar("")
    with pytest.raises(edgar.EdgarError, match="CG_SEC_CONTACT"):
        edgar.Edgar("just a name")  # no address to reach
    url = f"{edgar.SUBMISSIONS}/CIK0000001000.json"
    sec = FakeSec({url: [Reply(429), submissions(1000, []), submissions(1000, [])]})
    slept = []
    client = edgar.Edgar(CONTACT, session=sec, sleep=slept.append, clock=lambda: 0.0)
    assert client.filings(1000) == [] and client.filings(1000) == []
    assert all(headers["User-Agent"] == CONTACT for _, headers in sec.calls)
    # Told to slow down once (wait 2 s and retry); otherwise 0.2 s between requests.
    assert slept == [edgar.RETRY_AFTER[0], edgar.PAUSE, edgar.PAUSE]
    refused = edgar.Edgar(CONTACT, session=FakeSec({url: Reply(403)}), sleep=slept.append)
    with pytest.raises(edgar.EdgarError, match="refused"):
        refused.filings(1000)


def test_annual_reports_are_listed_from_every_page_oldest_first():
    base = edgar.SUBMISSIONS
    sec = FakeSec({
        f"{base}/CIK0000001000.json": submissions(1000, [
            ("0001-24-000001", "10-K", "2024-02-01", "2023-12-31", "a2023.htm"),
            ("0001-24-000002", "8-K", "2024-03-01", "", "event.htm"),
            ("0001-23-000009", "10-K/A", "2023-06-01", "2022-12-31", "fix.htm"),
        ], older=[("CIK0000001000-submissions-001.json", "2015-12-31"),
                  ("CIK0000001000-submissions-002.json", "2005-12-31")]),
        f"{base}/CIK0000001000-submissions-001.json": Reply(payload={
            "accessionNumber": ["0001-12-000001", "0001-08-000001"], "form": ["10-K", "10-K"],
            "filingDate": ["2012-02-01", "2008-02-01"], "reportDate": ["2011-12-31", "2007-12-31"],
            "primaryDocument": ["a2011.htm", ""]}),
        f"{base}/CIK0000001000-submissions-002.json": Reply(payload={
            "accessionNumber": ["0001-04-000001"], "form": ["10-K405"],
            "filingDate": ["2004-02-01"], "reportDate": ["2003-12-31"],
            "primaryDocument": [""]}),
    })
    client = edgar.Edgar(CONTACT, session=sec, sleep=lambda s: None)
    found = client.filings(1000, since="2009-01-01")
    assert [(f.form, f.filed) for f in found] == [("10-K", "2012-02-01"), ("10-K", "2024-02-01")]
    assert found[1].url == f"{edgar.ARCHIVES}/1000/000124000001/a2023.htm"
    # The page that ends in 2005 is older than asked for, so it is never requested.
    assert not any("submissions-002" in url for url, _ in sec.calls)
    everything = client.filings(1000)  # all pages, and annual reports under older names
    assert [f.form for f in everything] == ["10-K405", "10-K", "10-K", "10-K"]
    assert everything[1].url.endswith("/1000/0001-08-000001.txt")  # no main document: one text file


def test_text_and_sections_come_out_of_the_html():
    risk, talk = sentences("supplier risk", 60), sentences("revenue trend", 60)
    plain = text.to_text(report(risk, talk))
    assert "zebra" not in plain and "color: red" not in plain  # hidden facts, scripts, styles
    assert "widgets & gadgets" in plain and "Management’s Discussion" in plain
    found = text.sections(plain)
    # The sections themselves, not their lines in the table of contents.
    assert found["risk"].startswith("Item 1A. Risk Factors\nThe supplier risk number 0")
    assert "supplier risk number 59" in found["risk"] and "Unresolved" not in found["risk"]
    assert "revenue trend number 59" in found["mdna"] and "Quantitative" not in found["mdna"]
    assert text.sections("Item 1A. Risk Factors 12\nItem 1B. Other 13") == {"risk": "", "mdna": ""}
    assert text.words("The Risk; the RISKS of 2024!") == {"the": 2, "risk": 1, "risks": 1, "of": 1}


def test_similarity_runs_from_identical_to_nothing_in_common():
    a = text.words("supply chain disruption could harm results")
    assert changes.cosine(a, a) == pytest.approx(1.0) and changes.jaccard(a, a) == 1.0
    b = text.words("cyber attack might damage reputation")
    assert changes.cosine(a, b) == 0.0 and changes.jaccard(a, b) == 0.0
    half = text.words("supply chain disruption might damage reputation")
    assert 0 < changes.cosine(a, half) < 1 and changes.jaccard(a, half) == pytest.approx(3 / 9)
    assert math.isnan(changes.cosine(a, text.words("")))


def lake_and_sec(tmp_path):
    """A lake whose S&P 500 companies have annual reports on a fake SEC: S00 repeats
    its report every year; S01 rewrites its risk factors in the third."""
    data = build_lake(tmp_path / "lake")
    universe = corpus.pilot_universe(data, since=str(DATES[0].date()))
    talk = sentences("revenue trend", 60)
    stable, rewritten = sentences("supplier risk", 60), sentences("cyber threat", 60)
    pages = {}
    for company in universe.itertuples():
        filings = []
        for year in (2020, 2021, 2022):
            accession = f"{company.cik:010d}-{year % 100}-000001"
            doc = f"r{year}.htm"
            filings.append((accession, "10-K", f"{year + 1}-02-15", f"{year}-12-31", doc))
            risk = rewritten if (company.ticker == "S01" and year == 2022) else stable
            url = f"{edgar.ARCHIVES}/{company.cik}/{accession.replace('-', '')}/{doc}"
            pages[url] = Reply(content=report(risk, talk))
        pages[f"{edgar.SUBMISSIONS}/CIK{company.cik:010d}.json"] = submissions(company.cik, filings)
    return data, universe, FakeSec(pages)


def test_the_pilot_universe_is_the_index_members_with_their_sec_numbers(tmp_path):
    data, universe, _ = lake_and_sec(tmp_path)
    assert list(universe["ticker"]) == [f"S{k:02d}" for k in range(10)]  # S09 left, still in
    assert universe.set_index("ticker").loc["S03", "cik"] == 1003


def test_fetching_keeps_each_report_once_and_resumes(tmp_path):
    data, universe, sec = lake_and_sec(tmp_path)
    root = tmp_path / "filings"
    client = edgar.Edgar(CONTACT, session=sec, sleep=lambda s: None)
    seen = []
    done = corpus.fetch(root, universe, client, limit=3, progress=lambda *a: seen.append(a))
    assert done["reports"] == 9 and not done["failed"] and seen[-1][0] == 3
    held = corpus.index(root)
    assert len(held) == 9 and set(held["ticker"]) == {"S00", "S01", "S02"}
    with gzip.open(corpus.raw_path(root, 1000, held["accession"].iloc[0]), "rb") as fh:
        assert b"Risk Factors" in fh.read()

    before = len(sec.calls)
    done = corpus.fetch(root, universe, client)  # the rest, and nothing twice
    assert done["reports"] == 30 and len(corpus.index(root)) == 30
    documents = [url for url, _ in sec.calls[before:] if "/Archives/" in url]
    assert len(documents) == 21 and len(set(documents)) == 21
    # The three companies fetched a moment ago aren't asked about again.
    assert len(sec.calls) - before == 21 + 7

    # A run with nothing to do asks nothing; told to look again, it only lists.
    before = len(sec.calls)
    corpus.fetch(root, universe, client)
    assert len(sec.calls) == before
    corpus.fetch(root, universe, client, relist_days=0)
    assert len(sec.calls) - before == 10 and len(corpus.index(root)) == 30


def test_an_earlier_start_date_asks_again_about_companies_already_done(tmp_path):
    data, universe, sec = lake_and_sec(tmp_path)  # each company filed in 2021, 2022, 2023
    root = tmp_path / "filings"
    client = edgar.Edgar(CONTACT, session=sec, sleep=lambda s: None)
    corpus.fetch(root, universe, client, since="2022-01-01")
    assert len(corpus.index(root)) == 20
    # Reaching further back: every company is listed again, and only the older
    # reports are downloaded.
    before = len(sec.calls)
    done = corpus.fetch(root, universe, client, since="2021-01-01")
    assert done["reports"] == 30 and len(sec.calls) - before == 10 + 10
    # Then both that start date and any later one are covered.
    before = len(sec.calls)
    corpus.fetch(root, universe, client, since="2021-01-01")
    corpus.fetch(root, universe, client, since="2022-06-01")
    assert len(sec.calls) == before
    # A record from before start dates were kept counts as the pilot's, 2009.
    assert corpus._listing("2026-12-01T22:28:19+00:00")[1] == corpus.REPORTS_SINCE
    assert corpus._listing(None)[0] is None


def test_fetching_stops_when_the_sec_keeps_refusing(tmp_path):
    data, universe, sec = lake_and_sec(tmp_path)
    root = tmp_path / "filings"
    client = edgar.Edgar(CONTACT, session=sec, sleep=lambda s: None)
    corpus.fetch(root, universe, client, limit=2)
    # From here the SEC refuses everything (as it does to a client it has blocked).
    for url in list(sec.pages):
        if "CIK0000001000" not in url and "CIK0000001001" not in url and "/1000/" not in url \
                and "/1001/" not in url:
            sec.pages[url] = Reply(403)
    before = len(sec.calls)
    with pytest.raises(edgar.EdgarError, match="stopped after 3 requests in a row"):
        corpus.fetch(root, universe, client, relist_days=0, max_failures=3)
    # Two companies still answer, then three refusals end the run: no more are tried.
    assert len(sec.calls) - before == 2 + 3
    assert len(corpus.index(root)) == 6  # and what was held is still there


def test_the_full_universe_is_every_company_that_was_ever_big_enough(tmp_path):
    data = build_lake(tmp_path / "lake")
    everyone = corpus.full_universe(data, since=str(DATES[0].date()), min_mcap=1.0)
    assert len(everyone) == 40 and everyone.set_index("ticker").loc["S39", "cik"] == 1039
    caps = data.query("SELECT ticker, max(marketcap) AS top FROM daily GROUP BY ticker")
    floor = float(caps["top"].median())
    big = corpus.full_universe(data, since=str(DATES[0].date()), min_mcap=floor)
    assert set(big["ticker"]) == set(caps.loc[caps["top"] >= floor, "ticker"])
    assert 0 < len(big) < 40
    # Only days since the start count: nobody was that big in the last ten days.
    late = corpus.full_universe(data, since=str(DATES[-10].date()),
                                min_mcap=float(caps["top"].max()) * 1.01)
    assert late.empty
    # A company listed under two tickers, an old one since delisted: once, under the
    # one still trading.
    tables = synthetic_tables()
    tickers = tables["tickers"]
    old = tickers["ticker"] == "S01"
    tickers.loc[old, "isdelisted"] = "Y"
    tickers.loc[old, "secfilings"] = tickers.loc[tickers["ticker"] == "S02", "secfilings"].iloc[0]
    twice = corpus.full_universe(build_lake(tmp_path / "twice", tables),
                                 since=str(DATES[0].date()), min_mcap=1.0)
    assert len(twice) == 39 and twice.set_index("cik").loc[1002, "ticker"] == "S02"
    assert twice["ticker"].is_monotonic_increasing


def test_a_rewritten_risk_section_scores_as_changed(tmp_path):
    data, universe, sec = lake_and_sec(tmp_path)
    root = tmp_path / "filings"
    corpus.fetch(root, universe, edgar.Edgar(CONTACT, session=sec, sleep=lambda s: None))
    table = corpus.measure(root, tmp_path, workers=1)
    assert len(table) == 30 and table["error"].isna().all()
    by = table.set_index(["ticker", "period"])
    assert math.isnan(by.loc[("S00", "2020-12-31"), "risk_cosine"])  # no year before
    assert by.loc[("S00", "2022-12-31"), "risk_cosine"] == pytest.approx(1.0)
    assert by.loc[("S01", "2021-12-31"), "risk_cosine"] == pytest.approx(1.0)
    changed = by.loc[("S01", "2022-12-31")]
    assert changed["risk_cosine"] < 0.9 and changed["risk_jaccard"] < 0.8
    assert changed["mdna_cosine"] == pytest.approx(1.0)  # the discussion didn't change
    assert changed["sim_cosine"] < 1 and changed["risk_words"] > 500
    pd.testing.assert_frame_equal(corpus.changes(tmp_path), table)
    # Parsed sections are kept, so a second pass doesn't read the raw reports again.
    assert len(list((root / "parts").rglob("*.json.gz"))) == 30

    # The measurements are in the lake too, where the models and SQL read them.
    lake = Dataset(tmp_path / "lake")
    held = lake.query("SELECT ticker, filed, risk_cosine, typeof(filed) AS kind "
                      "FROM filing_changes ORDER BY ticker, filed")
    assert len(held) == 30 and set(held["kind"]) == {"DATE"}
    assert held["risk_cosine"].notna().sum() == 20  # each company's first has no year before
    assert corpus.publish(tmp_path / "lake", table) is False  # unchanged: not rewritten
    assert corpus.publish(tmp_path / "nowhere", table) is False  # no lake there


def test_research_sees_a_report_from_the_day_after_it_is_filed_for_a_year(tmp_path):
    tables = synthetic_tables()
    first = tables["filing_changes"]  # S00 files on day 200, S05 on day 205
    second = first[first["ticker"] == "S00"].assign(
        filed=DATES[300], accession="0000001000-22-000001", risk_cosine=0.5)
    tables["filing_changes"] = pd.concat([first, second])
    data = build_lake(tmp_path / "lake", tables)
    days = [DATES[200], DATES[201], DATES[205], DATES[300], DATES[301]]
    seen = data.filing_changes(days).set_index(["date", "ticker"])["risk_cosine"]
    assert (DATES[200], "S00") not in seen.index  # filed that day: not known at its close
    assert seen[(DATES[201], "S00")] == pytest.approx(0.99)
    assert (DATES[205], "S05") not in seen.index and (DATES[300], "S05") in seen.index
    # The newer report replaces the older one the day after it is filed.
    assert seen[(DATES[300], "S00")] == pytest.approx(0.99)
    assert seen[(DATES[301], "S00")] == pytest.approx(0.5)
    # A report more than a year old no longer counts.
    late = build_lake(tmp_path / "late", {**tables, "filing_changes": first.assign(
        filed=DATES[0] - pd.Timedelta(days=200))})
    assert len(late.filing_changes([DATES[100]])) == 40
    assert late.filing_changes([DATES[150]]).empty
    plain = {k: v for k, v in synthetic_tables().items() if k != "filing_changes"}
    assert build_lake(tmp_path / "plain", plain).filing_changes(days).empty


TOPIC_WORDS = {"supplier", "risk", "cyber", "threat", "revenue", "trend", "item", "factors"}


def hashing_encoder(calls):
    """Stands in for the embedding model: passages with the same words get the same
    unit vector, passages about different things get different ones."""
    def encode(passages):
        calls.append(len(passages))
        vectors = np.zeros((len(passages), 256), dtype=np.float32)
        for row, passage in enumerate(passages):
            for word in passage.lower().split():
                # Only the words that carry the topic, as a real model weighs meaning
                # over filler: "supplier risk number 7 could harm..." is about suppliers.
                if word in TOPIC_WORDS:
                    vectors[row, zlib.crc32(word.encode()) % 256] += 1
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    return encode


def test_new_risks_are_found_by_meaning_and_folded_into_the_measurements(tmp_path):
    from crispyguide.filings import embed

    data, universe, sec = lake_and_sec(tmp_path)
    root = tmp_path / "filings"
    corpus.fetch(root, universe.head(2), edgar.Edgar(CONTACT, session=sec, sleep=lambda s: None))
    calls = []
    table = embed.run(root, hashing_encoder(calls)).set_index("accession")
    same, changed = table.loc["0000001000-22-000001"], table.loc["0000001001-22-000001"]
    # S00 repeated itself: everything was said before, nothing new, nothing dropped.
    assert same["risk_semantic"] == pytest.approx(1.0, abs=1e-3)
    assert same["risk_new_share"] == 0 and same["risk_dropped_share"] == 0
    # S01 replaced its risk factors: this year's are new, last year's are gone.
    assert changed["risk_new_share"] > 0.9 and changed["risk_dropped_share"] > 0.9
    assert changed["risk_semantic"] < 0.6 and changed["passages"] == 3
    assert math.isnan(table.loc["0000001000-20-000001", "risk_semantic"])  # no year before

    embedded = len(calls)
    embed.run(root, hashing_encoder(calls))
    assert len(calls) == embedded  # vectors are kept: nothing is embedded twice
    measured = corpus.measure(root, tmp_path, workers=1).set_index("accession")
    assert measured.loc["0000001001-22-000001", "risk_new_share"] > 0.9
    assert measured.loc["0000001001-22-000001", "risk_cosine"] < 0.9  # both views agree


def test_passages_are_about_a_paragraph_each():
    blocks = "\n".join(["Heading", sentences("supplier risk", 8), "Short note.",
                        sentences("cyber threat", 60)])
    cut = text.passages(blocks)
    assert all(40 <= len(p.split()) <= 240 for p in cut) and cut[0].startswith("Heading The")
    assert " ".join(cut).split() == blocks.split()  # nothing lost, nothing repeated
    assert text.passages("") == []


def test_a_report_counts_from_the_day_after_it_is_filed_until_it_is_stale():
    table = pd.DataFrame({
        "ticker": ["A", "A", "B", "C"],
        "filed": pd.to_datetime(["2020-02-01", "2021-02-01", "2021-03-10", "2019-01-05"]),
        "risk_cosine": [0.9, 0.5, 0.7, 0.8]})
    on = study.placed(table, pd.Timestamp("2021-03-10"), "risk_cosine")
    # A's latest report; B's is filed that very day, so not yet; C's is over a year old.
    assert on.to_dict() == {"A": 0.5}
    assert study.placed(table, pd.Timestamp("2021-03-11"), "risk_cosine").to_dict() == {
        "A": 0.5, "B": 0.7}


def test_the_study_compares_fifths_of_companies(tmp_path):
    data = build_lake(tmp_path / "lake")
    tickers = [f"S{k:02d}" for k in range(30)]
    table = pd.DataFrame({"ticker": tickers, "filed": DATES[260],
                          "risk_cosine": [0.5 + k / 100 for k in range(30)]})
    result = study.study(data, table, "risk_cosine")
    # A measure that rises with change sorts the other way round, so fifth 1 is
    # still the most changed and the gap keeps its meaning.
    flipped = study.study(data, table.assign(risk_new_share=1 - table["risk_cosine"]),
                          "risk_new_share")
    assert flipped["excess a year"].tolist() == pytest.approx(result["excess a year"].tolist())
    assert list(result["group"]) == ["1 (changed most)", "2", "3", "4", "5 (changed least)",
                                     "similar minus changed"]
    assert result["companies a month"].iloc[0] == 6 and result["months"].min() >= 3
    assert result.attrs["from"] > DATES[260]
    with pytest.raises(ValueError, match="not enough"):
        study.study(data, table.head(5), "risk_cosine")

    # By size: only companies in the band on the day they are placed, compared with
    # each other. Every synthetic stock is worth about $1bn.
    everyone = study.study(data, table, "risk_cosine", min_mcap=1.0)
    assert everyone["excess a year"].tolist() == pytest.approx(result["excess a year"].tolist())
    caps = study.market_caps(data, [DATES[281]])
    floor = float(caps.loc[DATES[281]].reindex(tickers).quantile(0.2))
    larger = study.study(data, table, "risk_cosine", min_mcap=floor)
    assert larger["companies a month"].iloc[0] < 6
    with pytest.raises(ValueError, match="not enough"):
        study.study(data, table, "risk_cosine", min_mcap=1e9)
    bands = study.by_size(data, table, "risk_cosine")
    assert list(bands["size"])[:2] == ["$300M and over", "$300M to $2bn"]
    assert bands["gap a year"].iloc[0] == pytest.approx(
        result.set_index("group").loc["similar minus changed", "excess a year"])


def test_the_command_line_reports_status_and_needs_a_contact(tmp_path, monkeypatch, capsys):
    from crispyguide import cli

    build_lake(tmp_path / "lake")
    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    monkeypatch.setenv("CG_FILINGS_DIR", str(tmp_path / "filings"))
    monkeypatch.delenv("CG_SEC_CONTACT", raising=False)
    assert cli.main(["filings", "status"]) == 0
    out = capsys.readouterr().out
    assert "reports held: 0" in out and "CG_SEC_CONTACT): not set" in out
    assert cli.main(["filings", "fetch"]) == 2  # refuses without saying who it is
    assert cli.main(["filings", "study"]) == 2  # nothing measured yet
    monkeypatch.delenv("CG_FILINGS_DIR")
    monkeypatch.setenv("CG_NAS_DIR", str(tmp_path / "not-mounted"))
    assert cli.main(["filings", "status"]) == 2  # and it won't write where the NAS isn't
