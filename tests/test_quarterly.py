"""The quarterly reports: fetched into a corpus of their own, their discussion and risk
factors found, the risks added mid-year told from those repeated, and a phrase or a
theme followed quarter by quarter."""

import pandas as pd
from synthetic import DATES, build_lake
from test_filings import CONTACT, FakeSec, Reply, report, sentences, submissions

from crispyguide.filings import corpus, edgar, quarterly, text


def quarterly_report(discussion: str, risk: str = "") -> bytes:
    """A 10-Q: its items numbered afresh in each part, with a table of contents."""
    return f"""<html><body><p>QUARTERLY REPORT PURSUANT TO SECTION 13 OR 15(d)</p>
<p>PART I</p><p>Item 1. Financial Statements 3</p><p>Item 2. Management's Discussion 12</p>
<p>Item 3. Market Risk 20</p><p>Item 4. Controls 21</p><p>PART II</p>
<p>Item 1. Legal Proceedings 22</p><p>Item 1A. Risk Factors 22</p>
<p>Item 2. Unregistered Sales 23</p><p>Item 6. Exhibits 24</p>
<p>Item 1. Financial Statements</p><table><tr><td>Revenue</td><td>100</td></tr></table>
<p>Item 2. Management&#8217;s Discussion and Analysis</p><div>{discussion}</div>
<p>Item 3. Quantitative and Qualitative Disclosures About Market Risk</p><p>Rates.</p>
<p>Item 4. Controls and Procedures</p><p>Effective.</p>
<p>Item 1. Legal Proceedings</p><p>None.</p>
<p>Item 1A. Risk Factors</p><div>{risk or "There have been no material changes to the risk "
                                       "factors in our annual report."}</div>
<p>Item 2. Unregistered Sales of Equity Securities</p><p>None.</p>
<p>Item 6. Exhibits</p><p>31.1 Certification.</p></body></html>""".encode()


def test_a_quarterly_reports_discussion_and_added_risks_are_found():
    talk, risk = sentences("Demand Trend", 60), sentences("tariff risk", 60)
    found = text.quarterly_sections(text.to_text(quarterly_report(talk)))
    assert found["mdna"].startswith("Item 2. Management’s Discussion and Analysis\nThe Demand")
    assert "Demand Trend number 59" in found["mdna"] and "Rates" not in found["mdna"]
    assert found["risk"] == ""  # "no material changes": no section
    found = text.quarterly_sections(text.to_text(quarterly_report(talk, risk)))
    assert found["risk"].startswith("Item 1A. Risk Factors\nThe tariff risk number 0")
    assert "Unregistered" not in found["risk"]


def test_a_remembering_client_asks_for_a_companys_list_once():
    url = f"{edgar.SUBMISSIONS}/CIK0000001000.json"
    listed = submissions(1000, [("0001-24-000001", "10-K", "2024-02-01", "2023-12-31", "k.htm"),
                                ("0001-24-000002", "10-Q", "2024-05-01", "2024-03-31", "q.htm"),
                                ("0001-24-000003", "8-K", "2024-05-02", "", "e.htm")])
    sec = FakeSec({url: listed})
    client = edgar.Edgar(CONTACT, session=sec, sleep=lambda s: None).remembering()
    assert [f.form for f in client.filings(1000)] == ["10-K"]
    assert [f.form for f in client.filings(1000, edgar.QUARTERLY)] == ["10-Q"]
    assert len(sec.calls) == 1
    plain = edgar.Edgar(CONTACT, session=sec, sleep=lambda s: None)
    plain.filings(1000), plain.filings(1000, edgar.QUARTERLY)
    assert len(sec.calls) == 3  # without remembering, asked each time


def test_quarterly_reports_are_fetched_into_a_corpus_of_their_own(tmp_path):
    data = build_lake(tmp_path / "lake")
    universe = corpus.pilot_universe(data, since=str(DATES[0].date())).head(3)
    pages = {}
    for company in universe.itertuples():
        filings = [(f"{company.cik:010d}-21-000001", "10-K", "2021-02-15", "2020-12-31", "k.htm"),
                   (f"{company.cik:010d}-21-000002", "10-Q", "2021-05-10", "2021-03-31", "q1.htm"),
                   (f"{company.cik:010d}-21-000003", "10-Q", "2021-08-10", "2021-06-30", "q2.htm")]
        for accession, form, _, _, doc in filings:
            url = f"{edgar.ARCHIVES}/{company.cik}/{accession.replace('-', '')}/{doc}"
            pages[url] = Reply(content=(report(sentences("risk", 60), sentences("talk", 60))
                                        if form == "10-K" else
                                        quarterly_report(sentences("quarter", 60))))
        pages[f"{edgar.SUBMISSIONS}/CIK{company.cik:010d}.json"] = submissions(company.cik,
                                                                                filings)
    sec = FakeSec(pages)
    client = edgar.Edgar(CONTACT, session=sec, sleep=lambda s: None).remembering()
    root = tmp_path / "filings"
    corpus.fetch(root, universe, client, since="2019-01-01")
    got = quarterly.fetch(root, universe, client, since="2019-01-01")
    assert got["reports"] == 6 and not got["failed"]
    held = corpus.index(quarterly.folder(root))
    assert set(held["form"]) == {"10-Q"} and set(corpus.index(root)["form"]) == {"10-K"}
    assert corpus.raw_path(quarterly.folder(root), 1000, "0000001000-21-000002").exists()
    listings = [url for url, _ in sec.calls if "submissions" in url]
    assert len(listings) == 3  # each company's list asked for once, for both corpora
    again = quarterly.fetch(root, universe, client, since="2019-01-01")
    assert again["reports"] == 6 and len(sec.calls) == len(pages)  # nothing asked twice
