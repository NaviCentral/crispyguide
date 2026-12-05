"""The quarterly reports: fetched into a corpus of their own, their discussion and risk
factors found, the risks added mid-year told from those repeated, and a phrase or a
theme followed quarter by quarter."""

import pandas as pd
import pytest
from synthetic import DATES, build_lake
from test_filings import CONTACT, FakeSec, Reply, report, sentences, submissions

from crispyguide import cli
from crispyguide.filings import corpus, edgar, embed, quarterly, text, trends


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
    # Part II's headings run on in one line: only the table of contents has an Item 1A
    # at the start of a line, and it runs into the financial statements. Not risks.
    run_on = quarterly_report(talk, risk).replace(
        b"<p>Item 1. Legal Proceedings</p><p>None.</p>\n<p>Item 1A. Risk Factors</p>",
        b"<p>PART II Item 1. Legal Proceedings: none. Item 1A. Risk Factors.</p>").replace(
        b"<p>Item 2. Unregistered Sales 23</p><p>Item 6. Exhibits 24</p>",
        b"<p>Unregistered Sales (Item 2) 23; Exhibits (Item 6) 24</p>").replace(
        b"<tr><td>Revenue</td><td>100</td></tr>",
        b"".join(b"<tr><td>Long-term debt maturing in %d</td><td>100</td></tr>" % y
                 for y in range(2000, 2100)))
    assert b"(Item 2) 23" in run_on and b"PART II Item 1." in run_on
    found = text.quarterly_sections(text.to_text(run_on))
    assert "Demand Trend number 59" in found["mdna"] and found["risk"] == ""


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


# ---------------------------------------------------------------- a small corpus

FILED_10K = {2019: "2020-02-14", 2020: "2021-02-12", 2021: "2022-02-11"}
FILED_10Q = {"q1": "2021-05-10", "q2": "2021-08-09", "q3": "2021-11-08"}


def annual_risks(k: int, year: int) -> str:
    """Everyone has supplier risk. Companies 0-3 add tariffs in the report filed in
    2021, 4 and 5 in 2022; company 8 adds drought in 2021."""
    said = [sentences("supplier risk", 60)]
    if (k <= 3 and year >= 2020) or (k in (4, 5) and year >= 2021):
        said.append(sentences("tariff duty", 60))
    if k == 8 and year >= 2020:
        said.append(sentences("drought water", 60))
    return "\n".join(said)


def quarterly_risks(k: int, which: str) -> str:
    """4 and 5 add tariffs in the second quarter's report and repeat them in the third;
    2 repeats its annual risk factors word for word every quarter; 9 rewords them."""
    if k in (4, 5) and which in ("q2", "q3"):
        return sentences("tariff duty", 60)
    if k == 2:
        return annual_risks(2, 2020)
    if k == 9:
        return " ".join(f"Our supplier risk item {n} may hurt the results we report."
                        for n in range(60))
    return ""


def quarterly_talk(k: int, which: str) -> str:
    talk = sentences("Demand Trend", 60)
    return talk + (" Inflation raised our costs." if k <= 4 and which == "q3" else "")


@pytest.fixture(scope="module")
def judged(tmp_path_factory, monkeypatch_module):
    """Ten companies' annual reports for three years and quarterly reports for 2021,
    fetched, embedded, indexed, themed and read."""
    from test_trends import encoder

    tmp = tmp_path_factory.mktemp("quarterly")
    data = build_lake(tmp / "lake")
    universe = corpus.pilot_universe(data, since=str(DATES[0].date()))
    pages = {}
    for k, company in enumerate(universe.itertuples()):
        filings = []
        for year, filed in FILED_10K.items():
            accession = f"{company.cik:010d}-{year % 100}-000001"
            filings.append((accession, "10-K", filed, f"{year}-12-31", f"k{year}.htm"))
            pages[f"{edgar.ARCHIVES}/{company.cik}/{accession.replace('-', '')}/k{year}.htm"] = \
                Reply(content=report(annual_risks(k, year), sentences("Revenue Trend", 60)))
        for n, (which, filed) in enumerate(FILED_10Q.items(), start=2):
            accession = f"{company.cik:010d}-21-00000{n}"
            filings.append((accession, "10-Q", filed, filed[:8] + "01", f"{which}.htm"))
            pages[f"{edgar.ARCHIVES}/{company.cik}/{accession.replace('-', '')}/{which}.htm"] = \
                Reply(content=quarterly_report(quarterly_talk(k, which),
                                               quarterly_risks(k, which)))
        pages[f"{edgar.SUBMISSIONS}/CIK{company.cik:010d}.json"] = submissions(company.cik,
                                                                                filings)
    root = tmp / "filings"
    client = edgar.Edgar(CONTACT, session=FakeSec(pages), sleep=lambda s: None).remembering()
    corpus.fetch(root, universe, client, since="2019-01-01")
    quarterly.fetch(root, universe, client, since="2019-01-01")
    embed.run(root, encoder)
    trends.build(root, tmp, workers=1)
    monkeypatch_module.setattr(trends, "MIN_COMPANIES", 1)
    trends.build_themes(tmp, k=2)
    return tmp, root, encoder


@pytest.fixture(scope="module")
def monkeypatch_module():
    patcher = pytest.MonkeyPatch()
    yield patcher
    patcher.undo()


def test_a_passage_said_before_is_told_by_its_runs_of_words():
    before = quarterly._runs(quarterly.words("The supplier risk, number one, could harm our "
                                             "results."))
    assert quarterly.words("Supplier-risk #1: 20%.") == ["supplier", "risk", "1", "20"]
    assert quarterly.said_before("The supplier risk number one could harm our results.",
                                 before) == 1.0
    assert quarterly.said_before("A wholly new tariff on our imported steel parts", before) == 0
    assert 0 < quarterly.said_before("The supplier risk number one could hurt us", before) < 1


def test_quarterly_reports_are_read_and_the_risks_they_add_found(judged):
    tmp, root, encode = judged
    got = quarterly.gather(root, tmp, workers=1)
    assert (got["reports"], got["read"], got["unreadable"]) == (30, 30, 0)
    assert quarterly.gather(root, tmp, workers=2)["read"] == 0  # never read twice
    found = quarterly.newly_said(root, tmp, encode)
    assert (found["reports"], found["compared"]) == (30, 30)
    assert found["with_risk"] == 3 * 2 + 2 * 2  # 2 and 9 every quarter; 4 and 5 twice
    assert found["candidates"] >= found["new"] > 0
    assert quarterly.newly_said(root, tmp, encode)["reports"] == 0  # never judged twice
    added, vectors = quarterly.new_passages(tmp)
    assert len(added) == len(vectors) == found["new"]
    # Only the tariffs 4 and 5 added in August: not the repeat in November, nor what 2
    # repeats word for word, nor what 9 rewords.
    assert set(added["cik"]) == {1004, 1005}
    assert set(added["filed"].dt.strftime("%Y-%m-%d")) == {FILED_10Q["q2"]}
    assert added["text"].str.contains("tariff duty").all()


def test_the_risks_added_are_counted_by_theme_and_quarter(judged):
    tmp, root, encode = judged
    quarterly.gather(root, tmp, workers=1)
    quarterly.newly_said(root, tmp, encode)
    built = quarterly.build_themes(tmp)
    assert built["latest"] == "2021Q4" and quarterly.current(tmp)
    held = trends.themes(tmp)
    quarters = quarterly.Quarters(tmp)
    tariff = int(quarters.counts["theme"].iloc[0])
    one = quarters.theme(tariff)
    assert one["quarters"].to_dict("records") == [
        {"quarter": "2021Q2", "companies": 0, "share": 0.0},
        {"quarter": "2021Q3", "companies": 2, "share": 0.2},
        {"quarter": "2021Q4", "companies": 0, "share": 0.0}]
    assert quarters.usual_quarters() == ["2020Q4", "2019Q4", "2018Q4"]
    assert quarters.spreading(held).empty  # nothing added in the latest quarter
    assert one["examples"] == []
    assert quarters.compared.to_dict() == {"2021Q2": 10, "2021Q3": 10, "2021Q4": 10}


def test_a_phrase_is_followed_quarter_by_quarter_through_the_discussion(judged):
    tmp, root, _ = judged
    quarterly.gather(root, tmp, workers=1)
    by = quarterly.phrase(tmp, "inflation").set_index("quarter")
    assert by.loc["2021Q4", ["companies", "using"]].tolist() == [10, 5]
    assert by.loc["2021Q4", "share"] == 0.5
    assert by.loc["2021Q1", "companies"] == 10  # the annual reports' discussion, filed then
    assert by.loc[["2020Q1", "2021Q1", "2021Q2", "2021Q3", "2022Q1"], "using"].sum() == 0


def test_the_command_line_and_the_reports_tab_go_by_quarter(judged, monkeypatch, capsys):
    tmp, root, encode = judged
    monkeypatch.setenv("CG_DATA_DIR", str(tmp))
    monkeypatch.setenv("CG_FILINGS_DIR", str(root))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    monkeypatch.setattr(embed, "encoder", lambda *a, **k: encode)
    assert cli.main(["filings", "quarterly", "--build"]) == 0
    out = capsys.readouterr().out
    assert "quarterly reports held: 30 from 10 companies" in out
    assert "counted to 2021Q4" in out
    assert cli.main(["filings", "phrase", "inflation", "--quarterly"]) == 0
    out = capsys.readouterr().out
    assert "2021Q4           10         5   50.0%" in out
    assert cli.main(["filings", "themes", "--quarterly", "--fading"]) == 0
    assert "Risks quarterly reports added in 2021Q4" in capsys.readouterr().out
    tariff = int(quarterly.Quarters(tmp).counts["theme"].iloc[0])
    assert cli.main(["filings", "theme", str(tariff)]) == 0
    assert "adding to it: 2021Q2 0.0%  2021Q3 20.0%  2021Q4 0.0%" in \
        capsys.readouterr().out

    from streamlit.testing.v1 import AppTest
    from test_web import APP

    monkeypatch.setenv("CG_WEB_PASSWORD", "")
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    at.text_input(key="reports.phrase").set_value("inflation")
    at.button[[b.label for b in at.button].index("Look")].click().run()
    assert not at.exception
    at.toggle(key="reports.quarterly").set_value(True).run()
    assert not at.exception
    table = next(t.value for t in at.dataframe if "quarter" in t.value.columns)
    assert table.set_index("quarter").loc["2021Q4", "using"] == 5
    at.toggle(key="reports.by_quarter").set_value(True).run()
    assert not at.exception
    assert any("added a passage to the theme" in c.value for c in at.caption)
    assert any("No theme had 10 or more companies adding to it in 2021Q4" in c.value
               for c in at.caption)
    at.toggle(key="reports.by_quarter").set_value(False).run()
    at.selectbox(key="reports.theme").set_value(tariff).run()
    assert not at.exception
    assert any(m.value.startswith("**In quarterly reports**") for m in at.markdown)

    # The Company tab: what company 4's reports newly say, each passage there to read.
    ticker = corpus.index(root).set_index("cik")["ticker"].loc[1004]
    ticker = ticker if isinstance(ticker, str) else ticker.iloc[0]
    next(w for w in at.text_input if w.label == "Ticker").set_value(ticker).run()
    assert not at.exception
    said = [m.value for m in at.markdown]
    assert any(m.startswith(f"Its annual report filed {FILED_10K[2021]} newly says") for m in said)
    assert any(m.startswith("Its quarterly reports since the annual report of") for m in said)
    shown = [e.label for e in at.expander]
    assert any(label.startswith(f"{FILED_10Q['q2']} · ") for label in shown)
    assert any(m.startswith("> ") and "The tariff duty number" in m for m in said)
    assert cli.main(["company", ticker]) == 0
    out = capsys.readouterr().out
    assert f"Its annual report filed {FILED_10K[2021]} newly says" in out
    assert "Added by its quarterly reports, newest first:" in out
    assert f"  {FILED_10Q['q2']} [" in out


def test_one_companys_reports_say_what_is_new_by_theme(judged):
    """The Company tab's part: the latest annual report's newly said risks, by theme,
    and what the quarterly reports added since the annual report before it."""
    from crispyguide import company

    tmp, root, encode = judged
    quarterly.gather(root, tmp, workers=1)
    quarterly.newly_said(root, tmp, encode)
    quarterly.build_themes(tmp)
    held = trends.themes(tmp)
    tickers = corpus.index(root).drop_duplicates("cik").set_index("cik")["ticker"]

    # Company 4 first raised tariffs in its August 10-Q, then in its annual report.
    found = company.reports(tmp, tickers[1004], themes=held)
    assert found["annual"]["filed"] == pd.Timestamp(FILED_10K[2021]) and found["annual"]["compared"]
    assert found["previous"]["filed"] == pd.Timestamp(FILED_10K[2020])
    new = found["new"]
    assert len(new) and new["text"].str.contains("tariff duty").all()
    assert new["closest"].is_monotonic_increasing and new["label"].nunique() == 1
    by = found["themes"].iloc[0]
    assert by["passages"] == len(new) and by["share"] == pytest.approx(0.2)  # 4 and 5 of 10
    assert by["usual"] == pytest.approx(0.4)  # 0-3 in the report filed in 2021
    added = found["quarterly"]
    assert set(added["filed"]) == {pd.Timestamp(FILED_10Q["q2"])}
    assert not added["since_annual"].any() and (added["label"] == by["label"]).all()
    said = company.describe_reports(found)
    assert said[0].startswith(f"Its annual report filed {FILED_10K[2021]} newly says {len(new)} "
                              "risk passages")
    assert said[1] == ("By theme, with the share of companies adding to each in 2022 against the "
                       f"5 years before: {by['label']} ({len(new)}; 20.0% against 40.0%).")
    assert said[2] == (f"Its quarterly reports since the annual report of {FILED_10K[2020]} added "
                       f"{len(added)} risk passages: {len(added)} in the one filed "
                       f"{FILED_10Q['q2']}.")

    # Company 9 says the same each year and only rewords it in its quarterly reports.
    quiet = company.describe_reports(company.reports(tmp, tickers[1009]))
    assert quiet[0].endswith("newly says nothing in its risk factors: every passage comes "
                             "close in meaning to one in the report before.")
    assert quiet[1].endswith("added no risk passage that its annual report hadn't already said.")
    assert company.reports(tmp, "XYZ")["annual"] is None
    assert company.describe_reports(company.reports(tmp, "XYZ")) == [
        "No annual report of its is in the filings index."]
    assert company.reports(tmp / "elsewhere", tickers[1004]) is None
