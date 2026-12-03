"""Companies connected by what their reports say: who reads alike, and who names whom."""

from collections import Counter

import pandas as pd
import pytest
from test_trends import made  # noqa: F401  (the indexed corpus of ten companies)

from crispyguide import cli
from crispyguide.filings import kinship, trends


def words(text: str) -> list[str]:
    return kinship._TOKEN.findall(text.lower())


def test_a_name_is_reduced_to_the_words_a_report_would_use():
    assert kinship.name_tokens("EXXON MOBIL CORP") == ("exxon", "mobil")
    assert kinship.name_tokens("The Home Depot, Inc.") == ("home", "depot")
    assert kinship.name_tokens("AT&T INC") == ("at&t",)
    assert kinship.name_tokens("Alphabet Inc. Class A") == ("alphabet",)
    assert kinship.name_tokens("Berkshire Hathaway Holdings Group") == ("berkshire", "hathaway")
    assert kinship.name_tokens("Inc") == ()
    assert kinship.name_tokens("MERCK & CO INC") == ("merck",)
    assert kinship.name_tokens("AMAZON COM INC") == ("amazon",)
    # With only the legal ending gone: what tells Liberty Global from Liberty Media.
    assert kinship.name_tokens("LIBERTY GLOBAL LTD") == ("liberty",)
    assert kinship.name_tokens("LIBERTY GLOBAL LTD", legal_only=True) == ("liberty", "global")
    assert kinship.name_tokens("AMAZON COM INC", legal_only=True) == ("amazon", "com")
    assert kinship.name_tokens("The Travelers Companies, Inc.", legal_only=True) == (
        "travelers", "companies")


def test_reports_are_alike_as_far_as_their_distinctive_words_overlap(monkeypatch):
    monkeypatch.setattr(kinship, "MIN_REPORTS", 2)
    monkeypatch.setattr(kinship, "MAX_SHARE", 0.5)
    common = "we face risks and our results may suffer "
    texts = [common + "drilling wells crude barrels refinery " * 3,
             common + "crude barrels refinery wells drilling",
             common + "tablets patients trials dosage clinic",
             common + "patients trials clinic dosage tablets tablets",
             common + "refinery crude barrels patients trials",  # between the two
             common + "nothing in particular here"]
    near, close = kinship.alike([Counter(words(t)) for t in texts], peers=2)
    assert near[0, 0] == 1 and near[1, 0] == 0 and near[2, 0] == 3 and near[3, 0] == 2
    assert close[0, 0] > 0.8 and close[2, 0] > 0.8
    assert set(near[4]) <= {0, 1, 2, 3} and 0 < close[4, 0] < close[0, 0]
    assert close[5].max() == 0  # shares only the words everyone uses
    assert near.shape == (6, 2) and (near != [[k] for k in range(6)]).all()  # never itself


def written(text: str, name: str) -> list[str | None]:
    """How each appearance of a name's words in a text is written."""
    words, lower, gaps = kinship._split(text)
    form = tuple(name.lower().split())
    small = {w for w in words if w[0].islower()}
    return [kinship._written(words, lower, gaps, at, len(form), small)
            for at in range(len(words)) if tuple(lower[at : at + len(form)]) == form]


def test_a_name_counts_where_it_is_written_as_one():
    assert written("We sell to Walmart and others.", "walmart") == ["name"]
    assert written("Our root cause analysis. We insure with Root, Inc. today.", "root") == [
        "word", "formal"]
    assert written("Loans from Merck & Co. and Eli Lilly and Company.", "merck") == ["formal"]
    assert written("Loans from Merck & Co. and Eli Lilly and Company.", "eli lilly") == ["formal"]
    # Part of a longer name: after another name's word, or at the head of one.
    assert written("We bank at First Bancorp and at People's Bancorp today.", "bancorp") == [
        "word", "word"]
    assert written("We left U.S. Bancorp for The Bancorp last year.", "bancorp") == [
        "word", "name"]
    # A sentence's first word is part of the name unless the report also writes it small.
    assert written("Avidia Bancorp, Inc. is separate. Centre 1 Bancorp, Inc. merged.",
                   "bancorp") == ["word", "word"]
    assert written("While Apple grows, we wait a while.", "apple") == ["name"]
    assert written("We compete with Vertex Pharmaceuticals here.", "vertex") == ["leading"]
    assert written("Our Principal Financial Officer signed our report.",
                   "principal financial") == ["leading"]
    assert written("Lenders include JPMorgan Chase Bank, N.A.", "jpmorgan chase") == ["leading"]
    # Small words inside a name stay small; the name's own words don't.
    assert written("Bank of America lends. A bank of america does not.", "bank of america") == [
        "name", "word"]
    assert written("We sell on Amazon.com and in stores.", "amazon com") == ["name"]
    # One word opening a sentence has a capital whatever it is: it can't be told.
    assert written("Target markets grew. We sell at Target too.", "target") == [None, "name"]
    assert written("Many use SNAP benefits. We like Snap.", "snap") == ["capitals", "name"]
    # A heading in capitals says nothing.
    assert written("ITEM 1A. RISKS OF WASTE MANAGEMENT AND DISPOSAL RULES", "waste management") == [
        None]
    assert written("We work with NVIDIA and others.", "nvidia") == ["capitals"]
    assert written("Waste\n\nand then Management", "waste management") == []


NAMES = {
    "AAA": "ALPHA WIDGETS INC", "BBB": "BETA GADGETS CORP", "CCC": "GAMMA TOOLS CO",
    "CHEV": "CHEVRON CORP", "JPM": "JPMORGAN CHASE & CO", "ROOT": "ROOT INC",
    "VERX": "VERTEX INC", "VRTX": "VERTEX PHARMACEUTICALS INC", "SNAP": "SNAP INC",
    "FBNC": "FIRST BANCORP", "TBBK": "BANCORP INC", "PYPL": "PAYPAL HOLDINGS INC",
    "WM": "WASTE MANAGEMENT INC", "PFG": "PRINCIPAL FINANCIAL GROUP INC", "APX": "APEX INC",
    "AMC": "APEX MINING CORP", "CUBI": "CUSTOMERS BANCORP INC",
}
REPORTS = {
    "AAA": "Our lenders are JPMorgan Chase Bank, N.A. and others. The Chevron doctrine was "
           "overruled, and courts no longer follow Chevron. We address the root cause of "
           "defects. Root, Inc. insures our fleet. Many customers use SNAP benefits. We compete "
           "with Vertex Pharmaceuticals; Vertex has more money. Our waste management costs "
           "rose. Our Principal Financial Officer signed. We take PayPal. We borrow from "
           "Customers Bancorp.",
    "BBB": "Chevron Corporation buys from us, and Chevron pays on time. We insure with "
           "Principal Financial Group. PayPal Holdings, Inc. processes our payments. The "
           "Bancorp, Inc. is our bank. We left People's Bancorp, Inc. last year.",
    "CCC": "We buy parts from Apex and from others. Our principal risks are financial. The "
           "root of the problem is cost. A root canal hurts. JPMorgan Chase lends to us. "
           "WASTE MANAGEMENT AND RISK FACTORS OVERVIEW. Waste Management, Inc. hauls our "
           "trash.",
    "CHEV": "Chevron produces oil. We at Chevron drill.",
    "JPM": "We are JPMorgan Chase, a bank.",
    "ROOT": "Root sells insurance by the mile at Root.",
    "VERX": "Tax software from Vertex helps.",
    "VRTX": "Vertex Pharmaceuticals makes medicines.",
    "SNAP": "People like Snap a lot.",
    "FBNC": "We are First Bancorp of the hills.",
    "TBBK": "The Bancorp is a bank.",
    "PYPL": "People pay with PayPal daily.",
    "WM": "Waste Management hauls.",
    "PFG": "Principal Financial Group manages money.",
    "APX": "Parts come from Apex daily.",
    "AMC": "We are Apex Mining. Investors call us Apex and we like it.",
    "CUBI": "Customers Bancorp, Inc. is a bank for customers. The Bancorp, Inc. is not us.",
}


def test_another_companys_name_in_a_report_is_a_link(monkeypatch):
    monkeypatch.setattr(kinship, "NAME_SHARE", 0.9)  # seventeen reports, not four thousand
    tickers = list(REPORTS)
    found, looked = kinship.named(list(REPORTS.values()), NAMES, tickers)
    links = {(r.ticker, r.names): (r.times, r.sure) for r in found.itertuples()}
    how = looked.set_index("ticker")
    assert links == {
        # A bank is named at the head of its subsidiary's name: "JPMorgan" is no word.
        ("AAA", "JPM"): (1, True), ("CCC", "JPM"): (1, True),
        # One word alone may be the doctrine; written out, it is the company.
        ("AAA", "CHEV"): (2, False), ("BBB", "CHEV"): (2, True),
        # "root" is mostly a word, so only "Root, Inc." counts; likewise Waste Management.
        ("AAA", "ROOT"): (1, True), ("CCC", "WM"): (1, True),
        ("AAA", "VRTX"): (1, True),
        # Its own longer name is the company too.
        ("AAA", "PYPL"): (1, False), ("BBB", "PYPL"): (1, True),
        ("BBB", "PFG"): (1, True), ("BBB", "TBBK"): (1, True), ("CCC", "APX"): (1, False),
        ("AAA", "CUBI"): (1, True),
    }
    # Not named: Vertex Inc where the report writes "Vertex Pharmaceuticals"; Snap by
    # "SNAP"; The Bancorp by "Customers Bancorp" or "People's Bancorp, Inc.", nor by
    # anything in the report of a company with Bancorp in its own name; Apex Inc by
    # Apex Mining calling itself Apex; the Principal Financial Officer.
    assert how.loc["ROOT", "how"] == how.loc["WM", "how"] == how.loc["TBBK", "how"] == "formal"
    assert how.loc["SNAP", "how"] == "formal" and how.loc["VERX", "how"] == "name"
    assert how.loc["PFG", "written"] == "principal financial group"
    assert how.loc["PYPL", "written"] == "paypal" and how.loc["JPM", "written"] == "jpmorgan chase"
    assert (how.loc["ROOT", "seen"], how.loc["ROOT", "proper"]) == (4, 1)
    # Two companies with one name: neither can be told.
    twins = dict(NAMES, AMC="APEX CORP")
    _, looked = kinship.named(list(REPORTS.values()), twins, tickers)
    assert set(looked.set_index("ticker").loc[["APX", "AMC"], "how"]) == {""}
    # A name in a great many reports is everyone's, not a link.
    monkeypatch.setattr(kinship, "NAME_SHARE", 0.1)
    fewer, looked = kinship.named(list(REPORTS.values()), NAMES, tickers)
    assert set(fewer["names"]) == {"ROOT", "WM", "VRTX", "PFG", "TBBK", "APX", "CUBI"}
    assert set(looked[looked["how"] == "everywhere"]["ticker"]) == {"JPM", "CHEV", "PYPL"}


def test_sure_links_come_first_and_one_word_links_are_told_apart():
    companies = pd.DataFrame({
        "ticker": ["AAA", "BBB", "CHEV"], "name": ["Alpha", "Beta", "Chevron"],
        "sector": ["Industrials", "Healthcare", "Energy"], "filed": pd.Timestamp("2026-02-01"),
        "reads_like": ["Industrials", "Healthcare", "Energy"], "reads_like_share": 1.0})
    mentions = pd.DataFrame({"ticker": ["AAA", "BBB", "CHEV"], "names": ["CHEV", "CHEV", "AAA"],
                             "times": [5, 2, 1], "sure": [False, True, True]})
    names = pd.DataFrame({"ticker": ["CHEV", "AAA"], "written": ["chevron", "alpha"],
                          "how": ["name", "formal"], "seen": [9, 3], "proper": [9, 0]})
    peers = pd.DataFrame(columns=["ticker", "peer", "rank", "alike", "peer_sector"])
    held = kinship.Kinship(companies, peers, mentions, names, {"companies": 3})
    assert kinship.most_named(held).to_dict("records") == [
        {"names": "CHEV", "name": "Chevron", "sector": "Energy", "reports": 1, "more": 1},
        {"names": "AAA", "name": "Alpha", "sector": "Industrials", "reports": 1, "more": 0}]
    found = kinship.one(held, "chev")
    assert found["named_by"]["ticker"].tolist() == ["BBB", "AAA"]  # the sure one first
    lines = " ".join(kinship.describe(held, "CHEV"))
    assert "It is named in 1 other company's report, most often by: BBB (2)." in lines
    assert '1 more report uses the word "Chevron" alone' in lines and "AAA (5)" in lines
    assert "Its report names: AAA (1)." in lines
    lines = " ".join(kinship.describe(held, "AAA"))
    assert "By one word alone, which may mean something else: CHEV (5)." in lines
    assert "only where the name is written out with its legal ending" in lines


def test_kinship_is_built_from_the_index_and_read_back(made, monkeypatch, capsys):  # noqa: F811
    tmp, root, data, _, _ = made
    known = trends.companies(data)
    with pytest.raises(ValueError, match="hasn't been worked out yet"):
        kinship.load(tmp)
    reports = kinship.latest(tmp)
    assert len(reports) == 10 and (reports["filed"] == "2023-02-15").all()
    assert reports["accession"].str.endswith("-22-000001").all()
    assert reports["text"].str.contains("supplier risk").all()
    monkeypatch.setattr(kinship, "MIN_WORDS", 10)
    monkeypatch.setattr(kinship, "MIN_REPORTS", 1)
    monkeypatch.setattr(kinship, "MAX_SHARE", 0.9)
    # Names are read from the reports as written: without the corpus, nothing is built.
    with pytest.raises(ValueError, match="couldn't be read from the corpus"):
        kinship.build(tmp / "nowhere", tmp, known)
    with pytest.raises(ValueError, match="hasn't been worked out yet"):
        kinship.load(tmp)
    as_written = kinship.originals(root, reports)
    assert len(as_written) == 10 and all("Revenue Trend" in text for text in as_written)
    built = kinship.build(root, tmp, known)
    assert built["companies"] == 10 and built["mentions"] == 0
    held = kinship.load(tmp)
    assert len(held.names) == 10 and list(held.mentions.columns) == [
        "ticker", "names", "times", "sure"]
    # Eight companies write about tariffs: each one's closest readers are others of them.
    tariff = {f"S{k:02d}" for k in range(8)}
    closest = held.peers[held.peers["rank"] == 1].set_index("ticker")
    assert set(closest.loc[sorted(tariff), "peer"]) <= tariff
    assert (closest.loc[sorted(tariff), "alike"] > 0.9).all()
    assert closest.loc["S08", "alike"] == 0  # nothing sets its report apart
    one = kinship.one(held, "s00")
    assert len(one["peers"]) == 9 and one["names"].empty and one["named_by"].empty
    assert one["row"]["name"] == "Stock 0"
    lines = " ".join(kinship.describe(held, "S00"))
    assert "the reports that read most like it are" in lines
    assert set(kinship.unlike_their_sector(held).columns) == {
        "ticker", "name", "sector", "reads_like", "reads_like_share"}
    assert kinship.most_named(held).empty
    with pytest.raises(ValueError, match="XYZ has no recent annual report"):
        kinship.one(held, "xyz")

    monkeypatch.setenv("CG_DATA_DIR", str(tmp))
    monkeypatch.setenv("CG_FILINGS_DIR", str(root))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    code = cli.main(["filings", "kinship", "--build"])
    out = capsys.readouterr().out
    assert code == 0 and "10 companies" in out
    code = cli.main(["filings", "kinship", "S00"])
    out = capsys.readouterr().out
    assert code == 0 and "the reports that read most like it are" in " ".join(out.split())
    assert cli.main(["filings", "kinship", "XYZ"]) == 2

    from streamlit.testing.v1 import AppTest

    from test_web import APP

    monkeypatch.setenv("CG_WEB_PASSWORD", "")
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    assert any("From the latest annual report of 10 companies" in c.value for c in at.caption)
    at.text_input(key="kin.ticker").set_value("S00").run()
    assert not at.exception
    assert any(m.value.startswith("**S00 (Stock 0,") for m in at.markdown)
    peers = next(t.value for t in at.dataframe if list(t.value.columns)[:2] == ["peer", "name"])
    assert len(peers) == 9
