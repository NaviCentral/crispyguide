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


def test_another_companys_name_in_a_report_is_a_link(monkeypatch):
    # Six reports, so the shares that mark a name as an ordinary word are set to suit.
    monkeypatch.setattr(kinship, "ONE_WORD_SHARE", 0.5)
    monkeypatch.setattr(kinship, "NAME_SHARE", 0.9)
    reports = [
        "our largest customer is exxon mobil and we compete with acme rockets",
        "we supply acme rockets and exxon mobil corp and target new markets",
        "exxon mobil buys from us and so does nvidia",
        "we are exxon mobil and we target growth with nvidia chips",
        "we make rockets at acme rockets and target mars",
        "target is a word everyone uses when they target things",
    ]
    tickers = ["AAA", "BBB", "CCC", "XOM", "ACME", "TGT"]
    names = {"XOM": ("exxon", "mobil"), "ACME": ("acme", "rockets"), "TGT": ("target",),
             "NVDA": ("nvidia",), "AAA": ("aaa", "co"), "BBB": (), "CCC": ("ccc",)}
    found = kinship.named([words(r) for r in reports], names, tickers)
    links = {(r.ticker, r.names): r.times for r in found.itertuples()}
    assert links[("AAA", "XOM")] == 1 and links[("BBB", "XOM")] == 1 and links[("CCC", "XOM")] == 1
    assert ("XOM", "XOM") not in links and ("ACME", "ACME") not in links  # not its own name
    assert links[("AAA", "ACME")] == 1 and links[("BBB", "ACME")] == 1
    assert links[("CCC", "NVDA")] == 1 and links[("XOM", "NVDA")] == 1
    # "target" is in most of the reports: a word, not a company.
    assert not any(named == "TGT" for _, named in links)
    # A name in most reports is a phrase, however many words it has.
    monkeypatch.setattr(kinship, "NAME_SHARE", 0.4)
    fewer = kinship.named([words(r) for r in reports], names, tickers)
    assert "XOM" not in set(fewer["names"]) and "NVDA" in set(fewer["names"])


def test_kinship_is_built_from_the_index_and_read_back(made, monkeypatch, capsys):  # noqa: F811
    tmp, _, data, _, _ = made
    known = trends.companies(data)
    with pytest.raises(ValueError, match="hasn't been worked out yet"):
        kinship.load(tmp)
    reports = kinship.latest(tmp)
    assert len(reports) == 10 and (reports["filed"] == "2023-02-15").all()
    assert reports["text"].str.contains("supplier risk").all()
    monkeypatch.setattr(kinship, "MIN_WORDS", 10)
    monkeypatch.setattr(kinship, "MIN_REPORTS", 1)
    monkeypatch.setattr(kinship, "MAX_SHARE", 0.9)
    built = kinship.build(tmp, known)
    assert built["companies"] == 10 and built["mentions"] == 0
    held = kinship.load(tmp)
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
