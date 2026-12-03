"""Reports a company filed under an earlier SEC number: the SEC's list of every
filing by day, the days the fundamentals know, and what makes another registrant the
same company."""

import gzip
import math

import pandas as pd
import pytest
from test_filings import CONTACT, FakeSec, Reply, hashing_encoder, lake_and_sec, report, sentences

from crispyguide.filings import corpus, edgar, embed, trends


def master(rows) -> Reply:
    """A quarter's list of filings as the SEC serves it: a heading, then a line each."""
    lines = ["Description:           Master Index of EDGAR Dissemination Feed", "",
             "CIK|Company Name|Form Type|Date Filed|Filename", "-" * 80]
    lines += [f"{cik}|{name}|{form}|{filed}|edgar/data/{cik}/{accession}.txt"
              for cik, name, form, filed, accession in rows]
    return Reply(content=gzip.compress("\n".join(lines).encode("latin-1")))


def test_a_quarters_list_gives_the_annual_reports_filed_in_it():
    url = f"{edgar.QUARTERS}/2025/QTR1/master.gz"
    sec = FakeSec({url: master([
        (34088, "EXXON MOBIL CORP", "10-K", "2025-02-19", "0000034088-25-000010"),
        (34088, "EXXON MOBIL CORP", "10-Q", "2025-01-30", "0000034088-25-000004"),
        (77, "A|B HOLDINGS /DE/", "10-KT", "2025-03-03", "0000000077-25-000001"),
        (78, "FIXED LATER INC", "10-K/A", "2025-03-04", "0000000078-25-000002"),
        (79, "FAR AWAY NV", "20-F", "2025-03-05", "0000000079-25-000003"),
    ])})
    client = edgar.Edgar(CONTACT, session=sec, sleep=lambda s: None)
    found = client.quarter(2025, 1)
    assert found == [
        {"cik": 34088, "name": "EXXON MOBIL CORP", "form": "10-K", "filed": "2025-02-19",
         "accession": "0000034088-25-000010"},
        {"cik": 77, "name": "A|B HOLDINGS /DE/", "form": "10-KT", "filed": "2025-03-03",
         "accession": "0000000077-25-000001"}]  # no quarterly reports, no amendments
    assert [row["form"] for row in client.quarter(2025, 1, ("20-F",))] == ["20-F"]


def test_the_list_of_filings_is_kept_and_only_open_quarters_asked_again(tmp_path):
    quarters = {f"{year}Q{q}": f"{edgar.QUARTERS}/{year}/QTR{q}/master.gz"
                for year in (2022, 2023) for q in (1, 2, 3, 4)}
    sec = FakeSec({url: master([(10 + n, f"Company {n}", "10-K", f"{name[:4]}-{3 * int(name[5]) - 1:02d}-15",
                                 f"acc-{name}"),
                                (90, "Abroad Ltd", "20-F", f"{name[:4]}-{3 * int(name[5]) - 1:02d}-20",
                                 f"abroad-{name}")])
                   for n, (name, url) in enumerate(quarters.items())})
    client = edgar.Edgar(CONTACT, session=sec, sleep=lambda s: None)
    held = corpus.forms(tmp_path, client, "2022-01-01", today="2023-02-20")
    assert len(sec.calls) == 5  # 2022's four quarters and the one under way
    assert len(held) == 10 and set(held["form"]) == {"10-K", "20-F"}
    assert held["filed"].min() == "2022-02-15" and "quarter" not in held
    # Asked again the same day: the quarters that have ended are settled, one is open.
    corpus.forms(tmp_path, client, "2022-01-01", today="2023-02-20")
    assert len(sec.calls) == 6 and sec.calls[-1][0] == quarters["2023Q1"]
    # A quarter is final once it has been over for a while; then nothing is asked.
    assert len(corpus.forms(tmp_path, client, "2022-01-01", today="2023-04-20")) == 12
    assert len(sec.calls) == 8  # 2023's first quarter once more, and its second
    corpus.forms(tmp_path, client, "2022-06-01", today="2023-04-20")
    assert len(sec.calls) == 9  # only the open one
    assert corpus.forms(tmp_path, client, "2022-06-01", today="2023-04-20")["filed"].min() \
        == "2022-08-15"


def test_two_names_are_one_companys_or_share_a_word_or_neither():
    same = [("EXXONMOBIL HOLDINGS CORP", "EXXON MOBIL CORP"), ("WALT DISNEY CO", "WALT DISNEY CO/"),
            ("WALGREENS BOOTS ALLIANCE INC", "WALGREEN CO"), ("PUBLIC STORAGE", "PUBLIC STORAGE INC /CA"),
            ("KKR FINANCIAL HOLDINGS LLC", "KKR Financial Corp"), ("BROADCOM INC", "Broadcom Ltd")]
    assert all(corpus.names_alike(a, b) == "same" for a, b in same)
    assert corpus.names_alike("NORTHWEST BANCSHARES INC", "NORTHWEST BANCORP INC") == "word"
    assert corpus.names_alike("EAGLE NUCLEAR ENERGY CORP", "EAGLE FINANCIAL SERVICES INC") == "word"
    neither = [("ALPHABET INC", "Google Inc."), ("TRANE TECHNOLOGIES PLC", "TESSERA TECHNOLOGIES INC"),
               ("MINRAD INTERNATIONAL INC", "CONSTAR INTERNATIONAL INC"), ("APA CORP", "APACHE CORP")]
    assert all(corpus.names_alike(a, b) == "" for a, b in neither)


def days(*years, on="02-20"):
    return [f"{year}-{on}" for year in years]


def listed(cik, name, when, form="10-K"):
    return [{"cik": cik, "name": name, "form": form, "filed": day, "accession": f"{cik}-{day}"}
            for day in when]


UNIVERSE = pd.DataFrame(
    [("AAA", 10, "ALPHA HOLDINGS INC"), ("BBB", 11, "BETA CORP"), ("CCC", 12, "CHARLIE NV"),
     ("DDD", 13, "EAGLE NUCLEAR ENERGY CORP"), ("EEE", 14, "ECHO INC"), ("FFF", 15, "FOXTROT INC")],
    columns=["ticker", "cik", "name"])
ANNUAL = pd.DataFrame(
    [("AAA", day) for day in days(2016, 2017, 2018, 2019, 2020, 2021, on="03-01")]
    + [("BBB", day) for day in days(2016, 2017, 2018, 2019, 2020, 2021, 2022)]
    + [("CCC", day) for day in days(2018, 2019, 2020, 2021, on="04-01")]
    + [("DDD", day) for day in days(2023, 2024, 2025, on="03-29")]
    + [("EEE", day) for day in days(2016, 2017, 2018, 2019, 2020)]
    + [("FFF", "2020-06-01"), ("FFF", "2020-08-01")], columns=["ticker", "filed"])
FILED = pd.DataFrame(
    listed(10, "Alpha Holdings Inc", days(2020, 2021, on="03-01"))
    # Alpha under its old number: the same name, the four days Alpha's own lacks.
    + listed(20, "ALPHA INC", days(2016, 2017, 2018, 2019, on="03-01"))
    # It filed those days too, and a great deal else: not the same company.
    + listed(26, "Alpha Busy Filer Inc", days(2016, 2017, 2018, 2019, on="03-01"))
    + listed(26, "Alpha Busy Filer Inc", [f"2017-0{m}-11" for m in range(1, 9)], "10-KT")
    + listed(11, "BETA CORP", days(2021, 2022))
    # Beta was Gamma Widgets: another name, the five days Beta's own lacks.
    + listed(21, "Gamma Widgets Inc", days(2016, 2017, 2018, 2019, 2020))
    + listed(27, "Gamma Widgets Offshore Partnership", days(2016, 2017, 2018, 2019, 2020))
    # Chance: a stranger on four of the days, another on three, and Echo, which is
    # somebody else today, on all five.
    + listed(22, "Delta Mining Co", days(2016, 2017, 2018, 2019) + ["2020-03-15"])
    + listed(23, "Omega Trust", days(2016, 2017, 2018))
    + listed(14, "ECHO INC", days(2016, 2017, 2018, 2019, 2020))
    # Charlie files abroad's form on its days: they aren't missing, whoever else filed.
    + listed(12, "Charlie NV", days(2018, 2019, 2020, 2021, on="04-01"), "20-F")
    + listed(24, "Lima Corp", days(2018, 2019, 2020, 2021, on="04-01"))
    # Two days and only a first word in common isn't enough.
    + listed(13, "Eagle Nuclear Energy Corp", ["2025-03-29"])
    + listed(25, "EAGLE FINANCIAL SERVICES INC", days(2023, 2024, on="03-29"))
    + listed(28, "Someone Else Inc", ["2020-06-01"]))


def test_an_earlier_number_is_found_by_the_days_it_filed_on():
    found = corpus.earlier(UNIVERSE, ANNUAL, FILED)
    assert found[["ticker", "filer", "by", "reports", "missing"]].values.tolist() == [
        ["AAA", 20, "name", 4, 4], ["BBB", 21, "dates", 5, 5], ["BBB", 27, "dates", 5, 5],
        ["BBB", 22, "dates", 4, 4]]
    assert found.iloc[0].to_dict() == {
        "ticker": "AAA", "cik": 10, "filer": 20, "name": "ALPHA INC", "first": "2016-03-01",
        "last": "2019-03-01", "reports": 4, "missing": 4, "by": "name"}
    # With a third day, sharing a first word would do.
    more = pd.concat([FILED, pd.DataFrame(listed(25, "EAGLE FINANCIAL SERVICES INC",
                                                 ["2022-03-29"]))])
    longer = pd.concat([ANNUAL, pd.DataFrame([("DDD", "2022-03-29")], columns=ANNUAL.columns)])
    assert corpus.earlier(UNIVERSE, longer, more).query("ticker == 'DDD'")["by"].tolist() == [
        "name"]
    assert corpus.earlier(UNIVERSE, ANNUAL.head(0), FILED).empty


def test_another_name_is_taken_only_if_the_companys_own_report_uses_it(tmp_path):
    found = corpus.earlier(UNIVERSE, ANNUAL, FILED)
    said = {11: {"words": {"gamma": 6, "widgets": 4, "offshore": 2, "partnership": 3, "delta": 1},
                 "risk": "", "mdna": ""}}
    kept = corpus.confirm(tmp_path, found, said.get)
    # Alpha by its name; Gamma Widgets because Beta's report says so, and it rather than
    # the partnership of the same days, whose name is the less plain; never the stranger.
    assert kept[["ticker", "filer", "by"]].values.tolist() == [
        ["AAA", 20, "name"], ["BBB", 21, "dates"]]
    assert corpus.confirm(tmp_path, found, {}.get)["ticker"].tolist() == ["AAA"]  # no report
    # A name of common words is looked for whole; a possessive counts without its s.
    odd = found[found["ticker"] == "BBB"].head(2).assign(
        name=["ID SYSTEMS INC", "AARON'S INC"], filer=[31, 32], first=["2016-02-20", "2019-02-20"],
        last=["2018-02-20", "2020-02-20"])
    report_says = {11: {"words": {"aaron": 9, "systems": 40}, "mdna": "",
                        "risk": "Until 2019 we were I.D. Systems, Inc. and then we were not."}}
    assert sorted(corpus.confirm(tmp_path, odd, report_says.get)["filer"]) == [31, 32]
    unsaid = {11: {"words": {"systems": 40}, "risk": "We make systems.", "mdna": ""}}
    assert corpus.confirm(tmp_path, odd, unsaid.get).empty


def earlier_sec(tmp_path):
    """The usual lake and SEC, where S00 filed two earlier reports as number 5000."""
    data, universe, sec = lake_and_sec(tmp_path)
    old = [("0000005000-19-000001", "10-K", "2019-02-15", "2018-12-31", "r2018.htm"),
           ("0000005000-20-000001", "10-K", "2020-02-14", "2019-12-31", "r2019.htm")]
    sec.pages[f"{edgar.SUBMISSIONS}/CIK0000005000.json"] = Reply(payload={
        "cik": "5000", "filings": {"files": [], "recent": {
            "accessionNumber": [f[0] for f in old], "form": [f[1] for f in old],
            "filingDate": [f[2] for f in old], "reportDate": [f[3] for f in old],
            "primaryDocument": [f[4] for f in old]}}})
    for accession, _, _, _, doc in old:
        url = f"{edgar.ARCHIVES}/5000/{accession.replace('-', '')}/{doc}"
        sec.pages[url] = Reply(content=report(sentences("supplier risk", 60),
                                              sentences("revenue trend", 60)))
    for year in range(2019, 2024):
        rows = [(c.cik, c.name, "10-K", f"{year}-02-15", f"{c.cik:010d}-{(year - 1) % 100}-000001")
                for c in universe.itertuples() if year >= 2021]
        rows += [(5000, "Stock 0 Inc", "10-K", f[2], f[0]) for f in old if f[2][:4] == str(year)]
        sec.pages[f"{edgar.QUARTERS}/{year}/QTR1/master.gz"] = master(rows)
        for quarter in (2, 3, 4):
            sec.pages[f"{edgar.QUARTERS}/{year}/QTR{quarter}/master.gz"] = master([])
    annual = pd.DataFrame({"ticker": "S00", "filed": ["2019-02-15", "2020-02-14", "2021-02-15",
                                                      "2022-02-15", "2023-02-15"]})
    return data, universe, sec, annual


def test_earlier_reports_are_fetched_and_kept_as_the_companys_own(tmp_path):
    data, universe, sec, annual = earlier_sec(tmp_path)
    root = tmp_path / "filings"
    client = edgar.Edgar(CONTACT, session=sec, sleep=lambda s: None)
    corpus.fetch(root, universe, client)
    assert corpus.coverage(root, universe, annual) == {"known": 5, "held": 3, "unread": 0}
    table = corpus.measure(root, tmp_path, workers=1).set_index("accession")
    assert math.isnan(table.loc["0000001000-20-000001", "risk_cosine"])  # no year before

    done = corpus.mend(root, universe, annual, client, "2019-01-01", today="2023-03-01")
    assert done["added"] == 2 and not done["failed"] and done["companies"] == 1
    assert done["renamed"] == 0
    assert done["found"][["ticker", "cik", "filer", "by", "reports"]].values.tolist() == [
        ["S00", 1000, 5000, "name", 2]]
    held = corpus.index(root)
    moved = held[held["filer"] != held["cik"]]
    assert len(held) == 32 and moved["accession"].tolist() == [
        "0000005000-19-000001", "0000005000-20-000001"]
    assert set(moved["cik"]) == {1000} and set(moved["ticker"]) == {"S00"}
    assert corpus.raw_path(root, 1000, "0000005000-19-000001").exists()  # under its own number
    assert corpus.earlier_found(root)["filer"].tolist() == [5000]
    assert corpus.coverage(root, universe, annual) == {"known": 5, "held": 5, "unread": 0}
    # Its first report under the new number now has a year before to be set against.
    table = corpus.measure(root, tmp_path, workers=1).set_index("accession")
    assert table.loc["0000001000-20-000001", "risk_cosine"] == pytest.approx(1.0)
    assert math.isnan(table.loc["0000005000-19-000001", "risk_cosine"])
    semantic = embed.run(root, hashing_encoder([])).set_index("accession")
    assert semantic.loc["0000001000-20-000001", "risk_semantic"] == pytest.approx(1.0, abs=1e-3)

    # Again: the open quarter's list and the old number's list of filings, nothing else.
    before = len(sec.calls)
    again = corpus.mend(root, universe, annual, client, "2019-01-01", today="2023-03-01")
    assert again["added"] == 0 and len(sec.calls) - before == 2
    assert len(corpus.index(root)) == 32
    # And fetching the usual way neither loses them nor fetches them twice.
    corpus.fetch(root, universe, client, relist_days=0)
    assert len(corpus.index(root)) == 32

    # The company trades under a new ticker: every report of it is given that one, and
    # what is built from the corpus knows to be built again.
    stamp = trends.corpus_stamp(root)
    renamed = universe.assign(ticker=universe["ticker"].replace({"S00": "NEW0"}))
    assert corpus.retick(root, renamed) == 5
    held = corpus.index(root)
    assert set(held.loc[held["cik"] == 1000, "ticker"]) == {"NEW0"}
    assert (held["ticker"] == "S01").sum() == 3
    assert trends.corpus_stamp(root) != stamp
    assert corpus.retick(root, renamed) == 0


def test_a_report_filed_jointly_goes_to_the_company_still_trading(tmp_path):
    data, universe, sec = lake_and_sec(tmp_path)
    joint = ("0000009999-24-000001", "10-K", "2024-02-15", "2023-12-31", "joint.htm")
    for cik in (1000, 1001):
        page = sec.pages[f"{edgar.SUBMISSIONS}/CIK{cik:010d}.json"]._payload["filings"]["recent"]
        for column, value in zip(("accessionNumber", "form", "filingDate", "reportDate",
                                  "primaryDocument"), joint):
            page[column].append(value)
        sec.pages[f"{edgar.ARCHIVES}/{cik}/000000999924000001/joint.htm"] = Reply(
            content=report(sentences("supplier risk", 60), sentences("revenue trend", 60)))
    root = tmp_path / "filings"
    client = edgar.Edgar(CONTACT, session=sec, sleep=lambda s: None)
    corpus.fetch(root, universe, client)  # S00 is asked first, and has it
    held = corpus.index(root).set_index("accession")
    assert len(held) == 31 and held.loc[joint[0], "ticker"] == "S00"
    # S00 left the market in 2021; S01 still trades. The report is S01's.
    gone = universe.assign(until=[pd.Timestamp("2021-06-30")] + [pd.NaT] * (len(universe) - 1))
    corpus.fetch(root, gone, client, relist_days=0)
    held = corpus.index(root).set_index("accession")
    assert len(held) == 31 and held.loc[joint[0], "ticker"] == "S01"
    assert held.loc[joint[0], "cik"] == held.loc[joint[0], "filer"] == 1001
    corpus.fetch(root, gone, client, relist_days=0)  # and it stays there
    assert corpus.index(root).set_index("accession").loc[joint[0], "ticker"] == "S01"
    # Two companies both trading keep it where it was.
    both = universe.assign(until=pd.NaT)
    corpus.fetch(root, both, client, relist_days=0)
    assert corpus.index(root).set_index("accession").loc[joint[0], "ticker"] == "S01"


def test_measuring_and_embedding_refuse_a_corpus_they_cannot_read(tmp_path, monkeypatch):
    data, universe, sec = lake_and_sec(tmp_path)
    root = tmp_path / "filings"
    corpus.fetch(root, universe, edgar.Edgar(CONTACT, session=sec, sleep=lambda s: None))
    embed.run(root, hashing_encoder([]))
    saved = (root / "semantic.parquet").stat().st_mtime_ns
    real, tried = corpus.parts, []

    def flaky(root, cik, accession):
        tried.append(accession)
        if tried.count(accession) < 2:
            raise TimeoutError("no answer from the NAS")  # once, then it answers
        return real(root, cik, accession)

    monkeypatch.setattr(corpus, "RETRIES", (0,))
    monkeypatch.setattr(corpus, "parts", flaky)
    first = corpus.measure(root, tmp_path, workers=1)
    assert first["error"].isna().all() and len(first) == 30  # each read on a second try

    def gone(root, cik, accession):
        raise OSError(6, "Device not configured")

    monkeypatch.setattr(corpus, "parts", gone)
    with pytest.raises(ValueError, match="30 of 30 reports couldn't be read, so the measurements"):
        corpus.measure(root, tmp_path, workers=1)
    pd.testing.assert_frame_equal(corpus.changes(tmp_path), first)  # left as they were
    # Vectors already made are read from their own files: that still works. New ones don't.
    for file in (root / "vectors").rglob("*.npz"):
        file.unlink()
    with pytest.raises(ValueError, match="5 reports in a row couldn't be read"):
        embed.run(root, hashing_encoder([]))
    assert (root / "semantic.parquet").stat().st_mtime_ns == saved
