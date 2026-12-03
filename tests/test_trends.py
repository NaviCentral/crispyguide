"""What companies say over the years: a phrase's spread, and newly written risks by meaning."""

import zlib

import numpy as np
import pandas as pd
import pytest
from synthetic import DATES, build_lake
from test_filings import CONTACT, FakeSec, Reply, report, sentences, submissions

from crispyguide import cli
from crispyguide.filings import corpus, edgar, embed, trends

TOPICS = {"supplier", "risk", "cyber", "threat", "tariff", "duty", "drought", "water"}
YEARS = (2019, 2020, 2021, 2022)  # the fiscal years reported; each is filed the next February


def encoder(passages):
    """Stands in for the embedding model: a passage's vector says which topics it is about."""
    vectors = np.zeros((len(passages), 256), dtype=np.float32)
    for row, passage in enumerate(passages):
        for word in passage.lower().split():
            if word in TOPICS:
                vectors[row, zlib.crc32(word.encode()) % 256] += 1
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


def risks(k: int, year: int) -> str:
    """Company k's risk factors for a fiscal year. Everyone has supplier risk. Tariffs
    are taken up by companies 0-3 in 2021 and by 4-7 too in 2022; company 8 adds
    drought in 2020 and drops it in 2022; company 9 never changes."""
    said = [sentences("supplier risk", 60)]
    if (k <= 3 and year >= 2021) or (k <= 7 and year >= 2022):
        said.append(sentences("tariff duty", 60))
    if k == 8 and year in (2020, 2021):
        said.append(sentences("drought water", 60))
    return "\n".join(said)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """Ten companies' reports for four years, fetched, embedded and indexed."""
    tmp = tmp_path_factory.mktemp("trends")
    data = build_lake(tmp / "lake")
    universe = corpus.pilot_universe(data, since=str(DATES[0].date()))
    pages = {}
    for k, company in enumerate(universe.itertuples()):
        filings = []
        for year in YEARS:
            accession = f"{company.cik:010d}-{year % 100}-000001"
            doc = f"r{year}.htm"
            filings.append((accession, "10-K", f"{year + 1}-02-15", f"{year}-12-31", doc))
            talk = sentences("Revenue Trend", 60) + (" We saw  softer\nDemand." if k == 9 else "")
            url = f"{edgar.ARCHIVES}/{company.cik}/{accession.replace('-', '')}/{doc}"
            pages[url] = Reply(content=report(risks(k, year), talk))
        pages[f"{edgar.SUBMISSIONS}/CIK{company.cik:010d}.json"] = submissions(company.cik, filings)
    root = tmp / "filings"
    corpus.fetch(root, universe, edgar.Edgar(CONTACT, session=FakeSec(pages), sleep=lambda s: None),
                 since="2019-01-01")
    embed.run(root, encoder)
    built = trends.build(root, tmp, workers=1)
    return tmp, root, data, universe, built


def test_the_index_keeps_each_reports_text_and_what_is_newly_said(made):
    tmp, root, data, universe, built = made
    assert (built["reports"], built["compared"], built["rebuilt"]) == (40, 30, True)
    assert trends.build(root, tmp, workers=1)["rebuilt"] is False  # nothing new in the corpus
    assert trends.build(root, tmp, workers=2, force=True)["new"] == built["new"]
    text = pd.concat(pd.read_parquet(f) for f in sorted((tmp / "filings" / "text").glob("*")))
    assert len(text) == 40 and text["compared"].sum() == 30
    assert text["risk"].str.startswith("item 1a. risk factors the supplier risk number 0").all()
    assert "we saw softer demand." in text.set_index("ticker").loc["S09", "mdna"].iloc[0]

    new = trends.new_passages(tmp, columns=("ticker", "filed", "passage", "words", "closest",
                                            "text"))
    vectors = trends.new_vectors(tmp)
    assert len(new) == len(vectors) == built["new"] and vectors.shape[1] == 256
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)
    # Eight companies added tariffs once each and one added drought: nothing else is new.
    about = new["text"].str.extract(r"The (\w+)")[0]
    assert set(about) == {"tariff", "drought"} and (new["closest"] < embed.CLOSE).all()
    assert new.loc[about == "tariff", "ticker"].nunique() == 8
    assert set(new.loc[about == "drought", "ticker"]) == {"S08"}
    when = new.assign(about=about).groupby("about")["filed"].agg(["min", "max"])
    assert when.loc["tariff"].dt.year.tolist() == [2022, 2023]
    assert trends.compared_by_year(tmp).to_dict() == {2021: 10, 2022: 10, 2023: 10}


def test_reports_that_cannot_be_read_are_counted_and_too_many_is_an_error(
        made, tmp_path, monkeypatch):
    _, root, _, _, _ = made
    real, tried = corpus.parts, []

    def flaky(root, cik, accession):
        tried.append(accession)
        if cik == 1003 and tried.count(accession) < 3:
            raise TimeoutError("no answer from the NAS")  # twice, then it answers
        if cik >= 1004:
            raise OSError("gone")
        return real(root, cik, accession)

    monkeypatch.setattr(corpus, "parts", flaky)
    monkeypatch.setattr(trends, "RETRIES", (0, 0))
    monkeypatch.setattr(trends, "GIVE_UP_AFTER", 100)
    # Six of ten companies can never be read: no index is kept.
    with pytest.raises(ValueError, match="24 of 40 reports couldn't be read, so no index"):
        trends.build(root, tmp_path, workers=1)
    assert trends.meta(tmp_path) is None
    with pytest.raises(ValueError, match="haven't been indexed"):
        trends.phrase(tmp_path, "tariff")
    # Allowed to, it keeps what it could read and says what it left out.
    monkeypatch.setattr(trends, "MAX_UNREADABLE", 0.7)
    built = trends.build(root, tmp_path, workers=1)
    assert (built["reports"], built["unreadable"]) == (16, 24)
    assert built["problems"][0].startswith("S04 0000001004-19-000001: OSError: gone")
    assert trends.meta(tmp_path)["unreadable"] == 24
    assert trends.phrase(tmp_path, "tariff duty").companies == 4  # S03 was read on a retry


def test_a_build_cut_short_by_the_nas_says_so_and_carries_on_when_run_again(
        made, tmp_path, monkeypatch):
    _, root, _, _, _ = made
    real, state = corpus.parts, {"down": True, "read": 0}

    def parts(root, cik, accession):
        if state["down"] and cik >= 1005:
            raise OSError("Socket is not connected")
        state["read"] += 1
        return real(root, cik, accession)

    monkeypatch.setattr(corpus, "parts", parts)
    monkeypatch.setattr(trends, "RETRIES", ())
    monkeypatch.setattr(trends, "GIVE_UP_AFTER", 3)
    with pytest.raises(ValueError, match="the NAS stopped answering: 5 of 32 parts"):
        trends.build(root, tmp_path, workers=1)
    assert trends.meta(tmp_path) is None and state["read"] == 20  # five companies were read
    done = sorted(p.name for p in (tmp_path / "filings" / "done").glob("*.json"))
    assert len(done) == 32 - 5  # the parts that finished, the empty ones included
    # The NAS is back: only the parts given up on are read again.
    state.update(down=False, read=0)
    built = trends.build(root, tmp_path, workers=1)
    assert (built["reports"], built["unreadable"], state["read"]) == (40, 0, 20)
    assert trends.phrase(tmp_path, "tariff duty").companies == 8
    # --force forgets what was done.
    state["read"] = 0
    assert trends.build(root, tmp_path, workers=1, force=True)["reports"] == 40
    assert state["read"] == 40


def test_a_phrase_is_followed_by_year_sector_and_company(made):
    tmp, _, data, _, _ = made
    found = trends.phrase(tmp, "Tariff  duty")
    assert found.phrase == "tariff duty" and found.companies == 8
    assert found.by_year().to_dict("records") == [
        {"year": 2020, "companies": 10, "using": 0, "share": 0.0},
        {"year": 2021, "companies": 10, "using": 0, "share": 0.0},
        {"year": 2022, "companies": 10, "using": 4, "share": 0.4},
        {"year": 2023, "companies": 10, "using": 8, "share": 0.8}]
    assert found.first(3)["ticker"].tolist() == ["S00", "S01", "S02"]
    added, dropped = found.changed()
    assert sorted(added["ticker"]) == ["S04", "S05", "S06", "S07"] and dropped.empty
    sectors = found.by_sector(trends.companies(data)["sector"], years=1)
    assert sectors.attrs == {"year": 2023, "before": 2022}
    assert sectors["companies"].sum() == 10 and sectors["share"].between(0, 1).all()
    lines = " ".join(trends.describe_phrase(found))
    assert "8 companies have used it since 2022" in lines and "80.0% use it" in lines
    assert "4 companies used it for the first time" in lines

    drought, gone = trends.phrase(tmp, "drought", "risk").changed()
    assert drought.empty and gone["ticker"].tolist() == ["S08"]
    # Whole words, in either section or the one asked for, with * for any ending.
    assert trends.phrase(tmp, "tarif").companies == 0
    assert trends.phrase(tmp, "tarif*").companies == 8
    assert trends.phrase(tmp, "softer demand").companies == 1
    assert trends.phrase(tmp, "softer demand", "risk").companies == 0
    assert trends.phrase(tmp, "softer demand", "mdna").companies == 1
    assert "No report's risk factors uses" in trends.describe_phrase(
        trends.phrase(tmp, "zebra", "risk"))[0]
    for bad, says in (("", "give a word"), ("a(b", "letters and digits"), ("x" * 90, "at most")):
        with pytest.raises(ValueError, match=says):
            trends.phrase(tmp, bad)
    with pytest.raises(ValueError, match="section is one of"):
        trends.phrase(tmp, "tariff", "notes")
    with pytest.raises(ValueError, match="haven't been indexed"):
        trends.phrase(tmp / "nowhere", "tariff")


def test_vectors_are_sorted_into_groups_by_direction():
    rng = np.random.default_rng(1)
    centres = np.eye(3, 8, dtype=np.float32)
    x = np.vstack([c + rng.normal(0, 0.05, (50, 8)).astype(np.float32) for c in centres])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    labels, close, found = trends.kmeans(x, 3, iterations=10)
    assert [len(set(labels[k * 50 : (k + 1) * 50])) for k in range(3)] == [1, 1, 1]
    assert len(set(labels)) == 3 and close.min() > 0.9 and found.shape == (3, 8)
    assert trends.kmeans(x[:2], 5)[2].shape == (2, 8)  # never more groups than vectors
    # Started from where it ended, it stays: whatever the seed.
    again, _, kept = trends.kmeans(x, 3, iterations=3, seed=9, start=found)
    assert (again == labels).all() and np.allclose(kept, found, atol=1e-6)
    names = trends.name_themes({0: ["The supply chain could fail."] * 5 + ["Our supply chain"],
                                1: ["A cyber attack may occur."] * 6})
    assert names[0][0] == "supply chain" and "supply" not in names[0]
    assert "cyber attack" in names[1] and "could" not in " ".join(names[0])


def test_newly_said_risks_are_grouped_and_the_spreading_ones_ranked(made, monkeypatch):
    tmp, _, data, _, _ = made
    with pytest.raises(ValueError, match="haven't been worked out"):
        trends.themes(tmp)
    monkeypatch.setattr(trends, "MIN_COMPANIES", 3)
    built = trends.build_themes(tmp, k=2)
    assert (built["themes"], built["latest"]) == (2, 2023)
    held = trends.themes(tmp)
    table = held.table.set_index("name")
    tariff = next(name for name in table.index if "tariff" in name)
    drought = next(name for name in table.index if "drought" in name)
    assert "tariff duty" in tariff and "drought water" in drought
    row = table.loc[tariff]
    # Four companies added tariffs in the reports filed in 2022, four more in 2023.
    assert (row["companies"], row["share"], row["last_year"]) == (4, 0.4, 0.4)
    assert row["usual"] == pytest.approx(0.2) and row["peak_year"] == 2022
    assert table.loc[drought, ["companies", "share", "peak_year"]].tolist() == [0, 0.0, 2021]
    ranked = trends.spreading(held)
    assert ranked["name"].tolist() == [tariff] and ranked.loc[0, "change"] == pytest.approx(0.2)
    assert trends.spreading(held, fading=True)["name"].iloc[0] == drought

    one = trends.theme(held, int(row["theme"]), trends.companies(data)["sector"])
    assert one["years"].to_dict("records") == [
        {"year": 2022, "companies": 4, "share": 0.4}, {"year": 2023, "companies": 4, "share": 0.4}]
    assert one["early"]["ticker"].tolist()[:4] == ["S00", "S01", "S02", "S03"]
    assert len(one["examples"]) == 3 and "tariff duty number" in one["examples"][0]["text"]

    assert one["examples"][0]["filed"] == "2023-02-15" and one["sectors"]["companies"].sum() == 4
    with pytest.raises(ValueError, match="no theme numbered 9"):
        trends.theme(held, 9)

    # Passages close in meaning to the tariff ones, whatever their wording.
    new = trends.new_passages(tmp)
    using = trends.rows_using(tmp, "tariff duty")
    assert list(using) == list(np.flatnonzero(new["text"].str.contains("tariff duty")))
    assert len(trends.rows_using(tmp, "zebra")) == 0
    seeds = np.flatnonzero(new["text"].str.contains("tariff") & (new["ticker"] == "S00"))
    years, others = trends.alike(tmp, seeds)
    assert years.to_dict("records") == [{"year": 2022, "companies": 4, "share": 0.4},
                                        {"year": 2023, "companies": 4, "share": 0.4}]
    assert "S00" not in set(others["ticker"]) and others["ticker"].nunique() == 7
    assert others["text"].str.contains("tariff").all() and others["close"].min() > 0.99


def test_themes_built_again_start_from_the_last_ones(made):
    tmp = made[0]
    themes = trends.folder(tmp) / "themes"
    assert trends.build_themes(tmp, k=2, afresh=True)["start"] == "random"
    labels = np.load(themes / "labels.npy")
    centres = np.load(themes / "centres.npy")
    again = trends.build_themes(tmp, k=2, seed=7)
    assert again["start"] == "last" and (np.load(themes / "labels.npy") == labels).all()
    assert np.allclose(np.load(themes / "centres.npy"), centres, atol=1e-5)
    # Another number of themes can't start from the last.
    assert trends.build_themes(tmp, k=3)["start"] == "random"
    assert trends.build_themes(tmp, k=2, afresh=True)["start"] == "random"


def test_the_command_line_indexes_searches_and_lists_themes(made, monkeypatch, capsys):
    tmp, root, _, _, _ = made
    monkeypatch.setenv("CG_DATA_DIR", str(tmp))
    monkeypatch.setenv("CG_FILINGS_DIR", str(root))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    monkeypatch.setattr(trends, "MIN_COMPANIES", 3)
    monkeypatch.setattr(trends, "THEMES", 2)

    def cg(*args) -> tuple[int, str]:
        code = cli.main(list(args))
        return code, capsys.readouterr().out

    code, out = cg("filings", "index", "--workers", "1")
    assert code == 0 and "already indexed" in out and "40 reports" in out
    code, out = cg("filings", "phrase", "tariff duty")
    assert code == 0 and "8 companies have used it since 2022" in " ".join(out.split())
    assert "2023          10         8   80.0%" in out and "First to use it: S00 (2022-02-15)" in out
    assert "New in their latest report (4): " in out and "By sector" in out
    assert cg("filings", "phrase", "a(b")[0] == 2
    code, out = cg("filings", "themes", "--build")
    assert code == 0 and "2 themes from" in out and "tariff duty" in out
    number = next(line.split()[0] for line in out.splitlines() if "tariff duty" in line)
    code, out = cg("filings", "theme", number)
    out = " ".join(out.split())
    assert code == 0 and "4 companies added to it in 2023: 40.0%" in out
    assert "First to raise it in the past 5 years: S00 (2022-02-15)" in out
    code, out = cg("filings", "themes", "--fading")
    assert code == 0 and "Fading most" in out and "drought" in out


def test_ask_reads_what_reports_say(made, monkeypatch):
    from crispyguide.ask.tools import DEFINITIONS, Toolbox

    tmp, _, data, _, _ = made
    monkeypatch.setattr(trends, "MIN_COMPANIES", 3)
    trends.build_themes(tmp, k=2)
    box = Toolbox(data, tmp)
    assert {"report_phrase", "report_themes"} <= {d["name"] for d in DEFINITIONS}
    out = box.run("report_phrase", {"phrase": "tariff duty"})
    assert not out.is_error and "8 companies have used it since 2022" in out.text
    assert "New in their latest report (4 companies)" in out.text and len(out.tables) == 3
    assert "No report's risk factors uses" in box.run(
        "report_phrase", {"phrase": "zebra", "section": "risk"}).text
    assert box.run("report_phrase", {"phrase": "a(b"}).is_error
    out = box.run("report_themes", {})
    assert not out.is_error and "Spreading most:" in out.text and "tariff duty" in out.text
    ranked = out.tables[0][1]  # each table comes with its title
    number = int(ranked.loc[ranked["words"].str.contains("tariff"), "theme"].iloc[0])
    out = box.run("report_themes", {"theme": number})
    assert "4 companies added to it in 2023: 40.0%" in out.text and len(out.tables) == 2
    assert "Falling away most:" in box.run("report_themes", {"fading": True}).text
    assert box.run("report_themes", {"theme": 99}).is_error


def test_the_reports_tab_follows_a_phrase_and_lists_themes(made, monkeypatch):
    import json

    from streamlit.testing.v1 import AppTest

    from test_web import APP, by_label

    tmp, _, _, _, _ = made
    monkeypatch.setattr(trends, "MIN_COMPANIES", 3)
    trends.build_themes(tmp, k=2)
    monkeypatch.setenv("CG_DATA_DIR", str(tmp))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    monkeypatch.setenv("CG_WEB_PASSWORD", "")
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    assert any("40 annual reports since 2006" in c.value for c in at.caption)
    themes = next(t.value for t in at.dataframe if "peak_year" in t.value.columns)
    assert themes["name"].str.contains("tariff duty").any()
    assert any("4 companies added to it in 2023: 40.0%" in m.value for m in at.markdown)
    assert any("tariff duty number" in m.value for m in at.markdown)  # a typical passage

    at.text_input(key="reports.phrase").set_value("tariff duty")
    by_label(at.button, "Look").click().run()
    assert not at.exception
    assert any("8 companies have used it since 2022" in m.value for m in at.markdown)
    years = next(t.value for t in at.dataframe if "using" in t.value.columns)
    assert years["using"].tolist() == [0, 0, 4, 8]
    lists = [t.value for t in at.dataframe if list(t.value.columns)[:2] == ["ticker", "cik"]]
    assert any(sorted(t["ticker"]) == ["S04", "S05", "S06", "S07"] for t in lists)
    assert any("newly written risk passages use the phrase" in c.value for c in at.caption)
    specs = [json.loads(c.proto.spec) for c in at.get("vega_lite_chart")]
    assert any("Share of companies" in json.dumps(s) for s in specs)

    at.text_input(key="reports.phrase").set_value("a(b")
    by_label(at.button, "Look").click().run()
    assert any("letters and digits" in e.value for e in at.error)
