"""Theme titles from Claude, remembered and reused; and the monthly refresh that runs
every filings step in order."""

import functools
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_earlier import earlier_sec
from test_filings import CONTACT, hashing_encoder
from test_trends import made  # noqa: F401  (the indexed corpus of ten companies)

from crispyguide import cli, config
from crispyguide.filings import corpus, customers, edgar, kinship, refresh, titles, trends


class FakeClaude:
    """Answers like the Messages API: a title from the passages it is sent."""

    def __init__(self, refuse=(), usage=(2000, 300)):
        self.calls, self.refuse, self.usage = [], refuse, usage
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        text = kwargs["messages"][0]["content"]
        about = next((word for word in ("tariff", "drought", "cyber", "supplier")
                      if word in text), "other")
        usage = SimpleNamespace(input_tokens=self.usage[0], output_tokens=self.usage[1],
                                cache_creation_input_tokens=0, cache_read_input_tokens=0)
        if about in self.refuse:
            return SimpleNamespace(stop_reason="refusal", content=[], usage=usage)
        answer = {"title": f"{about.title()} trouble", "summary": f"Companies fear {about}."}
        return SimpleNamespace(stop_reason="end_turn", usage=usage,
                               content=[SimpleNamespace(type="text", text=json.dumps(answer))])


def test_themes_are_titled_by_claude_and_the_titles_remembered(made, monkeypatch):  # noqa: F811
    tmp, _, _, _, _ = made
    monkeypatch.setattr(trends, "MIN_COMPANIES", 3)
    shutil.rmtree(titles.memory_folder(tmp), ignore_errors=True)
    trends.build_themes(tmp, k=2)
    held = trends.themes(tmp)
    assert held.table["title"].isna().all()  # not named yet: shown by its words
    tariff = held.table.loc[held.table["name"].str.contains("tariff")].iloc[0].to_dict()
    assert trends.label(tariff) == tariff["name"]
    sample = json.loads(tariff["sample"])
    assert 1 <= len(sample) <= 12 and "tariff duty number" in sample[0]["text"]

    claude = FakeClaude()
    named = titles.name(tmp, client=claude, model="claude-opus-5-5")
    assert (named["asked"], named["kept"], named["unnamed"]) == (2, 0, 0)
    assert named["spent_usd"] == pytest.approx(2 * (2000 * 4 + 300 * 20) / 1e6)
    sent = claude.calls[0]
    assert sent["model"] == "claude-opus-5-5" and "risk factors" in sent["system"]
    assert sent["output_config"]["effort"] == "low"
    assert sent["output_config"]["format"]["schema"]["required"] == ["title", "summary"]
    content = next(c["messages"][0]["content"] for c in claude.calls if "tariff" in
                   c["messages"][0]["content"])
    assert content.startswith("Distinctive words: ") and "[1] (202" in content
    held = trends.themes(tmp)
    row = held.table.set_index("theme").loc[tariff["theme"]]
    assert row["title"] == "Tariff trouble" and row["summary"] == "Companies fear tariff."
    assert trends.label(row.to_dict()) == "Tariff trouble"
    assert trends.spreading(held)["title"].tolist() == ["Tariff trouble"]

    # Built again from the same passages, the themes keep their titles without asking.
    trends.build_themes(tmp, k=2)
    assert trends.themes(tmp).table["title"].isna().all()  # a new set, not yet named
    again = titles.name(tmp, client=claude)
    assert (again["asked"], again["kept"], again["spent_usd"]) == (0, 2, 0)
    assert len(claude.calls) == 2 and "Tariff trouble" in set(trends.themes(tmp).table["title"])
    assert len(pd.read_parquet(titles.memory_folder(tmp) / "names.parquet")) == 2

    # With nothing remembered: a refusal keeps the words; an empty budget asks nothing;
    # no key, no client, nothing asked either.
    shutil.rmtree(titles.memory_folder(tmp))
    shy = titles.name(tmp, client=FakeClaude(refuse=("drought",)))
    assert (shy["asked"], shy["unnamed"]) == (1, 1) and "declined" in shy["problems"][0]
    shutil.rmtree(titles.memory_folder(tmp))
    broke = titles.name(tmp, client=claude, budget=0.0)
    assert broke["asked"] == 0 and len(claude.calls) == 2 and "budget" in broke["problems"][0]
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    keyless = titles.name(tmp)
    assert keyless["unnamed"] == 2 and "ANTHROPIC_API_KEY" in keyless["problems"][0]
    assert titles.cost("claude-unknown-9", SimpleNamespace(input_tokens=1e6, output_tokens=0)) \
        == max(price for price, _ in titles.PRICES.values())


def test_the_command_line_and_ask_show_the_titles(made, monkeypatch, capsys):  # noqa: F811
    from crispyguide.ask.tools import Toolbox

    tmp, root, data, _, _ = made
    monkeypatch.setenv("CG_DATA_DIR", str(tmp))
    monkeypatch.setenv("CG_FILINGS_DIR", str(root))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    monkeypatch.setattr(trends, "MIN_COMPANIES", 3)
    monkeypatch.setattr(trends, "THEMES", 2)
    shutil.rmtree(titles.memory_folder(tmp), ignore_errors=True)
    assert cli.main(["filings", "themes", "--build"]) == 0
    out = capsys.readouterr().out
    assert "has Claude name them (this costs money)" in out
    monkeypatch.setattr(titles, "client_from_env", lambda: FakeClaude())
    assert cli.main(["filings", "themes", "--name"]) == 0
    out = capsys.readouterr().out
    assert "named by claude-opus-5-5: 2 asked about for $0.03, 0 kept" in out
    assert "Tariff trouble" in out and "has Claude name them" not in out
    number = next(line.split()[0] for line in out.splitlines() if "Tariff trouble" in line)
    assert cli.main(["filings", "theme", number]) == 0
    out = capsys.readouterr().out
    assert f"Theme {number}: Tariff trouble" in out and "Companies fear tariff." in out
    assert "its distinctive words: tariff duty" in out

    box = Toolbox(data, tmp)
    listed = box.run("report_themes", {})
    assert "Tariff trouble" in listed.text and "words" in listed.tables[0][1].columns
    one = box.run("report_themes", {"theme": int(number)})
    assert one.text.startswith(f"Theme {number}: Tariff trouble (Companies fear tariff.")


def test_the_monthly_refresh_runs_every_step_and_records_it(tmp_path, monkeypatch):
    data, universe, sec, annual = earlier_sec(tmp_path)
    monkeypatch.setattr(corpus, "FULL_SINCE", "2019-01-01")
    monkeypatch.setattr(corpus, "full_universe", lambda data, since: universe)
    monkeypatch.setattr(corpus, "annual_dates", lambda data, since: annual)
    monkeypatch.setattr(kinship, "MIN_WORDS", 10)
    # Measured in this process: spawning workers after a test has run the web app in it
    # has now and then killed one (the refresh itself runs in a process of its own).
    monkeypatch.setattr(corpus, "measure", functools.partial(corpus.measure, workers=1))
    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CG_FILINGS_DIR", str(tmp_path / "filings"))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    settings = config.load()
    client = edgar.Edgar(CONTACT, session=sec, sleep=lambda s: None)
    claude, said = FakeClaude(), []
    assert refresh.due(tmp_path, today="2023-03-01")

    done = refresh.run(settings, say=said.append, sec=client, encoder=hashing_encoder([]),
                       claude=claude, today="2023-03-01")
    assert [s["step"] for s in done["steps"]] == list(refresh.STEPS) and not done["failed"]
    assert "2 of them just added from 1 earlier SEC numbers" in said[1]
    assert len(corpus.index(tmp_path / "filings")) == 32
    assert len(corpus.changes(tmp_path)) == 32
    assert trends.meta(tmp_path)["reports"] == 32
    assert trends.themes(tmp_path).table["title"].notna().all() and claude.calls
    assert kinship.load(tmp_path).meta["companies"] == 10
    assert customers.load(tmp_path).meta["reports"] == 32
    assert kinship.load(tmp_path).meta["with_business"] == 10
    assert not refresh.due(tmp_path, today="2023-03-20")
    assert refresh.due(tmp_path, today="2023-04-01")
    assert refresh.describe(tmp_path).startswith("monthly refresh: last finished 20")

    # Again: nothing new, so nothing is rebuilt and nothing asked of Claude.
    asked, said = len(claude.calls), []
    again = refresh.run(settings, say=said.append, sec=client, encoder=hashing_encoder([]),
                        claude=claude, today="2023-03-01")
    summaries = {s["step"]: s["summary"] for s in again["steps"]}
    assert summaries["index"].startswith("nothing new to index")
    assert summaries["themes"] == summaries["kinship"] == "unchanged"
    assert summaries["customers"] == "nothing new to read: 32 reports held"
    assert summaries["names"].startswith("0 asked of Claude") and len(claude.calls) == asked

    # One at a time: a run finding another under way stops; a lock left by a run that
    # died is taken over.
    lock = tmp_path / "filings" / "refresh.lock"
    monkeypatch.setattr(refresh, "_alive", lambda pid: True)
    lock.write_text("999999")
    with pytest.raises(ValueError, match="already running \\(process 999999\\)"):
        refresh.run(settings, say=said.append, sec=client, encoder=hashing_encoder([]),
                    claude=claude, today="2023-03-01")
    monkeypatch.setattr(refresh, "_alive", lambda pid: False)
    refresh.run(settings, say=said.append, sec=client, encoder=hashing_encoder([]),
                claude=claude, today="2023-03-01")
    assert not lock.exists()

    # A step that fails stops the run, says where, and leaves the month to do.
    finished = refresh.last(tmp_path)["ok_at"]

    def unreadable(*args, **kwargs):
        raise OSError(6, "Device not configured")

    monkeypatch.setattr(corpus, "measure", unreadable)
    with pytest.raises(ValueError, match="stopped at measure: OSError"):
        refresh.run(settings, say=said.append, sec=client, encoder=hashing_encoder([]),
                    claude=claude, today="2023-04-02")
    record = refresh.last(tmp_path)
    assert record["ok_at"] == finished and record["last"]["failed"]["step"] == "measure"
    assert refresh.due(tmp_path, today="2023-04-02")
    assert "stopped at measure: OSError" in refresh.describe(tmp_path)
    # And from the command line, without a NAS, it says why and stops.
    monkeypatch.delenv("CG_FILINGS_DIR")
    monkeypatch.setenv("CG_NAS_DIR", str(tmp_path / "not-mounted"))
    assert cli.main(["filings", "refresh"]) == 2
    assert refresh.last(tmp_path)["last"]["failed"]["step"] == "start"


def test_names_are_kept_with_their_centres(tmp_path, monkeypatch):
    out = tmp_path / "filings" / "theme-names"
    out.mkdir(parents=True)
    pd.DataFrame({"title": ["A"], "summary": ["s"], "words": ["w"], "model": ["m"],
                  "named_at": ["now"]}).to_parquet(out / "names.parquet")
    np.save(out / "centres.npy", np.zeros((2, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="don't match their centres"):
        titles._memory(tmp_path)
