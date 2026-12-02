"""The observatory: conditions, what followed them, and the record of findings."""

import json

import numpy as np
import pandas as pd
import pytest
from synthetic import DATES, build_lake, synthetic_tables, write_table

from crispyguide import cli, config
from crispyguide.ml import features
from crispyguide.observatory import expression, findings, measures, study
from crispyguide.research.data import Dataset

MONTHS = pd.date_range("2015-01-31", periods=48, freq="ME")
STOCKS = [f"T{k:02d}" for k in range(60)]
SECTORS = ("Energy", "Technology", "Healthcare")


def made_panel(gap: float = -0.01, second_half: float | None = None) -> measures.Panel:
    """Sixty stocks over four years. A third are `marked`; their return each month is the
    rest's plus `gap` (plus `second_half` from the middle on, if given). Returns over n
    months are n times the monthly one, so the yearly gap is the same at every horizon."""
    rng = np.random.default_rng(7)
    rows = []
    for m, date in enumerate(MONTHS):
        market = 0.01 + 0.03 * np.sin(m)
        for k, ticker in enumerate(STOCKS):
            marked = k % 3 == 0
            late = k % 3 == 1 and m >= 30  # these start to be marked at month 30
            noise = rng.normal(0, 0.002)
            edge = gap if second_half is None or m < len(MONTHS) // 2 else second_half
            r = market + noise + (edge if marked else 0.0)
            rows.append({
                "date": date, "ticker": ticker, "name": f"Company {k}",
                "sector": SECTORS[(k // 3) % 3], "marketcap": 500.0 * (1 + k % 7) * (1 + k % 5),
                "price": 20.0 + k, "marked": float(marked), "late": float(late),
                "level": float(k) if k != 5 else np.nan, "trend": float(m * (1 + k % 2)),
                "model_score": (k % 10 + 0.5) / 10,
                **{column: r * months if m + months < len(MONTHS) else np.nan
                   for months, column in measures.returns_columns().items()},
            })
    panel = measures.Panel(frame=pd.DataFrame(rows))
    panel.measures = lambda: ["sector", "marketcap", "price", "marked", "late", "level",
                              "trend", "model_score"]
    return panel


def met(panel, text) -> pd.Series:
    return expression.evaluate(text, panel.table())


# ---------------------------------------------------------------- conditions


def test_conditions_compare_measures_and_join_with_and_or_not():
    panel = made_panel()
    last = panel.column("date") == MONTHS[-1]
    assert met(panel, "marked > 0")[last].sum() == 20
    assert met(panel, "marked > 0 and sector == 'Energy'")[last].sum() == 7
    assert met(panel, 'marked > 0 AND sector in ("Energy", "Technology")')[last].sum() == 14
    assert met(panel, "marked > 0 or late > 0")[last].sum() == 40
    assert met(panel, "0 < level <= 5")[last].sum() == 4  # 1, 2, 3, 4: stock 5 has none
    assert met(panel, "price * 2 - 40 >= 100%")[last].sum() == 59  # 20% is 0.2, 100% is 1
    # A stock with no value neither meets a condition nor its opposite.
    assert met(panel, "level >= 0")[last].sum() == 59
    assert met(panel, "not level >= 0")[last].sum() == 0
    assert met(panel, "not level >= 30")[last].sum() == 29
    assert met(panel, "level != 3")[last].sum() == 58


def test_functions_rank_look_back_and_average():
    panel = made_panel()
    last = panel.column("date") == MONTHS[-1]
    assert met(panel, "pct(level) > 0.9")[last].sum() == 6  # the top tenth of 59
    # The top quarter within each sector: of 21, of 20 (one has no value) and of 18.
    assert met(panel, "pct(level, sector) > 0.75")[last].sum() == 6 + 5 + 5
    # trend rises by 1 or 2 a month, so over a year by 12 or 24.
    assert met(panel, "change(trend, 12) > 12")[last].sum() == 30
    assert met(panel, "prev(trend, 1) == trend - 2")[last].sum() == 30
    assert met(panel, "growth(trend, 12) > 0.3")[last].all()  # 47 against 35
    first = panel.column("date") == MONTHS[0]
    assert not met(panel, "change(trend, 12) > -1000")[first].any()  # nothing a year before
    # A third of each sector is marked, so the sector's share is the same everywhere.
    share = met(panel, "sector_avg(marked > 0) > 0.3 and market_avg(marked) < 0.34")
    assert share.all()
    assert expression.names("pct(level, sector) > 0.5 and abs(trend) > 1") == {
        "level", "sector", "trend"}


@pytest.mark.parametrize("text, says", [
    ("", "write a condition"),
    ("level", "has to be a comparison"),
    ("levle > 1", "Did you mean level"),
    ("level = 1", "use == for equals"),
    ("level > 1 and trend", '"and" works on comparisons'),
    ("sector > 3", "compare it with a name in quotes"),
    ("sector == 'Enrgy'", "Did you mean Energy"),
    ("level == 'high'", "only sector can be compared"),
    ("prev(level, 0) > 1", "whole number of months"),
    ("pct(level, price) > 0.5", "within the sector"),
    ("level.real > 1", "can't use a dot"),
    ("__import__('os').system('true') == 0", "functions a condition can use"),
    ("open('x') == 1", "functions a condition can use"),
    ("level[0] > 1", "square brackets"),
    ("(lambda: 1)() > 0", "functions a condition can use"),
    ("level > 1 if trend > 2 else level < 1", "if ... else"),
    ("x" * 700 + " > 1", "at most"),
])
def test_anything_else_is_refused_with_a_reason(text, says):
    with pytest.raises(ValueError, match=says.replace("(", r"\(").replace(")", r"\)")):
        met(made_panel(), text)


def test_the_same_question_has_one_key_however_it_is_written():
    a = study.Spec("marked>0 AND level<20%", horizon=1)
    b = study.Spec("  marked > 0 and level < (20/100) ", horizon=12, since="2016-01-01")
    assert a.key() == b.key()
    assert a.key() != study.Spec("marked > 0 and level < 0.3").key()
    assert a.key() != study.Spec("marked>0 AND level<20%", entered=True).key()


# ---------------------------------------------------------------- studies


def test_a_study_measures_the_gap_that_was_planted():
    panel = made_panel(gap=-0.01)
    result = study.run(panel, study.Spec("marked > 0", horizon=3))
    s = result.summary
    # 1% a month is 12% a year, at every horizon.
    assert result.horizons["gap"].to_numpy() == pytest.approx([-0.12] * 4, abs=0.004)
    assert s["gap"] == pytest.approx(-0.12, abs=0.004) and s["t"] < -20
    assert (s["months"], s["stocks"], s["share"]) == (45, 20.0, pytest.approx(1 / 3))
    assert (s["from"], s["to"]) == ("2015-01-31", "2018-09-30")  # 3 months short of the end
    assert s["ahead"] == 0.0 and s["meeting_now"] == 20 and s["latest"] == "2018-12-31"
    # The marked are spread evenly over sectors, sizes and model scores, so the
    # narrower comparisons agree.
    assert s["comparable"] == pytest.approx(-0.12, abs=0.006)
    assert s["alike"] == pytest.approx(-0.12, abs=0.006)
    assert list(result.horizons["months"]) == [47, 45, 42, 36]
    assert len(result.monthly) == 47 and result.monthly["met"].eq(20).all()
    assert list(result.latest.columns) == ["ticker", "name", "sector", "marketcap", "marked"]
    assert result.latest["marketcap"].is_monotonic_decreasing
    lines = " ".join(study.describe(result, looks=4))
    assert "20 stocks a month met the condition: 33.3% of the 60 ranked" in lines
    assert "12.0% a year less than the rest" in lines
    assert "as the best of the 4 conditions looked at since the last finding" in lines


def test_each_half_and_each_size_is_reported_separately():
    # The gap is there in the first half and gone in the second.
    result = study.run(made_panel(gap=-0.02, second_half=0.0), study.Spec("marked > 0", horizon=1))
    first, second = result.halves.to_dict("records")
    assert (first["months"], second["months"]) == (23, 24)
    assert first["gap"] == pytest.approx(-0.24, abs=0.01) and first["t"] < -10
    # The second half begins a month before the gap closed: one month of 2% in 24.
    assert second["gap"] == pytest.approx(-0.01, abs=0.005) and abs(second["t"]) < 3
    assert "By halves: 2015-01 to 2016-11, -24" in " ".join(study.describe(result))
    assert list(result.sizes["size"]) == [name for name, _, _ in study.SIZES]
    # Few of these companies are under $2bn: too few marked ones for a month to count.
    assert result.sizes["months"].tolist() == [0, 47, 47]
    assert result.sizes["gap"].isna().tolist() == [True, False, False]


def test_among_keeps_both_sides_to_the_same_stocks():
    panel = made_panel()
    result = study.run(panel, study.Spec("marked > 0", among="sector == 'Energy'", horizon=1))
    assert result.summary["ranked"] == 21 and result.summary["stocks"] == 7
    assert "of the 21 kept by 'among'" in study.describe(result)[0]
    with pytest.raises(ValueError, match="no stock and month is left"):
        study.run(panel, study.Spec("marked > 0", among="price > 1000"))


def test_entered_counts_only_the_month_a_stock_starts_to_meet_it():
    panel = made_panel()
    state = study.run(panel, study.Spec("late > 0", horizon=1))
    event = study.run(panel, study.Spec("late > 0", entered=True, horizon=1))
    assert state.summary["months"] == 17 and state.summary["stocks"] == 20  # months 30 to 46
    assert event.summary["months"] == 1 and event.summary["from"] == str(MONTHS[30].date())
    assert event.summary["meeting_now"] == 0
    assert "too few to lean on" in " ".join(study.describe(event))


def test_too_few_stocks_or_dates_outside_the_panel_are_said_plainly():
    panel = made_panel()
    thin = study.run(panel, study.Spec("level < 3"))  # three stocks: under the minimum
    assert thin.summary["months"] == 0 and thin.summary["gap"] is None
    assert "nothing to compare" in study.describe(thin)[0]
    with pytest.raises(ValueError, match="horizon is one of"):
        study.run(panel, study.Spec("marked > 0", horizon=2))
    with pytest.raises(ValueError, match="no stock and month is left"):
        study.run(panel, study.Spec("marked > 0", since="2030-01-01"))


def test_chance_is_reported_alone_and_as_the_best_of_many():
    assert study.p_value(1.96) == pytest.approx(0.05, abs=0.001)
    assert study.p_value(None) is None
    assert study.best_of(0.05, 1) == pytest.approx(0.05)
    assert study.best_of(0.05, 14) == pytest.approx(0.512, abs=0.001)


# ---------------------------------------------------------------- findings


def test_looks_are_counted_once_per_condition_and_start_again_after_a_finding(tmp_path):
    panel = made_panel()
    def look(text, **spec):
        return findings.note_look(tmp_path, study.run(panel, study.Spec(text, **spec)), "cli")

    assert findings.looks_since_last(tmp_path) == 0
    assert look("marked > 0") == 1
    assert look("marked>0", horizon=12) == 1  # the same question
    assert look("marked > 0", since="2016-01-01") == 1  # and a part of its history
    assert look("late > 0") == 2
    assert look("late > 0", entered=True) == 3
    result = study.run(panel, study.Spec("level > 20"))
    assert findings.note_look(tmp_path, result, "web") == 4
    findings.save(tmp_path, "high level", "a hunch", result)
    (found,) = findings.findings(tmp_path)
    assert (found["looks"], found["note"], found["seen_through"]) == (4, "a hunch", "2018-12-31")
    assert found["result"]["summary"]["gap"] == result.summary["gap"]
    assert findings.looks_since_last(tmp_path) == 0
    assert list(findings.looks(tmp_path)["source"])[0] == "web" and len(findings.looks(tmp_path)) == 5
    # The count starts again at once, however soon the next look comes.
    assert look("trend > 10") == 1 and look("marked > 0") == 2
    findings.save(tmp_path, "trend", "", study.run(panel, study.Spec("trend > 10")))
    assert findings.finding(tmp_path, "trend")["looks"] == 2

    with pytest.raises(ValueError, match="already a finding"):
        findings.save(tmp_path, "high level", "", result)
    with pytest.raises(ValueError, match="needs a name"):
        findings.save(tmp_path, " ", "", result)
    with pytest.raises(ValueError, match="whole history"):
        findings.save(tmp_path, "part", "", study.run(panel, study.Spec("marked > 0",
                                                                         until="2017-01-01")))
    with pytest.raises(ValueError, match="nothing to record"):
        findings.save(tmp_path, "thin", "", study.run(panel, study.Spec("level < 3")))


def test_a_finding_is_judged_on_the_months_after_it_was_found(tmp_path):
    # Found on the first two years, where the gap was 2% a month; none after.
    whole = made_panel(gap=-0.02, second_half=0.0)
    early = measures.Panel(frame=whole.frame(whole.names)[whole.column("date") <= MONTHS[23]])
    early.measures = whole.measures
    found = study.run(early, study.Spec("marked > 0", horizon=1))
    assert found.summary["gap"] == pytest.approx(-0.24, abs=0.01)
    findings.save(tmp_path, "marked lag", "", found)
    assert findings.since_found(early, findings.finding(tmp_path, "marked lag")) is None
    table = findings.summary(early, tmp_path)
    assert table.loc[0, ["months", "months_since"]].tolist() == [24, 0]

    after = findings.since_found(whole, findings.finding(tmp_path, "marked lag"))
    assert after.summary["from"] == str(MONTHS[24].date()) and after.summary["months"] == 23
    assert after.summary["gap"] == pytest.approx(0.0, abs=0.01)
    row = findings.summary(whole, tmp_path).iloc[0]
    assert row["gap"] == pytest.approx(-0.24, abs=0.01) and row["t"] < -10
    assert row["months_since"] == 23 and row["gap_since"] == pytest.approx(0.0, abs=0.01)
    assert row["meeting_now"] == 20 and row["active"]

    findings.drop(tmp_path, "marked lag")
    assert not findings.finding(tmp_path, "marked lag")["active"]
    assert findings.findings(tmp_path, active_only=True) == []
    with pytest.raises(ValueError, match="no finding called 'nope'; findings: marked lag"):
        findings.finding(tmp_path, "nope")


# ---------------------------------------------------------------- on a lake


def test_every_measure_has_a_place_and_a_description():
    listed = [name for names in measures.SECTIONS.values() for name in names]
    assert len(listed) == len(set(listed))
    assert set(listed) == set(features.FEATURES) | set(measures.INFO) | set(measures.SCORE)
    assert all(measures.catalogue().values())


def test_the_panel_is_built_once_and_rebuilt_when_the_data_changes(tmp_path):
    data = build_lake(tmp_path / "lake")
    assert measures.refresh(data, tmp_path) is True
    assert measures.refresh(data, tmp_path) is False  # nothing changed
    panel = measures.panel(data, tmp_path)
    assert panel.measures() == list(measures.catalogue())
    assert panel.dates[-1] == data.calendar[-1] and panel.meta["months"] == len(panel.dates)
    built = features.build(data, list(panel.dates))
    assert len(panel.column("ticker")) == len(built) == panel.meta["rows"]
    last = panel.column("date") == panel.dates[-1]
    assert panel.column("forward_return")[last].isna().all()  # nothing has followed it yet
    assert panel.column("forward_return")[panel.column("date") == panel.dates[0]].notna().any()
    assert panel.column("model_score").isna().all()  # no model trained here
    assert panel.coverage()["mom_12_1"] == str(panel.dates[0].date())
    assert "model_score" not in panel.coverage()

    result = study.run(panel, study.Spec("pct(mom_12_1) > 0.5", horizon=1))
    assert result.summary["months"] == len(panel.dates) - 2  # the last two have no return yet
    assert result.summary["alike"] is None  # no model to compare within
    assert "sector" in result.latest.columns and len(result.latest)

    # A new day of prices: the copy on disk is stale.
    funds = synthetic_tables()["funds"]
    extra = funds[funds["date"] == DATES[-1]].assign(date=DATES[-1] + pd.offsets.BDay(1))
    write_table(tmp_path / "lake", "funds", pd.concat([funds, extra], ignore_index=True))
    assert measures.refresh(Dataset(tmp_path / "lake"), tmp_path) is True


def test_the_command_line_studies_records_and_follows_a_finding(tmp_path, monkeypatch, capsys):
    build_lake(tmp_path / "lake")
    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")

    def cg(*args) -> tuple[int, str]:
        code = cli.main(list(args))
        return code, capsys.readouterr().out

    code, out = cg("study", "measures")
    assert code == 0 and "shi_ratio" in out and "pct(x)" in out and "Red flags" in out
    code, out = cg("study", "run", "pct(mom_12_1) > 0.5", "--horizon", "1",
                   "--save", "winners", "--note", "momentum, as a check")
    assert code == 0 and "Condition: pct(mom_12_1) > 0.5" in out
    assert "By company size, over the next month" in out and "recorded as the finding" in out
    assert cg("study", "run", "nonsense > 1")[0] == 2
    assert cg("study", "run")[0] == 2
    code, out = cg("findings")
    assert code == 0 and "winners" in out
    code, out = cg("findings", "show", "winners")
    assert code == 0 and "the best of 1 condition looked at" in out
    assert "Since found: no month end yet." in out
    code, out = cg("findings", "looks")
    assert code == 0 and "pct(mom_12_1) > 0.5" in out
    assert cg("findings", "drop", "winners")[0] == 0
    assert "(dropped)" in cg("findings", "list")[1]
    settings = config.load()
    assert (settings.data_dir / "observatory" / "panel.parquet").exists()


def test_ask_studies_a_condition_and_reads_the_findings(tmp_path):
    from crispyguide.ask.tools import DEFINITIONS, Toolbox

    data = build_lake(tmp_path / "lake")
    box = Toolbox(data, tmp_path)
    assert {"list_measures", "study", "findings"} <= {d["name"] for d in DEFINITIONS}
    out = box.run("list_measures", {})
    assert not out.is_error and "shi_ratio" in out.text and "pct(x)" in out.text
    assert "No findings recorded yet" in box.run("findings", {}).text

    out = box.run("study", {"condition": "pct(mom_12_1) > 0.5", "horizon": 1})
    assert not out.is_error and "met the condition" in out.text
    assert "By company size:" in out.text and len(out.tables) == 3
    assert findings.looks(tmp_path)["source"].tolist() == ["ask"]
    wrong = box.run("study", {"condition": "momentum > 1"})
    assert wrong.is_error and "no measure called 'momentum'" in wrong.text
    assert box.run("study", {"condition": "mom_12_1 > 0", "horizon": 2}).is_error

    panel = measures.panel(data, tmp_path)
    findings.save(tmp_path, "winners", "a check",
                  study.run(panel, study.Spec("pct(mom_12_1) > 0.5", horizon=1)))
    out = box.run("findings", {})
    assert not out.is_error and "winners" in out.text and len(out.tables) == 1
    out = box.run("findings", {"finding": "winners"})
    assert "the best of 1 conditions looked at" in out.text and "Note: a check" in out.text
    assert "Since found: no month end yet." in out.text
    assert box.run("findings", {"finding": "nope"}).is_error


def test_the_study_tab_studies_records_and_follows(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from test_web import APP, by_label

    build_lake(tmp_path / "lake")
    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    monkeypatch.setenv("CG_WEB_PASSWORD", "")
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    # Opening the page builds nothing: the panel is made when first asked for.
    assert not (tmp_path / "observatory").exists()
    assert any("No findings recorded yet" in i.value for i in at.info)
    listed = next(t.value for t in at.dataframe if "measure" in t.value.columns)
    assert "shi_ratio" in set(listed["measure"]) and not listed["values from"].any()

    at.selectbox(key="study.example").set_value("Changed its auditor in the past year").run()
    assert at.text_input(key="study.condition").value == "flg_auditor > 0"
    # A form's fields are sent with its button, so set them and click in one go.
    at.text_input(key="study.condition").set_value("pct(mom_12_1) >")
    by_label(at.button, "Study").click().run()
    assert any("couldn't read the condition" in e.value for e in at.error)

    at.text_input(key="study.condition").set_value("pct(mom_12_1) > 0.5")
    at.selectbox(key="study.horizon").set_value(1)
    by_label(at.button, "Study").click().run()
    assert not at.exception and not any("condition" in e.value for e in at.error)
    assert any("stocks a month met the condition" in m.value for m in at.markdown)
    assert any("meeting it at" in m.value for m in at.markdown)
    specs = [json.loads(c.proto.spec) for c in at.get("vega_lite_chart")]
    assert any("Growth of $1 earning the gap" in json.dumps(s) for s in specs)
    assert findings.looks_since_last(tmp_path) == 1

    at.text_input(key="study.save.name").set_value("winners")
    at.text_input(key="study.save.note").set_value("momentum, as a check")
    by_label(at.button, "Record").click().run()
    assert not at.exception
    assert any("Recorded 'winners'" in s.value for s in at.success)
    assert [f["name"] for f in findings.findings(tmp_path)] == ["winners"]
    assert any("winners" in e.label for e in at.expander)
    assert any("no month end yet" in m.value for m in at.markdown)
    table = next(t.value for t in at.dataframe if "gap_since" in t.value.columns)
    assert table["finding"].tolist() == ["winners"] and table["looks"].tolist() == [1]

    by_label(at.button, "Drop").click().run()
    assert not at.exception and not findings.findings(tmp_path, active_only=True)
