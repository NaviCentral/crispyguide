"""The Study tab: what followed when a condition was met, and the findings kept."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from crispyguide.observatory import expression, findings, measures, scan, study
from crispyguide.research.data import Dataset
from crispyguide.web import charts

# A label, the condition and (for some) the stocks to keep to.
EXAMPLES = {
    "Changed its auditor in the past year": ("flg_auditor > 0", ""),
    "Two or more warnings in force": ("flg_warnings >= 2", ""),
    "Short interest doubled in three months": ("growth(shi_ratio, 3) > 1 and shi_ratio > 5%", ""),
    "Risk factors heavily rewritten": ("pct(fil_risk_new) > 0.8", ""),
    "Three or more insiders buying, in small companies": ("ins_buyers_3m >= 3",
                                                          "marketcap < 1000"),
    "Issued the most shares in the past year": ("pct(iss_shares_1y) > 0.9", ""),
    "The strongest stocks of a beaten-down sector": (
        "sector_avg(mom_6_1) < -20% and pct(mom_6_1, sector) > 0.8", ""),
    "Cheap and within 5% of a 52-week high": (
        "pct(earnings_yield) > 0.8 and high_52w > -5%", ""),
}
AFTER = {1: "1 month", 3: "3 months", 6: "6 months", 12: "12 months"}
T = {"t": st.column_config.NumberColumn("t", format="%.1f")}


def _percent(label: str, help: str | None = None):
    return st.column_config.NumberColumn(label, format="percent", help=help)


@st.cache_resource(max_entries=2, show_spinner="Preparing the measures for every stock and "
                                               "month end (under a minute, once a day)…")
def _panel(_data: Dataset, data_dir: str, key: str) -> measures.Panel:
    return measures.panel(_data, Path(data_dir))


@st.cache_data(max_entries=60, show_spinner="Studying…")
def _study(_panel: measures.Panel, key: str, condition: str, among: str, entered: bool,
           horizon: int) -> study.Result:
    return study.run(_panel, study.Spec(condition, among, entered, horizon))


@st.cache_data(max_entries=4, show_spinner="Following the findings…")
def _summary(_panel: measures.Panel, data_dir: str, key: str) -> pd.DataFrame:
    return findings.summary(_panel, Path(data_dir))


def _stamp(data_dir: Path) -> float:
    file = findings.path(data_dir)
    return file.stat().st_mtime if file.exists() else 0.0


def _use_example() -> None:
    label = st.session_state.get("study.example")
    if label in EXAMPLES:
        st.session_state["study.condition"], st.session_state["study.among"] = EXAMPLES[label]


def _load(found: dict) -> None:
    """Put a finding's question back in the form and ask it."""
    st.session_state.update({
        "study.condition": found["condition"], "study.among": found["among"],
        "study.entered": found["entered"], "study.horizon": found["horizon"],
        "study.asked": {"condition": found["condition"], "among": found["among"],
                        "entered": found["entered"], "horizon": found["horizon"],
                        "looks": None}})


def study_tab(settings, data: Dataset) -> None:
    data_dir = settings.data_dir
    key = json.dumps(measures.stamp(data), sort_keys=True)
    ask, record, vocabulary, machine = st.tabs(["Study a condition", "Findings",
                                                "What a condition can use", "The scan"])
    with ask:
        _ask_view(data, data_dir, key)
    with record:
        _findings_view(data, data_dir, key)
    with vocabulary:
        _vocabulary_view(data, data_dir)
    with machine:
        _scan_view(data_dir)


def _scan_view(data_dir: Path) -> None:
    try:
        held = scan.load(data_dir)
    except ValueError as exc:
        st.info(str(exc))
        return
    s = held.summary
    t = st.column_config.NumberColumn
    st.caption(
        f"The machine's own search, run {s['ran_at'][:10]} on data through {s['through']}. "
        f"A relation passes if it shows in the first half of its months (a t of "
        f"{s['rule']['found']} or more) and again, with the same sign, in the second "
        f"({s['rule']['confirmed']}). Thousands are tried, so some pass by luck: the same "
        "search on scrambled data says how many.")
    st.markdown("**One thing before another.** "
                + scan.verdict(s["leads"], "pairs of a gauge and what followed"))
    passed = scan.passed(held.leads)
    if len(passed):
        st.dataframe(
            passed, hide_index=True, height=320,
            column_order=["leads", "follows", "t_first", "t_second", "t", "after_high",
                          "after_low", "months"],
            column_config={
                "leads": st.column_config.Column("A high reading of", width="large"),
                "follows": st.column_config.Column("Was followed by", width="large"),
                "t_first": t("t, first half", format="%.1f"),
                "t_second": t("t, second half", format="%.1f"), "t": t("t, all", format="%.1f"),
                "after_high": _percent("After high readings",
                                       "The outcome after readings in the top third"),
                "after_low": _percent("After low readings"), "months": "Months"})
    st.markdown("**Where an input pays.** "
                + scan.verdict(s["where"], "pairs of an input and a split"))
    passed = scan.passed(held.where)
    if len(passed):
        st.dataframe(
            passed, hide_index=True, height=280,
            column_order=["what", "gap_low", "gap_high", "t_first", "t_second", "t", "months"],
            column_config={
                "what": st.column_config.Column("The input's best fifth less its worst",
                                                width="large"),
                "gap_low": _percent("Where the split is low", "A year"),
                "gap_high": _percent("Where it is high", "A year"),
                "t_first": t("t, first half", format="%.1f"),
                "t_second": t("t, second half", format="%.1f"), "t": t("t, all", format="%.1f"),
                "months": "Months"})
    kept = findings.relations(data_dir)
    if len(kept):
        st.markdown("**On record.** Each relation from the day a scan first passed it, and "
                    "how it has fared in the scans since.")
        st.dataframe(kept, hide_index=True,
                     column_order=["what", "found_at", "scans", "passed", "passing"],
                     column_config={"what": st.column_config.Column("Relation", width="large"),
                                    "found_at": "Found (UTC)", "scans": "Scans since",
                                    "passed": "Passed", "passing":
                                        st.column_config.CheckboxColumn("Passing now")})
    if len(held.shapes):
        st.markdown("**What the model learned about each input alone.** Where it places "
                    "stocks, from 0 (worst) to 1 (best), in each tenth of the input from "
                    "lowest to highest, on rankings made without knowing what followed. "
                    "The inputs it leans on most come first.")
        tenths = [f"d{k}" for k in range(1, 11)]
        st.dataframe(held.shapes, hide_index=True, height=380,
                     column_order=["input", "likes", *tenths, "what"],
                     column_config={
                         "input": "Input", "likes": "It likes",
                         **{name: t(f"{k}" if 1 < k < 10 else ("Lowest" if k == 1 else
                                                                  "Highest"), format="%.2f")
                            for k, name in enumerate(tenths, start=1)},
                         "what": st.column_config.Column("What it is", width="large")})


# ---------------------------------------------------------------- study


def _ask_view(data: Dataset, data_dir: Path, key: str) -> None:
    st.caption(
        "Describe a state a stock can be in, and see what followed: the stocks in it at each "
        "month end against the ones that weren't, over the months after. Returns are from "
        "the close after the month end, before costs. Every different condition studied "
        "is counted, because the more that are tried, the likelier the best of them is luck."
    )
    # The default is set here, not on the widget: a finding studied again sets it too.
    st.session_state.setdefault("study.horizon", 3)
    st.selectbox("Start from an example", list(EXAMPLES), index=None, key="study.example",
                 on_change=_use_example, placeholder="Pick one, or write your own below")
    with st.form("study.form"):
        condition = st.text_input(
            "Condition", key="study.condition",
            placeholder="shi_ratio > 10% and pct(mom_12_1) < 0.2",
            help="Comparisons of measures joined with and, or, not. The third tab lists "
                 "every measure and function.")
        among = st.text_input(
            "Among (optional)", key="study.among", placeholder="marketcap < 2000",
            help="Keep to stocks meeting this: both the ones that met the condition and the "
                 "ones they are compared with.")
        c1, c2, c3 = st.columns([1, 3, 1], vertical_alignment="bottom")
        horizon = c1.selectbox("Returns over the next", list(AFTER), format_func=AFTER.get,
                               key="study.horizon")
        entered = c2.checkbox("Count a stock only in the month it starts to meet the "
                              "condition", key="study.entered")
        go = c3.form_submit_button("Study", type="primary", width="stretch")
    if go:
        st.session_state.pop("study.asked", None)
        try:
            result = _study(_panel(data, str(data_dir), key), key, condition, among, entered,
                            horizon)
            looks = findings.note_look(data_dir, result, "web")
            st.session_state["study.asked"] = {
                "condition": condition, "among": among, "entered": entered,
                "horizon": horizon, "looks": looks}
        except ValueError as exc:
            st.error(str(exc))
    asked = st.session_state.get("study.asked")
    if not asked:
        return
    try:
        result = _study(_panel(data, str(data_dir), key), key, asked["condition"],
                        asked["among"], asked["entered"], asked["horizon"])
    except ValueError as exc:
        st.error(str(exc))
        return
    _show(result, asked["looks"])
    _save_form(data_dir, result)


def _show(result: study.Result, looks: int | None) -> None:
    spec = result.spec
    lines = study.describe(result, looks)
    st.markdown(f"**{lines[0]}**")
    for line in lines[1:]:
        st.markdown(line)

    table = result.horizons.assign(horizon=result.horizons["horizon"].map(AFTER))
    st.dataframe(
        table, hide_index=True,
        column_order=["horizon", "months", "stocks", "met_return", "rest_return", "gap", "t",
                      "comparable", "comparable_t", "alike", "alike_t"],
        column_config={
            "horizon": "Over the next", "months": "Months",
            "stocks": st.column_config.NumberColumn("Stocks a month", format="%.0f"),
            "met_return": _percent("Met it", "Their average return, a year"),
            "rest_return": _percent("The rest", "The other stocks' average return, a year"),
            "gap": _percent("Gap", "Met it less the rest, a year"), **T,
            "comparable": _percent("Against comparable",
                                   "Less the stocks of the same sector and size that didn't "
                                   "meet it"),
            "comparable_t": st.column_config.NumberColumn("t ", format="%.1f"),
            "alike": _percent("Against scored alike",
                              "Less the stocks in the same fifth of the model's ranking: what "
                              "the condition says beyond the model"),
            "alike_t": st.column_config.NumberColumn("t  ", format="%.1f"),
        })

    monthly = result.monthly
    if monthly["gap"].notna().any():
        label = "Met the condition, less the rest"
        grown = pd.DataFrame({"date": monthly["date"], "series": label,
                              "value": (1 + monthly["gap"].fillna(0.0)).cumprod()})
        st.altair_chart(charts.lines(grown, {label: charts.series_color(0)},
                                     "Growth of $1 earning the gap", "$.2f", height=260),
                        width="stretch")
        st.caption("What $1 would have become earning, each month, the return of the stocks "
                   "that met the condition less the rest's (one month ahead, before costs). "
                   "It shows when the gap opened and closed, not something to trade.")
    label = "Stocks meeting it"
    counts = pd.DataFrame({"date": monthly["date"], "series": label,
                           "value": monthly["met"].astype(float)})
    st.altair_chart(charts.lines(counts, {label: charts.series_color(1)}, "Stocks", ",.0f",
                                 height=180), width="stretch")

    left, right = st.columns(2)
    over = AFTER[spec.horizon]
    with left:
        st.markdown(f"**Each half of the months** (next {over})")
        st.dataframe(result.halves, hide_index=True,
                     column_order=["part", "from", "to", "months", "gap", "t"],
                     column_config={"part": "", "from": "From", "to": "To", "months": "Months",
                                    "gap": _percent("Gap"), **T})
    with right:
        st.markdown(f"**By company size** (next {over})")
        st.dataframe(result.sizes, hide_index=True,
                     column_order=["size", "months", "stocks", "gap", "t"],
                     column_config={"size": "", "months": "Months",
                                    "stocks": st.column_config.NumberColumn(
                                        "Stocks a month", format="%.0f"),
                                    "gap": _percent("Gap"), **T})

    what = "starting to meet it" if spec.entered else "meeting it"
    st.markdown(f"**{len(result.latest)} {what} at {result.summary['latest']}**")
    if len(result.latest):
        st.dataframe(result.latest, hide_index=True, column_config={
            "ticker": "Ticker", "name": "Name", "sector": "Sector",
            "marketcap": st.column_config.NumberColumn("Market cap ($M)", format="localized")})


def _save_form(data_dir: Path, result: study.Result) -> None:
    if not result.summary["months"]:
        return
    with st.form("study.save", clear_on_submit=True):
        st.markdown("**Record this as a finding**, to be followed on the months from here on")
        c1, c2, c3 = st.columns([2, 4, 1], vertical_alignment="bottom")
        name = c1.text_input("Name", placeholder="auditor change", key="study.save.name")
        note = c2.text_input("Note", placeholder="Why it might be so, or what prompted it",
                             key="study.save.note")
        if c3.form_submit_button("Record", width="stretch"):
            try:
                findings.save(data_dir, name, note, result)
                st.session_state["study.flash"] = f"Recorded {name.strip()!r}: see Findings."
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    flash = st.session_state.pop("study.flash", None)
    if flash:
        st.success(flash)


# ---------------------------------------------------------------- findings


def _findings_view(data: Dataset, data_dir: Path, key: str) -> None:
    st.caption(
        "A finding keeps its condition exactly as it was, and the result as it stood. "
        "\"Since\" is the same condition on month ends after the day it was found: months "
        "that could not have shaped it. That, not the history it was found in, is the test.")
    kept = findings.findings(data_dir)
    if not kept:
        st.info("No findings recorded yet. Study a condition, then record it from the "
                "bottom of the result.")
    else:
        panel = _panel(data, str(data_dir), key)
        table = _summary(panel, str(data_dir), f"{key}-{_stamp(data_dir)}")
        st.dataframe(
            table, hide_index=True,
            column_order=["finding", "found", "looks", "months", "gap", "t", "best_of_p",
                          "months_since", "gap_since", "t_since", "meeting_now", "active"],
            column_config={
                "finding": "Finding", "found": "Found",
                "looks": st.column_config.NumberColumn(
                    "Looks", help="Different conditions looked at since the finding before: "
                                  "the search this one is the best of"),
                "months": "Months", "gap": _percent("Gap when found"), **T,
                "best_of_p": st.column_config.NumberColumn(
                    "Chance", format="%.3f",
                    help="At most this likely to be the best of that many looks by luck alone"),
                "months_since": "Months since", "gap_since": _percent("Gap since"),
                "t_since": st.column_config.NumberColumn("t since", format="%.1f"),
                "meeting_now": "Stocks now",
                "active": st.column_config.CheckboxColumn("Kept"),
            })
        for found in kept:
            _finding(panel, data_dir, found)
    lately = findings.looks(data_dir, 30)
    if len(lately):
        with st.expander(f"Conditions looked at lately "
                         f"({findings.looks_since_last(data_dir)} since the last finding)"):
            st.dataframe(lately, hide_index=True, column_config={
                "looked_at": "When (UTC)", "source": "From", "condition": "Condition",
                "among": "Among", "entered": st.column_config.CheckboxColumn("Entered"),
                "horizon": "Months ahead", "months": "Months", "gap": _percent("Gap"), **T})


def _finding(panel: measures.Panel, data_dir: Path, found: dict) -> None:
    was = found["result"]["summary"]
    with st.expander(found["name"] + ("" if found["active"] else " (dropped)")):
        st.code(found["condition"] + (f"\namong: {found['among']}" if found["among"] else "")
                + ("\ncounted in the month a stock starts to meet it" if found["entered"]
                   else ""), language=None)
        if found["note"]:
            st.markdown(found["note"])
        chance = study.best_of(was.get("p"), found["looks"])
        st.markdown(
            f"**When found** ({found['found_at'][:10]}, data through {found['seen_through']}): "
            f"{study.signed(was['gap'])} a year against the rest over the next "
            f"{AFTER[found['horizon']]}, {was['months']} months{study.t_note(was['t'])}. It was "
            f"the best of {found['looks']} condition{'' if found['looks'] == 1 else 's'} "
            "looked at" + (f": chance alone does as well at most {study.odds(chance)}."
                           if chance is not None else "."))
        try:
            after = findings.since_found(panel, found)
        except ValueError as exc:
            st.warning(f"It can't be followed any more: {exc}")
            after = None
        if after is None:
            st.markdown("**Since found**: no month end yet.")
        else:
            st.markdown("**Since found**: " + " ".join(study.describe(after)))
        c1, c2, _ = st.columns([1, 1, 4])
        c1.button("Study it again", key=f"finding.study.{found['id']}", on_click=_load,
                  args=(found,), help="Shows it on the whole history, under Study a condition.")
        if found["active"] and c2.button("Drop", key=f"finding.drop.{found['id']}",
                                         help="It stays in the record, marked as dropped."):
            findings.drop(data_dir, found["name"])
            st.rerun()


# ---------------------------------------------------------------- vocabulary


def _vocabulary_view(data: Dataset, data_dir: Path) -> None:
    st.markdown(
        "A condition compares measures and joins the comparisons with `and`, `or` and "
        "`not`. `20%` means 0.2. Each measure is as it was known at the month end; a stock "
        "with no value for a measure doesn't meet a condition on it. The stocks are the ones "
        "the models rank: at least $5 a share, $300M of market value and $2M traded a day, "
        "without financials and real estate.")
    covered = measures.ready(data, data_dir)
    known = measures.catalogue()
    rows = [{"group": section, "measure": name, "what it is": known[name],
             "values from": (covered or {}).get(name, "")[:7]}
            for section, names in measures.SECTIONS.items() for name in names]
    st.dataframe(pd.DataFrame(rows), hide_index=True, height=420,
                 column_config={"group": "Group", "measure": "Measure",
                                "what it is": st.column_config.Column("What it is",
                                                                      width="large"),
                                "values from": "Values from"})
    st.markdown("**Functions**\n" + "\n".join(f"- `{text.split(':')[0]}`:{text.split(':', 1)[1]}"
                                              for text in expression.FUNCTIONS.values()))
    st.markdown("**Examples**\n" + "\n".join(
        f"- {label}: `{condition}`" + (f", among `{among}`" if among else "")
        for label, (condition, among) in EXAMPLES.items()))
