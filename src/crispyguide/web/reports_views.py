"""The Reports tab: what companies say in their annual reports, over the years."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from crispyguide.filings import quarterly, trends
from crispyguide.research.data import Dataset
from crispyguide.web import charts

SECTIONS = {"either": "Risk factors or discussion", "risk": "Risk factors",
            "mdna": "Management's discussion"}
EXAMPLES = ("tariff*", "artificial intelligence", "going concern", "supply chain", "layoff*",
            "cybersecurity incident", "customer concentration")


def _share(label: str, help: str | None = None):
    return st.column_config.NumberColumn(label, format="percent", help=help)


@st.cache_data(max_entries=4, show_spinner=False)
def _companies(_data: Dataset, key: str) -> pd.DataFrame:
    return trends.companies(_data)


@st.cache_data(max_entries=40, show_spinner="Reading every report…")
def _phrase(data_dir: str, wanted: str, section: str, key: str) -> trends.Phrase:
    return trends.phrase(Path(data_dir), wanted, section)


@st.cache_data(max_entries=20, show_spinner="Looking for the same idea in other words…")
def _alike(data_dir: str, wanted: str, key: str):
    rows = trends.rows_using(Path(data_dir), wanted)
    if not len(rows):
        return len(rows), None, None
    years, others = trends.alike(Path(data_dir), rows)
    return len(rows), years, others


@st.cache_resource(max_entries=2, show_spinner=False)
def _themes(data_dir: str, key: str) -> trends.Themes:
    return trends.themes(Path(data_dir))


@st.cache_data(max_entries=40, show_spinner="Reading every quarter's discussion…")
def _by_quarter(data_dir: str, wanted: str, key: str) -> pd.DataFrame:
    return quarterly.phrase(Path(data_dir), wanted)


@st.cache_resource(max_entries=2, show_spinner=False)
def _quarters(data_dir: str, key: str) -> quarterly.Quarters:
    return quarterly.Quarters(Path(data_dir))


def _quarter_key(data_dir: Path) -> str:
    built = quarterly.local(data_dir) / "themes.json"
    return str(built.stat().st_mtime) if built.exists() else "none"


def _quarter_dates(quarters: pd.Series) -> pd.Series:
    """A quarter (2025Q3) as the day it ends, for a chart."""
    return pd.PeriodIndex(quarters, freq="Q").end_time.normalize().to_series(index=quarters.index)


def _named(rows: pd.DataFrame, known: pd.DataFrame) -> pd.DataFrame:
    return rows.assign(name=rows["ticker"].map(known["name"]),
                       sector=rows["ticker"].map(known["sector"]))


def _people(rows: pd.DataFrame, known: pd.DataFrame, height: int = 250) -> None:
    st.dataframe(_named(rows, known), hide_index=True, height=height,
                 column_order=["ticker", "name", "sector", "filed"],
                 column_config={"ticker": "Ticker", "name": "Company", "sector": "Sector",
                                "filed": st.column_config.DateColumn("Filed")})


def reports_tab(settings, data: Dataset) -> None:
    data_dir = settings.data_dir
    held = trends.meta(data_dir)
    if held is None:
        st.info("The annual reports haven't been indexed on this server yet. Run "
                "`cg filings index` there, with the NAS mounted.")
        return
    key = json.dumps(held["stamp"], sort_keys=True)
    known = _companies(data, json.dumps(data.version, sort_keys=True))
    st.caption(
        f"{held['reports']:,} annual reports since 2006, from every company the models could "
        f"rank; the corpus runs to {held['stamp']['latest']}. A company counts once a year. "
        "Years are the years reports were filed in: most arrive by March.")
    words, risks = st.tabs(["A phrase over the years", "Risks that are spreading"])
    with words:
        _phrase_view(data_dir, known, key)
    with risks:
        _themes_view(data_dir, known, key)


# ---------------------------------------------------------------- a phrase


def _phrase_view(data_dir: Path, known: pd.DataFrame, key: str) -> None:
    with st.form("reports.form"):
        c1, c2, c3 = st.columns([3, 2, 1], vertical_alignment="bottom")
        wanted = c1.text_input(
            "Word or phrase", key="reports.phrase", placeholder=EXAMPLES[0],
            help="Whole words, in order. A * at the end of a word stands for any ending: "
                 "tariff* also finds tariffs. Try: " + ", ".join(EXAMPLES[1:]))
        section = c2.selectbox("In", list(SECTIONS), format_func=SECTIONS.get,
                               key="reports.section")
        go = c3.form_submit_button("Look", type="primary", width="stretch")
    if go:
        st.session_state["reports.asked"] = (wanted, section)
    asked = st.session_state.get("reports.asked")
    if not asked or not asked[0].strip():
        return
    try:
        found = _phrase(str(data_dir), asked[0], asked[1], key)
    except ValueError as exc:
        st.error(str(exc))
        return
    lines = trends.describe_phrase(found)
    st.markdown(f"**{lines[0]}**")
    for line in lines[1:]:
        st.markdown(line)
    years = found.by_year()
    if found.companies:
        label = f"Companies using \"{found.phrase}\""
        long = pd.DataFrame({"date": pd.to_datetime(years["year"].astype(str) + "-12-31"),
                             "series": label, "value": years["share"]})
        st.altair_chart(charts.lines(long, {label: charts.series_color(0)},
                                     "Share of companies", ".0%", height=280,
                                     tooltip_format=".1%"), width="stretch")
    # Before the early return: a phrase new this year may be in no annual report yet.
    if st.toggle("Quarter by quarter, through management's discussion",
                 key="reports.quarterly",
                 help="Each company's report of the quarter: its quarterly report, or its "
                      "annual report in the quarter that is filed. Risk factors aren't "
                      "searched: most quarterly reports leave them out."):
        try:
            by = _by_quarter(str(data_dir), asked[0], key + _quarter_key(data_dir))
        except ValueError as exc:
            st.info(str(exc))
        else:
            label = f"Companies discussing \"{found.phrase}\""
            long = pd.DataFrame({"date": _quarter_dates(by["quarter"]), "series": label,
                                 "value": by["share"]})
            st.altair_chart(charts.lines(long, {label: charts.series_color(0)},
                                         "Share of companies", ".0%", height=260,
                                         tooltip_format=".1%"), width="stretch")
            st.dataframe(by.tail(12).iloc[::-1], hide_index=True, height=250, column_config={
                "quarter": "Quarter filed", "companies": "Companies reporting",
                "using": "Discussing it", "share": _share("Share")})
    if not found.companies:
        return
    left, right = st.columns(2)
    with left:
        st.markdown("**By filing year**")
        st.dataframe(years, hide_index=True, height=250, column_config={
            "year": st.column_config.NumberColumn("Year", format="%d"),
            "companies": "Companies filing", "using": "Using it", "share": _share("Share")})
    with right:
        sectors = found.by_sector(known["sector"])
        st.markdown(f"**By sector**, {sectors.attrs['year']} against {sectors.attrs['before']}")
        st.dataframe(sectors, hide_index=True, height=250, column_config={
            "sector": "Sector", "companies": "Companies",
            "share": _share(str(sectors.attrs["year"])),
            "share_before": _share(str(sectors.attrs["before"]))})
    added, dropped = found.changed()
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**First to use it**")
        _people(found.first(25), known)
    with c2:
        st.markdown(f"**New in their latest report** ({len(added):,})")
        _people(added, known)
    with c3:
        st.markdown(f"**Gone from their latest report** ({len(dropped):,})")
        _people(dropped, known)

    if asked[1] == "mdna":
        return
    try:
        using, alike_years, others = _alike(str(data_dir), asked[0], key)
    except ValueError as exc:
        st.warning(str(exc))
        return
    st.markdown("**The same idea in other words**")
    if not using:
        st.caption("No company used the phrase in a risk passage that was new that year, so "
                   "there is nothing to take its meaning from.")
        return
    st.caption(f"{using:,} newly written risk passages use the phrase. These are the newly "
               "written passages closest to them in meaning, one a company, the phrase or "
               "not: what the same worry looks like in other words.")
    st.dataframe(_named(others, known), hide_index=True, height=320,
                 column_order=["ticker", "name", "filed", "close", "text"],
                 column_config={
                     "ticker": "Ticker", "name": "Company",
                     "filed": st.column_config.DateColumn("Filed"),
                     "close": st.column_config.NumberColumn("Closeness", format="%.2f"),
                     "text": st.column_config.Column("Passage", width="large")})
    if len(alike_years) > 1:
        label = "Companies newly writing about the idea"
        long = pd.DataFrame({"date": pd.to_datetime(alike_years["year"].astype(str) + "-12-31"),
                             "series": label, "value": alike_years["share"]})
        st.altair_chart(charts.lines(long, {label: charts.series_color(1)},
                                     "Share of companies", ".0%", height=220,
                                     tooltip_format=".1%"), width="stretch")
        st.caption("The share of companies adding a risk passage this close in meaning, each "
                   "year, of those whose report could be set against the year before.")


# ---------------------------------------------------------------- themes


def _themes_view(data_dir: Path, known: pd.DataFrame, key: str) -> None:
    try:
        held = _themes(str(data_dir), key)
    except ValueError as exc:
        st.info(str(exc))
        return
    latest = held.meta["latest"]
    st.caption(
        f"Every risk passage with no match in the same company's report of the year before "
        f"({held.meta['passages']:,} of them) is sorted by meaning into {held.meta['themes']} "
        f"themes. A theme's share is the companies adding to it in {latest}, of those whose "
        f"report could be compared; \"usual\" is the average of the {trends.USUAL_YEARS} "
        f"years before. "
        + ("Each is titled by Claude from its most typical passages, beside the words that "
           "set it apart; a theme the computer grouped may hold more than one subject, so "
           "read the passages before trusting a title."
           if held.table["title"].notna().any() else
           "Each is named by the words that set it apart, which the computer picks: read "
           "the passages before trusting one."))
    try:
        quarters = _quarters(str(data_dir), key + _quarter_key(data_dir))
    except ValueError:
        quarters = None
    c1, c2 = st.columns(2)
    fading = c1.toggle("Show the ones falling away instead", key="reports.fading")
    by_quarter = quarters is not None and c2.toggle(
        f"Rank by what quarterly reports added in {quarters.latest}", key="reports.by_quarter",
        help="Risk passages in a quarterly report that aren't in the company's latest annual "
             "report or its quarterly reports since, put in the nearest theme. Usual: the "
             "same quarter of the three years before, so the season doesn't count.")
    if by_quarter:
        ranked = quarters.spreading(held, fading=fading)
        st.caption(f"The share of companies filing a quarterly report in {quarters.latest} that "
                   "added a passage to the theme, against the same quarter of the years "
                   f"before ({', '.join(quarters.usual_quarters())}).")
        if ranked.empty:
            st.caption(f"No theme had {quarterly.MIN_COMPANIES} or more companies adding to "
                       f"it in {quarters.latest}.")
    else:
        ranked = trends.spreading(held, fading=fading)
    ranked = ranked.assign(shown=[trends.label(r) for r in ranked.to_dict("records")])
    titled = ranked["title"].notna().any()
    if by_quarter:
        st.dataframe(
            ranked.head(60), hide_index=True, height=420,
            column_order=["theme", "shown", "share", "usual", "last_quarter", "companies"],
            column_config={
                "theme": st.column_config.NumberColumn("#", format="%d"),
                "shown": st.column_config.Column("What its passages are about", width="large"),
                "share": _share(quarters.latest), "usual": _share("Usual"),
                "last_quarter": _share("The quarter before"), "companies": "Companies"})
    else:
        st.dataframe(
            ranked.head(60), hide_index=True, height=420,
            column_order=["theme", "shown", "share", "usual", "last_year", "companies",
                          "peak_year", *(["name"] if titled else [])],
            column_config={
                "theme": st.column_config.NumberColumn("#", format="%d"),
                "shown": st.column_config.Column("What its passages are about", width="large"),
                "name": st.column_config.Column("Its distinctive words", width="medium"),
                "share": _share(str(latest)), "usual": _share("Usual"),
                "last_year": _share(str(latest - 1)), "companies": "Companies",
                "peak_year": st.column_config.NumberColumn("Peak", format="%d")})
    if ranked.empty:
        return
    numbers = list(ranked["theme"])
    names = dict(zip(ranked["theme"], ranked["shown"]))
    number = st.selectbox("One theme", numbers, key="reports.theme",
                          format_func=lambda n: f"{n}: {names[n]}")
    one = trends.theme(held, int(number), known["sector"])
    row = one["row"]
    if row.get("summary"):
        st.markdown(f"*{row['summary']}*")
        st.caption(f"Its distinctive words: {row['name']}")
    st.markdown(
        f"**{row['companies']:,} companies added to it in {latest}: {row['share']:.1%}, "
        f"against {row['usual']:.1%} usually.** Its peak was {row['peak']:.1%} in "
        f"{row['peak_year']}.")
    years = one["years"]
    if len(years) > 1:
        label = "Companies adding to it"
        long = pd.DataFrame({"date": pd.to_datetime(years["year"].astype(str) + "-12-31"),
                             "series": label, "value": years["share"]})
        st.altair_chart(charts.lines(long, {label: charts.series_color(0)},
                                     "Share of companies", ".0%", height=240,
                                     tooltip_format=".1%"), width="stretch")
    if quarters is not None:
        one_quarter = quarters.theme(int(number))
        by = one_quarter["quarters"]
        if len(by) > 1:
            label = "Companies adding to it in quarterly reports"
            long = pd.DataFrame({"date": _quarter_dates(by["quarter"]), "series": label,
                                 "value": by["share"]})
            st.markdown("**In quarterly reports**, quarter by quarter")
            st.altair_chart(charts.lines(long, {label: charts.series_color(1)},
                                         "Share of companies", ".0%", height=220,
                                         tooltip_format=".1%"), width="stretch")
        for example in one_quarter["examples"]:
            st.markdown(f"> {example['text'][:900]}\n>\n> — added in a quarterly report filed "
                        f"{example['filed']}")
    st.markdown(f"**The passages most typical of it in {latest}**")
    for example in one["examples"]:
        name = known["name"].get(example["ticker"], "")
        st.markdown(f"> {example['text'][:900]}\n>\n> — {example['ticker']} {name}, filed "
                    f"{example['filed']}")
    left, right = st.columns(2)
    with left:
        st.markdown(f"**First to raise it** in the past {trends.USUAL_YEARS} years")
        _people(one["early"], known)
    with right:
        st.markdown(f"**By sector**, companies adding to it in {latest}")
        st.dataframe(one["sectors"], hide_index=True, height=250,
                     column_config={"sector": "Sector", "companies": "Companies"})
