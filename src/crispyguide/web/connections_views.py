"""The Connections tab: which stocks move together, what each responds to, what their
reports say of each other, and who sells to whom."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from crispyguide.filings import customers, kinship, trends
from crispyguide.observatory import links, measures
from crispyguide.research.data import Dataset
from crispyguide.web import charts


def _pct(label: str, help: str | None = None):
    return st.column_config.NumberColumn(label, format="percent", help=help)


def _number(label: str, help: str | None = None):
    return st.column_config.NumberColumn(label, format="%.2f", help=help)


@st.cache_resource(max_entries=2, show_spinner="Working out what moves with what (under a "
                                               "minute, once a day)…")
def _links(_data: Dataset, data_dir: str, key: str) -> links.Links:
    return links.load(_data, Path(data_dir))


@st.cache_resource(max_entries=2, show_spinner=False)
def _kinship(data_dir: str, key: str) -> kinship.Kinship:
    return kinship.load(Path(data_dir))


@st.cache_resource(max_entries=2, show_spinner=False)
def _customers(data_dir: str, key: str) -> customers.Customers:
    return customers.load(Path(data_dir))


@st.cache_data(max_entries=2, show_spinner=False)
def _names(_data: Dataset, key: str) -> pd.Series:
    return trends.companies(_data)["name"]


def connections_tab(settings, data: Dataset) -> None:
    data_dir = settings.data_dir
    key = json.dumps(measures.stamp(data), sort_keys=True)
    together, responding, words, selling = st.tabs(
        ["What moves together", "What responds to what", "In their own words",
         "Who sells to whom"])
    if links.ready(data, data_dir) or st.session_state.get("links.prepare"):
        held = _links(data, str(data_dir), key)
        with together:
            _together(held)
        with responding:
            _responding(held)
    else:
        with together:
            st.info("The connections haven't been worked out from today's data yet. The "
                    "scheduler does it each morning; it takes under a minute.")
            if st.button("Work them out now", key="links.prepare.button"):
                st.session_state["links.prepare"] = True
                st.rerun()
        with responding:
            st.info("Worked out with the first page: see there.")
    with words:
        _words(data_dir)
    with selling:
        _selling(data_dir, _names(data, json.dumps(data.version, sort_keys=True)))


def _words(data_dir: Path) -> None:
    built = kinship.folder(data_dir) / "kinship.json"
    try:
        held = _kinship(str(data_dir), str(built.stat().st_mtime if built.exists() else 0))
    except ValueError as exc:
        st.info(str(exc))
        return
    st.caption(
        f"From the latest annual report of {held.meta['companies']:,} companies. Two "
        "companies read alike as far as the words that set their risk factors and "
        "management's discussion apart overlap. A company names another when that company's "
        "name is written in those sections or in its description of the business as a name: "
        "a customer, a supplier, a rival or a partner. A name that is mostly ordinary words "
        "(Waste Management, Root) counts only "
        "where it is written out with its legal ending, so the naming is a sample, not a "
        "census. A link is sure when the name has several words or the report writes it out "
        "somewhere; one word alone may be something else (Chevron is also a legal doctrine, "
        "Miami a city).")
    ticker = st.text_input("A company", key="kin.ticker", placeholder="XOM")
    if ticker.strip():
        try:
            found = kinship.one(held, ticker.strip())
            lines = kinship.describe(held, ticker.strip())
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.markdown(f"**{lines[0]}**")
            for line in lines[1:]:
                st.markdown(line)
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Reads most like**")
                st.dataframe(found["peers"], hide_index=True, column_config={
                    "peer": "Ticker", "name": "Company", "sector": "Sector",
                    "alike": _number("Alike")})
            with c2:
                st.markdown(f"**Its report names** ({len(found['names']):,})")
                st.dataframe(found["names"], hide_index=True, column_config={
                    "names": "Ticker", "name": "Company", "sector": "Sector",
                    "times": "Times", "sure": "Sure"})
            with c3:
                st.markdown(f"**Named by** ({len(found['named_by']):,})")
                st.dataframe(found["named_by"], hide_index=True, column_config={
                    "ticker": "Ticker", "name": "Company", "sector": "Sector",
                    "times": "Times", "sure": "Sure"})
    odd = kinship.unlike_their_sector(held)
    st.markdown(f"**Reading like another sector** ({len(odd):,})")
    st.caption("Six or more of the ten reports closest to theirs belong to a sector other "
               "than their own.")
    st.dataframe(odd, hide_index=True, height=320, column_config={
        "ticker": "Ticker", "name": "Company", "sector": "Sector", "reads_like": "Reads like",
        "reads_like_share": _pct("Of its ten closest")})
    st.markdown("**Named in the most other companies' reports**")
    st.caption("Reports: those naming it for sure. More: those using one word alone.")
    st.dataframe(kinship.most_named(held, 60), hide_index=True, height=320, column_config={
        "names": "Ticker", "name": "Company", "sector": "Sector", "reports": "Reports",
        "more": "More, by one word"})


def _together(held: links.Links) -> None:
    stocks, meta = held.stocks, held.meta
    st.caption(
        f"The {len(stocks):,} stocks ranked at {meta['through']}, over the past "
        f"{meta['days']} trading days. The market's part of each stock's daily moves is taken "
        "out first, so what is compared is how stocks move apart from the market: with their "
        "sector, with another, or with a handful of others.")
    ticker = st.text_input("A stock", key="links.ticker", placeholder="XOM",
                           help="Its sector by behaviour, the group it moves with, its "
                                "closest company, and what it responds to.")
    if ticker.strip():
        try:
            found = links.one(held, ticker.strip())
            lines = links.describe(held, ticker.strip())
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.markdown(f"**{lines[0]}**")
            for line in lines[1:]:
                st.markdown(line)
            left, right = st.columns(2)
            with left:
                st.markdown("**Closest company**")
                st.dataframe(found["peers"], hide_index=True, column_config={
                    "ticker": "Ticker", "name": "Company", "sector": "Sector",
                    "industry": "Industry", "correlation": _number("Correlation")})
            with right:
                st.markdown("**What it responds to**")
                st.dataframe(
                    found["responds"].assign(driver=lambda f: f["driver"].map(
                        lambda d: links.DRIVERS[d][0])),
                    hide_index=True, column_order=["driver", "effect", "t", "beta"],
                    column_config={
                        "driver": "A typical week's rise in",
                        "effect": _pct("Went with", "The stock's move, the others held still"),
                        "t": st.column_config.NumberColumn("t", format="%.1f"),
                        "beta": _number("Beta")})

    unlike = stocks[stocks["unlike"]].sort_values("marketcap", ascending=False)
    st.markdown(f"**Trading unlike their own sector** ({len(unlike):,})")
    st.caption(f"Closer to another sector's average move than to their own, by at least "
               f"{links.MARGIN:.2f} of correlation. Largest companies first.")
    st.dataframe(unlike, hide_index=True, height=320,
                 column_order=["ticker", "name", "sector", "like", "like_fit", "own_fit",
                               "industry"],
                 column_config={"ticker": "Ticker", "name": "Company", "sector": "Sector",
                                "like": "Trades like", "like_fit": _number("Correlation"),
                                "own_fit": _number("With its own"), "industry": "Industry"})
    changed = stocks[stocks["changed"]].sort_values("marketcap", ascending=False)
    with st.expander(f"Trading like a different sector from a year ago ({len(changed):,})"):
        st.dataframe(changed, hide_index=True, height=320,
                     column_order=["ticker", "name", "sector", "like_before", "like", "like_fit"],
                     column_config={"ticker": "Ticker", "name": "Company", "sector": "Sector",
                                    "like_before": "A year ago", "like": "Now",
                                    "like_fit": _number("Correlation")})
    st.markdown(f"**Groups that move as one** ({len(held.groups)}, the tightest first)")
    st.caption("Sorted by behaviour alone, then described by what is in them. A group that "
               "is mostly one industry is no surprise; one that mixes sectors is a common "
               "exposure the sector labels don't show.")
    st.dataframe(held.groups, hide_index=True, height=360,
                 column_order=["stocks", "sector", "sector_share", "industries", "fit",
                               "largest"],
                 column_config={
                     "stocks": "Stocks", "sector": "Mostly", "sector_share": _pct("Share"),
                     "industries": st.column_config.Column("Industries", width="medium"),
                     "fit": _number("Tightness", "The average correlation of its stocks with "
                                                 "the group's common move"),
                     "largest": st.column_config.Column("Largest", width="large")})


def _responding(held: links.Links) -> None:
    meta = held.meta
    typical = meta["typical"]
    if not typical:
        st.info("The lake doesn't hold the yields, spreads and funds this needs.")
        return

    def week(driver: str) -> str:
        size = typical[driver]
        return f"{size:.2f} points" if driver in ("rates", "credit") else f"{size:.1%}"

    st.caption(
        f"Weekly returns over {meta['weeks']} weeks, set against all of these at once: "
        + "; ".join(f"{links.DRIVERS[d][0].lower()} ({links.DRIVERS[d][1]}; a typical week "
                    f"is {week(d)})" for d in typical)
        + ". Each figure is the move that went with a typical week's rise in one, the others "
        "held still. It describes the past three years, and it can change.")
    table = links.sector_responses(held)
    order = [d for d in links.DRIVERS if d in table.columns]
    if not order:
        st.info("There are too few weeks of prices yet to say what responds to what.")
        return
    shown = table[["sector"]].copy()
    for d in order:
        shown[d] = table[d].where(table[f"t_{d}"].abs() >= 2)
    st.markdown("**Sectors**: blank where the link can't be told from chance")
    st.dataframe(shown, hide_index=True, column_config={
        "sector": "Sector", **{d: _pct(links.DRIVERS[d][0]) for d in order}})
    driver = st.selectbox("Stocks that respond most to", order, key="links.driver",
                          format_func=lambda d: links.DRIVERS[d][0])
    up, down = links.most(held, driver)
    left, right = st.columns(2)
    config = {"ticker": "Ticker", "name": "Company", "sector": "Sector",
              "effect": _pct("Went with"), "t": st.column_config.NumberColumn("t", format="%.1f")}
    with left:
        st.markdown("**Rose with it most**")
        st.dataframe(up, hide_index=True, column_config=config)
    with right:
        st.markdown("**Fell with it most**")
        st.dataframe(down, hide_index=True, column_config=config)


def _selling(data_dir: Path, names: pd.Series) -> None:
    built = customers.links_folder(data_dir) / "customers.json"
    try:
        held = _customers(str(data_dir), str(built.stat().st_mtime if built.exists() else 0))
    except ValueError as exc:
        st.info(str(exc))
        return
    meta = held.meta
    st.caption(
        "A company must say which customers bring in 10% or more of its revenue, and many name "
        f"them. Of {meta['reports']:,} annual reports since 2006, {meta['naming']:,} name such "
        "a customer that the models could rank; most give its share of revenue. A customer is "
        "found under every name it has filed under (Wal-Mart Stores, then Walmart) and the "
        "short names a report gives it; where a sentence names several customers and one "
        "share, the share is theirs together and isn't given to any. Customers that are "
        "private, foreign or the government aren't counted. Each link shows the sentence it "
        "came from: read it before relying on it.")
    ticker = st.text_input("A company", key="cus.ticker", placeholder="SWKS")

    def named(frame: pd.DataFrame, column: str) -> pd.DataFrame:
        return frame.assign(name=frame[column].map(names))

    if ticker.strip():
        found = customers.one(held, ticker.strip())
        lines = customers.describe(held, ticker.strip())
        st.markdown(f"**{lines[0]}**")
        if len(found["customers"]):
            st.dataframe(named(found["customers"], "customer"), hide_index=True,
                         column_order=["customer", "name", "share", "sentence"],
                         column_config={
                             "customer": "Customer", "name": "Company",
                             "share": st.column_config.NumberColumn("Share of revenue",
                                                                    format="%g%%"),
                             "sentence": st.column_config.Column("As the report puts it",
                                                                 width="large")})
        history = found["history"]
        shown = history[history.notna().sum(axis=1) > 1] if len(history) else history
        if len(shown) and len(history.columns) > 1:
            order = list(shown.max(axis=1).sort_values(ascending=False)
                         .index[: charts.MAX_SERIES])
            long = (shown.loc[order].rename_axis("series").reset_index()
                    .melt(id_vars="series", var_name="year", value_name="value")
                    .dropna(subset=["value"]))
            long["date"] = pd.to_datetime(long["year"].astype(int).astype(str) + "-12-31")
            long["value"] = long["value"] / 100
            st.markdown("**The share of its revenue each has brought in**, by the year the "
                        "report was filed")
            st.altair_chart(charts.lines(
                long[["date", "series", "value"]],
                {s: charts.series_color(k) for k, s in enumerate(order)},
                "Share of revenue", ".0%", height=260, tooltip_format=".1%"), width="stretch")
        by = found["named_by"]
        st.markdown(f"**Named as a large customer in other companies' latest reports** "
                    f"({by['ticker'].nunique():,}): the suppliers that depend on it")
        if len(by):
            st.dataframe(named(by, "ticker"), hide_index=True,
                         column_order=["ticker", "name", "share", "filed", "sentence"],
                         column_config={
                             "ticker": "Supplier", "name": "Company",
                             "share": st.column_config.NumberColumn("Of its revenue",
                                                                    format="%g%%"),
                             "filed": st.column_config.DateColumn("Report filed"),
                             "sentence": st.column_config.Column("As the report puts it",
                                                                 width="large")})
    left, right = st.columns(2)
    with left:
        st.markdown("**Named as a large customer by the most companies**")
        st.caption("In their latest reports; the typical share is the median of those "
                   "that give one.")
        st.dataframe(named(customers.most_named(held, 60), "customer"), hide_index=True,
                     height=360, column_order=["customer", "name", "suppliers",
                                               "median_share"],
                     column_config={"customer": "Ticker", "name": "Company",
                                    "suppliers": "Companies naming it",
                                    "median_share": st.column_config.NumberColumn(
                                        "Typical share", format="%g%%")})
    with right:
        st.markdown("**The most dependent on one customer**")
        st.caption("The largest share of revenue the latest report gives one named customer.")
        top = customers.most_dependent(held, 60)
        top = top.assign(name=top["ticker"].map(names),
                         customer_name=top["customer"].map(names))
        st.dataframe(top, hide_index=True, height=360,
                     column_order=["ticker", "name", "share", "customer", "customer_name"],
                     column_config={"ticker": "Ticker", "name": "Company",
                                    "share": st.column_config.NumberColumn(
                                        "Share", format="%g%%"),
                                    "customer": "Customer", "customer_name": "Its name"})
