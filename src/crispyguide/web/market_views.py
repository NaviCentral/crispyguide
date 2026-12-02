"""The Market tab: gauges of what is changing, and what is furthest from normal."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from crispyguide.observatory import gauges, measures
from crispyguide.research.data import Dataset
from crispyguide.web import charts

MARKET = "The market"
COLUMNS = {
    "title": st.column_config.Column("Gauge", width="medium"),
    "now": st.column_config.Column("Now"),
    "percentile": st.column_config.ProgressColumn(
        "Against its history", min_value=0, max_value=1, format="percent",
        help="The share of its earlier months that today's reading is higher than"),
    "usual": st.column_config.Column("Its middle", help="The middle reading of its history"),
    "three": st.column_config.Column("3 months ago"),
    "year": st.column_config.Column("A year ago"),
    "months": st.column_config.NumberColumn("Months", help="Months of history"),
    "meaning": st.column_config.Column("What it is", width="large"),
}


@st.cache_resource(max_entries=2, show_spinner="Working out the gauges (under a minute, once "
                                               "a day)…")
def _gauges(_data: Dataset, data_dir: str, key: str) -> gauges.Gauges:
    return gauges.load(_data, Path(data_dir))


@st.cache_data(max_entries=4, show_spinner=False)
def _tables(_held: gauges.Gauges, key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return gauges.table(_held), gauges.sector_table(_held)


def _shown(rows: pd.DataFrame) -> pd.DataFrame:
    """Readings written out in each gauge's own units."""
    def text(column: str) -> list[str]:
        return [gauges.show(gauges.BY_NAME[name], value)
                for name, value in zip(rows["gauge"], rows[column])]

    out = rows.assign(now=text("latest"), usual=text("median"), three=text("ago_3m"),
                      year=text("ago_12m"))
    out["months"] = out["months"] - 1
    return out


def _readings(rows: pd.DataFrame, sector: bool = False, meaning: bool = True) -> None:
    order = [*(["sector"] if sector else []), "title", "now", "percentile", "usual", "three",
             "year", "months", *(["meaning"] if meaning else [])]
    st.dataframe(_shown(rows), hide_index=True, column_order=order,
                 column_config={**COLUMNS, "sector": "Sector"})


def market_tab(settings, data: Dataset) -> None:
    data_dir = settings.data_dir
    key = json.dumps(measures.stamp(data), sort_keys=True)
    if not gauges.ready(data, data_dir) and not st.session_state.get("market.prepare"):
        st.info("The gauges haven't been worked out from today's data yet. The scheduler does "
                "it each morning; it takes under a minute.")
        if st.button("Work them out now"):
            st.session_state["market.prepare"] = True
            st.rerun()
        return
    held = _gauges(data, str(data_dir), key)
    table, sectors = _tables(held, key)
    st.caption(
        f"About fifty readings of the stocks the models rank and of the economy, at the "
        f"close on {held.through.date()}. A reading means little alone, so each is set "
        "against its own history: the bar shows the share of its earlier months that "
        "today's is higher than. Month ends, and the latest close.")

    odd = table[table["unusual"]].sort_values("far", ascending=False)
    st.subheader("Furthest from normal")
    if odd.empty:
        st.info(f"Nothing: every gauge with {gauges.MIN_HISTORY} months of history is "
                "inside the middle nine tenths of it.")
    else:
        st.caption(f"In the top or bottom twentieth of at least {gauges.MIN_HISTORY} months "
                   "of their own history, the most extreme first.")
        _readings(odd)
    odd_sectors = sectors[sectors["unusual"]].sort_values("far", ascending=False)
    if len(odd_sectors):
        with st.expander(f"Sectors furthest from their own normal ({len(odd_sectors)} "
                         "readings)", expanded=odd.empty):
            _readings(odd_sectors.head(40), sector=True, meaning=False)

    st.subheader("Every gauge")
    groups = [g for g in gauges.GROUPS if (table["group"] == g).any()]
    for tab, group in zip(st.tabs(groups), groups):
        with tab:
            _readings(table[table["group"] == group])

    st.subheader("One gauge, and what followed readings like today's")
    names = list(table["gauge"])
    if not names:
        return
    first = odd["gauge"].iloc[0] if len(odd) else names[0]
    c1, c2 = st.columns([3, 2])
    name = c1.selectbox(
        "Gauge", names, index=names.index(first), key="market.gauge",
        format_func=lambda n: f"{gauges.BY_NAME[n].group}: {gauges.BY_NAME[n].title}")
    gauge = gauges.BY_NAME[name]
    own = sorted(sectors.loc[sectors["gauge"] == name, "sector"]) if gauge.sectors else []
    where = c2.selectbox("For", [MARKET, *own], key="market.sector", disabled=not own)
    sector = None if where == MARKET else where
    try:
        lines = gauges.describe(held, name, sector)
        series = gauges.history(held, name, sector)
    except ValueError as exc:
        st.error(str(exc))
        return
    st.markdown(f"**{lines[0]}**")
    for line in lines[1:]:
        st.markdown(line)
    if len(series) > 1:
        label = gauge.title + (f", {sector}" if sector else "")
        middle = float(series.iloc[:-1].median())
        long = pd.concat([
            pd.DataFrame({"date": series.index, "series": label, "value": series.to_numpy()}),
            pd.DataFrame({"date": series.index, "series": "Its middle", "value": middle})],
            ignore_index=True)
        fmt = {"share": ".0%", "points": ".2f"}.get(
            gauge.unit, ",.0f" if series.abs().max() >= 100 else ".2f")
        st.altair_chart(
            charts.lines(long, {label: charts.series_color(0),
                                "Its middle": charts.reference_color()}, gauge.title, fmt,
                         height=300, tooltip_format=fmt.replace(".0%", ".1%")),
            width="stretch")
    if own and sector is None:
        st.markdown("**By sector**, each against its own history")
        _readings(sectors[sectors["gauge"] == name].sort_values("latest", ascending=False),
                  sector=True, meaning=False)
