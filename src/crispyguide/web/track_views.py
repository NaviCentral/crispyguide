"""The Track record tab: each strategy's month-end picks, recorded at the time, and
how they have done since."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from crispyguide.research import strategies, track
from crispyguide.research.data import BENCHMARK, Dataset
from crispyguide.web import charts

SUMMARY_COLUMNS = {
    "track": st.column_config.Column("Track"),
    "strategy": st.column_config.Column("Strategy"),
    "since": st.column_config.Column("Since", help="The first recorded month's trade date."),
    "months": st.column_config.NumberColumn("Months", format="%d"),
    "total_return": st.column_config.NumberColumn("Return", format="percent",
                                                  help="Since the first trade, after costs."),
    "spy": st.column_config.NumberColumn("SPY", format="percent"),
    "excess": st.column_config.NumberColumn("vs SPY", format="percent"),
    "max_drawdown": st.column_config.NumberColumn("Max drawdown", format="percent"),
    "forward_ic": st.column_config.NumberColumn(
        "Forward IC", format="%.3f",
        help="Mean rank correlation of each month's scores, across the whole ranking, with "
             "the returns over the month that followed."),
    "ic_months": st.column_config.NumberColumn("IC months", format="%d"),
    "last_recorded": st.column_config.Column("Last recorded"),
    "active": st.column_config.CheckboxColumn("Recording"),
}


def _stamp(data_dir: Path) -> float:
    file = track.path(data_dir)
    return file.stat().st_mtime if file.exists() else 0.0


@st.cache_data(max_entries=10, show_spinner="Replaying the recorded picks…")
def _records(_data: Dataset, data_dir: str, key: str):
    data_dir = Path(data_dir)
    summary = track.summary(_data, data_dir)
    curves = {}
    for name in summary["track"]:
        rec = track.performance(_data, data_dir, name)
        if rec.daily is not None and len(rec.daily) > 1:
            curves[name] = rec
    return summary, curves


def track_tab(settings, data: Dataset, strategy) -> None:
    data_dir = settings.data_dir
    track.ensure_defaults(data_dir)
    st.caption(
        "At each month end, once the next day's close is in, the scheduler records what "
        "every tracked strategy would buy, and that record is never recomputed. So unlike a "
        "backtest, nothing here could have been fitted to the returns: it is the honest test "
        "of a strategy, and of the models in particular. Returns are after costs, trading at "
        "the close after each month end, as the backtester does."
    )
    key = f"{data.version}-{_stamp(data_dir)}"
    summary, curves = _records(data, str(data_dir), key)
    if not summary["months"].any():
        found = track.month_end(data.calendar)
        when = (f"The latest month end, {found[0]:%Y-%m-%d}, has its trade-day close in, "
                "so run `cg track record` on the server, or wait for tomorrow's scheduler run."
                if found and found[1] == data.calendar[-1] else
                "The next month end is recorded the morning after the following trading "
                "day's close comes in.")
        st.info(f"Nothing recorded yet. {when}")
    st.dataframe(summary, hide_index=True, column_config=SUMMARY_COLUMNS,
                 column_order=list(SUMMARY_COLUMNS))

    shown = list(curves)
    if len(shown) > charts.MAX_SERIES:  # no more lines than there are colours to tell apart
        shown = st.multiselect(f"Tracks on the chart (up to {charts.MAX_SERIES})", shown,
                               default=shown[: charts.MAX_SERIES],
                               max_selections=charts.MAX_SERIES, key="track.shown")
    if shown:
        chosen = {name: curves[name] for name in shown}
        long = pd.concat(
            [pd.DataFrame({"date": rec.daily.index, "series": name,
                           "value": (1 + rec.daily["strategy"]).cumprod().to_numpy()})
             for name, rec in chosen.items()]
            + [pd.DataFrame({"date": rec.daily.index, "series": BENCHMARK,
                             "value": (1 + rec.daily["benchmark"]).cumprod().to_numpy()})
               for rec in [max(chosen.values(), key=lambda r: len(r.daily))]],
            ignore_index=True)
        colors = {name: charts.series_color(i) for i, name in enumerate(chosen)}
        colors[BENCHMARK] = charts.reference_color()
        st.altair_chart(charts.lines(long, colors, "Value of $1", "$.2f"), width="stretch")

    for t in track.tracks(data_dir):
        rec = curves.get(t["name"])
        label = f"{t['name']}: {t['strategy']}" + ("" if t["active"] else " (stopped)")
        with st.expander(label):
            st.caption("Parameters: " + ", ".join(f"{k} = {v}" for k, v in t["params"].items()))
            if rec is not None:
                names = data.describe(rec.holdings["ticker"])["name"]
                st.markdown(f"**Latest picks** (month end {rec.entries['signal_date'].iloc[-1]:%Y-%m-%d})")
                st.dataframe(rec.holdings.assign(name=rec.holdings["ticker"].map(names)),
                             hide_index=True, column_order=["ticker", "name", "weight"],
                             column_config={"ticker": "Ticker", "name": "Name",
                                            "weight": st.column_config.NumberColumn(
                                                "Weight", format="percent")})
                st.dataframe(rec.entries[["signal_date", "trade_date", "recorded_at",
                                          "days_late", "positions", "model"]],
                             hide_index=True, column_config={
                                 "signal_date": st.column_config.DateColumn("Month end"),
                                 "trade_date": st.column_config.DateColumn("Traded"),
                                 "recorded_at": "Recorded (UTC)", "days_late": "Days late",
                                 "positions": "Positions", "model": "Model trained"})
            if t["active"] and st.button("Stop recording", key=f"track.stop.{t['id']}",
                                         help="Its record so far stays."):
                track.stop(data_dir, t["name"])
                st.rerun()

    if strategy is not None:
        with st.form("track.add", clear_on_submit=True):
            st.markdown(f"**Track the sidebar's strategy** ({strategy.title}, with its "
                        "current parameters), from the next month end")
            c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
            name = c1.text_input("Name", placeholder=f"{strategy.name} variant")
            if c2.form_submit_button("Start tracking", width="stretch"):
                try:
                    track.add(data_dir, name, strategy.name, strategies.params_dict(strategy))
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
