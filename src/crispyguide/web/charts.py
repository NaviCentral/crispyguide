"""Charts for the web UI: one palette, stepped separately for light and dark themes.

Series colors are categorical slots in a fixed order, checked for colour-vision
deficiency separation and contrast with the dataviz validator against
Streamlit's light (#ffffff) and dark (#0e1117) backgrounds. Four light-mode
slots fall below 3:1 contrast, so every chart is paired with a table view.
The benchmark is drawn in neutral grey as a reference, never in a series hue.
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

SERIES = {
    "light": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"],
    "dark": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef"],
}
MAX_SERIES = len(SERIES["light"])
REFERENCE = {"light": "#666666", "dark": "#9c9c9c"}  # benchmark line
INK = {"light": "#666666", "dark": "#9c9c9c"}  # labels: text ink, never a series color
RULE = {"light": "#c2c2c2", "dark": "#474747"}  # hover crosshair


def theme() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def series_color(slot: int) -> str:
    return SERIES[theme()][slot]


def reference_color() -> str:
    return REFERENCE[theme()]


def _end_labels(long: pd.DataFrame, min_gap: float = 0.08) -> alt.Chart:
    """Name each line at its right end, nudged apart so labels don't overlap."""
    last = long.sort_values("date").groupby("series", sort=False).tail(1)
    span = float(long["value"].max() - long["value"].min()) or 1.0
    placed, previous = [], None
    for row in last.sort_values("value").itertuples():
        y = row.value if previous is None else max(row.value, previous + span * min_gap)
        placed.append({"date": row.date, "y": y, "label": row.series})
        previous = y
    return (
        alt.Chart(pd.DataFrame(placed))
        .mark_text(align="right", baseline="bottom", dx=-4, dy=-6, color=INK[theme()])
        .encode(x="date:T", y="y:Q", text="label:N")
    )


def lines(
    long: pd.DataFrame, colors: dict[str, str], y_title: str, y_format: str, height: int = 320,
    tooltip_format: str | None = None,
) -> alt.LayerChart:
    """Line chart with a legend, end labels (up to four lines) and a hover crosshair.

    `long` has columns date, series, value. `colors` maps each series to its color,
    in legend order; a series keeps its color however many others are shown.
    Axis labels use `y_format`, the hover readout `tooltip_format` (default the same).
    """
    order = list(colors)
    scale = alt.Scale(domain=order, range=[colors[s] for s in order])
    # Hover tooltips read one row per date with a column per series. Columns get
    # neutral names because Vega treats dots in field names as nesting.
    keys = {s: f"s{i}" for i, s in enumerate(order)}
    wide = long.pivot(index="date", columns="series", values="value")
    wide = wide.reindex(columns=order).rename(columns=keys).reset_index()

    hover = alt.selection_point(
        fields=["date"], nearest=True, on="pointerover", clear="pointerout", empty=False
    )
    x = alt.X("date:T", title=None)
    y = alt.Y("value:Q", title=y_title, axis=alt.Axis(format=y_format))
    color = alt.Color("series:N", scale=scale, sort=order,
                      legend=alt.Legend(title=None, orient="top"))
    base = alt.Chart(long).encode(x=x, y=y, color=color)
    layers = [
        base.mark_line(strokeWidth=2, interpolate="linear"),
        base.mark_circle(size=64).encode(
            opacity=alt.condition(hover, alt.value(1), alt.value(0))
        ),
        alt.Chart(wide)
        .mark_rule(color=RULE[theme()], strokeWidth=1)
        .encode(
            x="date:T",
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=[alt.Tooltip("date:T", title="Date")]
            + [alt.Tooltip(f"{keys[s]}:Q", title=s, format=tooltip_format or y_format)
               for s in order],
        )
        .add_params(hover),
    ]
    if len(order) <= 4:
        layers.append(_end_labels(long))
    return alt.layer(*layers).properties(height=height)


def histogram(values: pd.Series, markers: dict[str, float], x_title: str,
              value_format: str = ".2f", bins: int = 24, height: int = 240) -> alt.LayerChart:
    """How many values fall in each range, with labelled vertical markers (the
    benchmark, the default settings). Markers are neutral rules named in text ink."""
    counts, edges = np.histogram(values.dropna(), bins=bins)
    data = pd.DataFrame({"low": edges[:-1], "high": edges[1:],
                         "mid": (edges[:-1] + edges[1:]) / 2, "count": counts})
    low = min([edges[0], *markers.values()])
    high = max([edges[-1], *markers.values()])
    pad = (high - low) * 0.04 or 0.01
    scale = alt.Scale(domain=[low - pad, high + pad], nice=False)
    x = alt.X("mid:Q", title=x_title, axis=alt.Axis(format=value_format), scale=scale)
    layers = [
        alt.Chart(data[data["count"] > 0])
        .mark_bar(size=14, color=series_color(0), cornerRadiusEnd=4)
        # A quarter of headroom above the tallest bar, where the marker labels sit.
        .encode(x=x, y=alt.Y("count:Q", title="Variants",
                             scale=alt.Scale(domain=[0, max(int(counts.max()), 1) * 1.25])),
                tooltip=[alt.Tooltip("low:Q", title="From", format=value_format),
                         alt.Tooltip("high:Q", title="To", format=value_format),
                         alt.Tooltip("count:Q", title="Variants")])
    ]
    # Labels sit at the top, stepped down so two close markers don't collide; the
    # rightmost label goes to the left of its rule so it stays inside the plot.
    ordered = sorted(markers.items(), key=lambda kv: kv[1])
    for i, (name, value) in enumerate(ordered):
        marker = pd.DataFrame({"value": [value], "label": [f"{name} {value:{value_format}}"]})
        last = i == len(ordered) - 1 and len(ordered) > 1
        layers.append(alt.Chart(marker).mark_rule(color=REFERENCE[theme()], strokeWidth=1.5)
                      .encode(x=alt.X("value:Q", scale=scale)))
        layers.append(alt.Chart(marker)
                      .mark_text(align="right" if last else "left", dx=-5 if last else 5,
                                 baseline="top", color=INK[theme()])
                      .encode(x=alt.X("value:Q", scale=scale), y=alt.value(2 + 15 * i),
                              text="label:N"))
    return alt.layer(*layers).properties(height=height)


def quintile_bars(summary: pd.DataFrame, height: int = 260) -> alt.LayerChart:
    """Annualised return per score quintile; the two ends are labelled."""
    data = pd.DataFrame(
        {"quintile": [q for q in summary.index if q.startswith("Q") and "-" not in q]}
    )
    data["ret"] = summary.loc[data["quintile"], "annualised return"].to_numpy()
    x = alt.X("quintile:O", title="Score quintile (Q5 = best ranked)", sort=None,
              axis=alt.Axis(labelAngle=0), scale=alt.Scale(paddingInner=0.5))
    y = alt.Y("ret:Q", title="Return a year", axis=alt.Axis(format=".0%"))
    bars = (
        alt.Chart(data)
        .mark_bar(color=series_color(0), cornerRadiusEnd=4)
        .encode(x=x, y=y, tooltip=[alt.Tooltip("quintile:O", title="Quintile"),
                                   alt.Tooltip("ret:Q", title="Return a year", format=".1%")])
    )
    ends = data.iloc[[0, -1]]
    labels = [
        alt.Chart(ends[ends["ret"] >= 0])
        .mark_text(baseline="bottom", dy=-4, color=INK[theme()])
        .encode(x=x, y=y, text=alt.Text("ret:Q", format=".1%")),
        alt.Chart(ends[ends["ret"] < 0])
        .mark_text(baseline="top", dy=4, color=INK[theme()])
        .encode(x=x, y=y, text=alt.Text("ret:Q", format=".1%")),
    ]
    return alt.layer(bars, *labels).properties(height=height)
