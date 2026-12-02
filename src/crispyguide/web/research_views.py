"""Web UI for research: the strategy sidebar, the Screener tab and the Backtest tab."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import pandas as pd
import streamlit as st

from crispyguide.research import backtest, runs, significance, strategies, sweep
from crispyguide.research.data import RISK_FREE, Dataset, data_version
from crispyguide.web import charts

LABELS = {
    "rank": "Rank",
    "target": "Target weight",
    "weight": "Weight",
    "name": "Name",
    "sector": "Sector",
    "price": "Price",
    "marketcap": "Market cap ($M)",
    "momentum": "Momentum (12m skip 1m)",
    "mom_12_1": "Momentum (12m skip 1m)",
    "earnings_yield": "EBIT / EV",
    "book_to_market": "Book / market",
    "gross_profitability": "Gross profit / assets",
    "momentum_rank": "Momentum pctile",
    "value_rank": "Value pctile",
    "quality_rank": "Quality pctile",
    "score": "Score",
    "model_score": "Model pctile",
    "buyers": "Insider buyers",
    "officer_buyers": "Officers and directors",
    "sellers": "Insider sellers",
    "bought_share": "Bought / market cap",
    "part": "Part",
    "beats_cash": "Beats T-bills",
    "carry": "Yield over T-bills",
    "stand_aside": "Stands aside (a filter is on)",
    "warnings": "Warnings (past year)",
}
PERCENT = {"target", "weight", "momentum", "mom_12_1", "earnings_yield", "gross_profitability",
           "bought_share", "carry"}
DECIMAL = {"book_to_market", "momentum_rank", "value_rank", "quality_rank", "score",
           "model_score"}


def _column_config(columns, strategy_name: str) -> dict:
    config = {}
    for c in columns:
        label = LABELS.get(c, c)
        if c.startswith("return_"):
            label = f"{c.removeprefix('return_')} return"
        if c in PERCENT or c.startswith("return_") or (c == "score" and strategy_name == "etf-rotation"):
            config[c] = st.column_config.NumberColumn(label, format="percent")
        elif c in DECIMAL:
            config[c] = st.column_config.NumberColumn(label, format="%.2f")
        elif c == "price":
            config[c] = st.column_config.NumberColumn(label, format="dollar")
        elif c == "marketcap":
            config[c] = st.column_config.NumberColumn(label, format="localized")
        elif c == "rank":
            config[c] = st.column_config.NumberColumn(label, format="%d")
        else:
            config[c] = st.column_config.Column(label)
    return config


# ---------------------------------------------------------------- shared state


@st.cache_resource(max_entries=1, show_spinner="Loading prices…")
def _dataset(lake: str, version: str) -> Dataset:
    return Dataset(Path(lake))


def dataset(lake: Path) -> Dataset:
    # Keyed on the data version, so the nightly update is picked up automatically.
    return _dataset(str(lake), json.dumps(data_version(lake), sort_keys=True))


@st.cache_data(max_entries=20, show_spinner="Ranking the universe…")
def _screen(_strategy, _data: Dataset, key: str):
    return backtest.screen(_strategy, _data)


@st.cache_data(max_entries=100)
def _load_run(data_dir: str, run_id: str):
    return runs.load(Path(data_dir), run_id)  # runs never change once saved


def _widget(f, key: str):
    default, help_text = f.default, f.metadata["help"]
    choices = f.metadata.get("choices")
    label = f.name.replace("_", " ").capitalize()
    if isinstance(default, bool):
        return st.checkbox(label, value=default, help=help_text, key=key)
    if isinstance(default, tuple):
        picked = st.multiselect(label, list(choices), default=list(default), help=help_text, key=key)
        return tuple(picked)
    if choices:
        return st.selectbox(label, list(choices), index=list(choices).index(default),
                            help=help_text, key=key)
    if isinstance(default, int):
        return int(st.number_input(label, min_value=0, value=default, step=1, help=help_text,
                                   key=key))
    return float(st.number_input(label, min_value=0.0, value=float(default),
                                 step=f.metadata.get("step", 1.0), help=help_text, key=key))


def strategy_sidebar():
    """Strategy and parameters, shared by the Screener and Backtest tabs."""
    with st.sidebar:
        st.header("Strategy")
        st.caption("Used by the Screener, Backtest and Portfolio trade list.")
        name = st.selectbox("Strategy", list(strategies.STRATEGIES),
                            format_func=lambda n: strategies.STRATEGIES[n][0].title)
        cls, params_cls = strategies.STRATEGIES[name]
        st.caption(cls.description)
        with st.expander("Parameters"):
            values = {f.name: _widget(f, key=f"param.{name}.{f.name}") for f in fields(params_cls)}
            if st.button("Reset to defaults"):
                for key in [k for k in st.session_state if str(k).startswith(f"param.{name}.")]:
                    del st.session_state[key]
                st.rerun()
        try:
            return cls(params_cls(**values))
        except ValueError as exc:
            st.error(str(exc))
            return None


# ---------------------------------------------------------------- screener


def screener_tab(strategy, data: Dataset) -> None:
    model = strategy.cache_key(data) if hasattr(strategy, "cache_key") else None
    key = json.dumps([data.version, strategy.name, strategies.params_dict(strategy), model])
    try:
        date, table, weights = _screen(strategy, data, key)
    except ValueError as exc:
        st.error(str(exc))
        return
    st.subheader(f"{strategy.title}, as of the close on {date:%Y-%m-%d}")
    note = strategy.status(data) if hasattr(strategy, "status") else None
    if note:
        st.caption(note)
    st.caption(
        f"{len(table):,} eligible. Backtests assume you trade at the next day's close."
    )

    columns = [c for c in strategy.display_columns if c in table.columns and c != "rank"]
    picks = table.reindex(weights.index)[["rank", *columns]].assign(target=weights)
    if RISK_FREE in picks.index and "name" in picks:
        picks.loc[RISK_FREE, "name"] = "T-bills (cash)"
    st.markdown("**Target portfolio**")
    order = ["target", "rank", *columns]
    st.dataframe(picks[order], column_config=_column_config(order, strategy.name))
    if strategy.name == "stock-factors":
        st.caption(
            f"Already holding some? The backtest keeps a holding while its rank is "
            f"{strategy.params.keep_rank} or better, and only replaces the ones that fall "
            "further. That cuts turnover; to see by how much, backtest with keep rank set "
            "equal to top n and compare."
        )

    st.markdown("**Full ranking**")
    shown = table.head(250)[["rank", *columns]]
    st.dataframe(shown, column_config=_column_config(shown.columns, strategy.name))
    if len(table) > len(shown):
        st.caption(f"Top {len(shown)} of {len(table):,} shown.")


# ---------------------------------------------------------------- backtest


def _tile(column, metric: str, stats: dict, percent: bool) -> None:
    row = stats[metric]
    value, bench = row["strategy"], row["benchmark"]
    if percent:
        column.metric(metric, f"{value:.1%}", f"{(value - bench) * 100:+.1f} pts vs SPY")
    else:
        column.metric(metric, f"{value:.2f}", f"{value - bench:+.2f} vs SPY")


def _cash_note(meta: dict, data: Dataset) -> str | None:
    """Says so when a run's T-bills are partly modelled, or (a run from before the
    lake had Treasury yields) earned nothing."""
    start = pd.Timestamp(meta["start"])
    if "rates" in meta.get("data", {}):
        launched = data.cash_modelled_before()
        if launched is not None and start < launched:
            return (f"T-bills ({RISK_FREE}) before {launched:%B %Y}, when that fund began, are "
                    "modelled from the 3-month Treasury yield less the fund's fee. Cash held "
                    "then earns that, and the Sharpe ratios are measured against it.")
        return None
    if data.rates() is not None and start < (data.cash_modelled_before() or start):
        return ("This run was made before the lake held Treasury yields: its cash earned "
                "nothing before the T-bill fund began in 2007. Run it again for T-bill "
                "returns throughout.")
    return None


def _show_run(meta: dict, frames: dict[str, pd.DataFrame]) -> None:
    stats = meta["stats"]
    st.subheader(f"{meta['title']}, {meta['start']} to {meta['end']}")
    st.caption(f"Run {meta['id']} · code {meta['code']}")

    tiles = st.columns(4)
    _tile(tiles[0], "CAGR", stats, percent=True)
    _tile(tiles[1], "Sharpe ratio", stats, percent=False)
    _tile(tiles[2], "Max drawdown", stats, percent=True)
    tiles[3].metric("Turnover per year", f"{stats['Turnover per year']['strategy']:.0%}")

    daily = frames["daily"]
    equity = (1 + daily[["strategy", "benchmark"]]).cumprod()
    drawdown = equity / equity.cummax() - 1
    names = {"strategy": meta["title"], "benchmark": "SPY"}
    colors = {meta["title"]: charts.series_color(0), "SPY": charts.reference_color()}

    def long(frame):
        return (frame.rename(columns=names).rename_axis("date").reset_index()
                .melt(id_vars="date", var_name="series", value_name="value"))

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Value of $1 invested**")
        st.altair_chart(charts.lines(long(equity), colors, None, "$.2f"), width="stretch")
        st.markdown("**Drawdown from the previous peak**")
        st.altair_chart(charts.lines(long(drawdown), colors, None, ".0%", height=200),
                        width="stretch")
        with st.expander("Table view"):
            table = pd.concat(
                [equity.rename(columns=lambda c: f"{names[c]} value"),
                 drawdown.rename(columns=lambda c: f"{names[c]} drawdown")], axis=1)
            st.dataframe(table, column_config={
                c: st.column_config.NumberColumn(
                    c, format="dollar" if c.endswith("value") else "percent")
                for c in table.columns})
    with right:
        st.markdown("**Statistics**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Strategy": {m: backtest.format_metric(m, r["strategy"]) for m, r in stats.items()},
                    "SPY": {m: backtest.format_metric(m, r["benchmark"]) for m, r in stats.items()},
                }
            )
        )
        st.caption(
            "Sharpe ratio is measured against T-bill returns (BIL). Turnover counts one "
            "side of each trade; costs are already taken out of the returns."
        )
        if meta.get("confidence"):
            _show_confidence(meta)

    if "quantile_summary" in frames:
        st.markdown("**Does the score rank the whole universe?**")
        st.caption(
            "Every eligible stock, split into fifths by score at each rebalance and held "
            "equally weighted until the next one, before costs. A useful score rises from "
            "Q1 to Q5. The information coefficient (IC) is the rank correlation between "
            "a factor and the next period's return; around 0.03 or more with a t-stat "
            "above 2 is a usable signal."
        )
        qs = frames["quantile_summary"]
        left, right = st.columns(2)
        with left:
            st.altair_chart(charts.quintile_bars(qs), width="stretch")
            with st.expander("Table view"):
                st.dataframe(qs, column_config={"annualised return": st.column_config.NumberColumn(
                    "Return a year", format="percent")})
        with right:
            ic = frames["ic_summary"].rename(index=LABELS)
            st.dataframe(ic, column_config={
                "mean IC": st.column_config.NumberColumn("Mean IC", format="%.3f"),
                "t-stat": st.column_config.NumberColumn("t-stat", format="%.2f"),
                "periods positive": st.column_config.NumberColumn(
                    "Periods positive", format="percent"),
            })

    holdings = frames["holdings"]
    dates = sorted(holdings["signal_date"].unique(), reverse=True)
    st.markdown("**Holdings**")
    picked = st.selectbox("Rebalance", dates, format_func=lambda d: f"signal {pd.Timestamp(d):%Y-%m-%d}",
                          key=f"holdings.{meta['id']}")
    shown = holdings[holdings["signal_date"] == picked].set_index("ticker")
    trade_date = pd.Timestamp(shown["trade_date"].iloc[0])
    st.caption(f"Traded at the close on {trade_date:%Y-%m-%d}.")
    columns = ["weight", *[c for c in shown.columns
                           if c not in ("weight", "signal_date", "trade_date")]]
    st.dataframe(shown[columns], column_config=_column_config(columns, meta["strategy"]))

    with st.expander("Parameters and data versions"):
        st.json({"params": meta["params"], "code": meta["code"], "data": meta["data"]})


def _show_confidence(meta: dict) -> None:
    """How far the headline numbers could be luck: ranges from reshuffled histories."""
    conf, stats = meta["confidence"], meta["stats"]
    ranges = conf["intervals"]
    gap = {"CAGR over SPY": stats["CAGR"]["strategy"] - stats["CAGR"]["benchmark"],
           "Sharpe ratio over SPY": (stats["Sharpe ratio"]["strategy"]
                                     - stats["Sharpe ratio"]["benchmark"])}

    def show(metric, value, signed=False):
        if metric.startswith("Sharpe"):
            return f"{value:+.2f}" if signed else f"{value:.2f}"
        return f"{value:+.1%}" if signed else f"{value:.1%}"

    rows = []
    for metric, (low, high) in ranges.items():
        signed = metric in gap
        value = gap[metric] if signed else stats[metric]["strategy"]
        rows.append({"": metric, "Result": show(metric, value, signed),
                     "95% range": f"{show(metric, low, signed)} to {show(metric, high, signed)}"})
    st.markdown("**How sure is this?**")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        f"Ranges come from reshuffling the daily history {conf['resamples']:,} times in "
        f"blocks of about a month. The strategy beat SPY's return in "
        f"**{conf['beats_spy_return']:.0%}** of those histories and its Sharpe ratio in "
        f"**{conf['beats_spy_sharpe']:.0%}**; a dependable edge would manage 95% or more. "
        f"After allowing for its beta of {conf['beta']:.2f}, its alpha is "
        f"{conf['alpha']:+.1%} a year with a t-statistic of {conf['alpha_t']:.1f} "
        "(above 2 is conventionally significant)."
    )
    factors = conf.get("factors")
    if factors:
        names = significance.FACTOR_NAMES
        st.markdown("**Is it more than known tilts?**")
        st.dataframe(pd.DataFrame({
            "Factor": [names.get(k, k).capitalize() for k in factors["loadings"]],
            "Lean": [f"{v:+.2f}" for v in factors["loadings"].values()],
            "t-statistic": [f"{factors['loading_t'][k]:.1f}" for k in factors["loadings"]],
        }), hide_index=True)
        st.caption(
            f"After allowing for its lean towards the standard factors, its alpha is "
            f"**{factors['alpha']:+.1%}** a year with a t-statistic of "
            f"{factors['alpha_t']:.1f}; after the market alone over the same days "
            f"({factors['from'][:7]} to {factors['to'][:7]}) it is "
            f"{factors['market_alpha']:+.1%} (t-statistic {factors['market_alpha_t']:.1f}). "
            f"A lean is the return the strategy picks up for each 1% the factor makes; "
            f"together the factors explain {factors['explained']:.0%} of its daily moves. "
            "The factors are Kenneth French's: small companies over big, cheap over dear, "
            "profitable over unprofitable, slow-growing over fast-growing, and the past "
            "year's winners over its losers."
        )


# ---------------------------------------------------------------- sweeps

VARIANT_COLUMNS = {
    "CAGR": st.column_config.NumberColumn("CAGR", format="percent"),
    "Sharpe ratio": st.column_config.NumberColumn("Sharpe", format="%.2f"),
    "Max drawdown": st.column_config.NumberColumn("Max drawdown", format="percent"),
    "Beta to SPY": st.column_config.NumberColumn("Beta", format="%.2f"),
    "Turnover per year": st.column_config.NumberColumn("Turnover a year", format="percent"),
    "Trades per rebalance": st.column_config.NumberColumn(
        "Trades a rebalance", format="%.1f",
        help="Orders to place each time: entries, exits, and resizes of over a quarter of "
             "a position."),
    "alpha": st.column_config.NumberColumn(
        "Alpha a year", format="percent", help="Return left after allowing for its beta."),
    "alpha_t": st.column_config.NumberColumn("Alpha t", format="%.2f"),
    "p_alone": st.column_config.NumberColumn(
        "p alone", format="%.3f", help="The alpha's p-value as if this were the only try."),
    "adjusted_p": st.column_config.NumberColumn(
        "p of many", format="%.3f",
        help="How often the best of all the variants does at least this well when none has "
             "any edge. Under 0.05 is significant after allowing for the number tried."),
    "is_default": st.column_config.CheckboxColumn("Default"),
}


@st.cache_data(max_entries=20)
def _load_sweep(data_dir: str, sweep_id: str):
    return sweep.load(Path(data_dir), sweep_id)  # a sweep never changes once saved


@st.cache_data(max_entries=20)
def _grid_size(strategy_name: str, preset: str) -> int:
    return len(sweep.expand(strategy_name, sweep.grid_for(strategy_name, preset))[0])


PRESETS = {
    "standard": "what it picks (the standard grid)",
    "construction": "how picks become a portfolio (veto, limits, sizing, volatility target)",
    "rates": "what Treasury yields add (bond carry, the yield-curve filter)",
    "macro": "what economic data adds (the credit-stress and unemployment filters)",
}


def _sweeps(strategy, settings) -> None:
    data_dir = settings.data_dir
    st.subheader("Robustness: the same strategy under other settings")
    st.caption(
        "One backtest's settings were chosen by someone who had seen the history. A sweep "
        "runs the whole neighbourhood of settings, to show whether the result is typical "
        "of its neighbours or a lucky peak, and whether even the best variant is more than "
        "the luck of trying many."
    )
    under_way = sweep.running(data_dir)
    for r in under_way:
        st.info(f"A sweep of {r['strategy']} is {r['stage']}: {r['done']:,} of "
                f"{r['total']:,} variants.")
    c0, c1, c2 = st.columns([3, 3, 1], vertical_alignment="bottom")
    available = [] if strategy is None else [
        p for p in PRESETS if sweep.grid_for(strategy.name, p)]
    if available:
        preset = c0.selectbox("Vary", available, format_func=PRESETS.get, key="sweep.preset")
        busy = any(r["strategy"] == strategy.name for r in under_way)
        if c1.button(f"Run the {preset} sweep for {strategy.title} "
                     f"({_grid_size(strategy.name, preset):,} variants)", disabled=busy,
                     width="stretch",
                     help="Runs on the server in the background: a few minutes at most. "
                          "Press Refresh to see it finish."):
            sweep.launch(data_dir, strategy.name, preset)
            st.session_state["sweep.flash"] = ("Sweep started on the server. Press Refresh "
                                               "in a minute.")
            st.rerun()
    c2.button("Refresh", width="stretch", key="sweep.refresh")
    flash = st.session_state.pop("sweep.flash", None)
    if flash:
        st.success(flash)

    saved = sweep.list_sweeps(data_dir)
    if not saved:
        st.caption("No sweeps yet.")
        return
    by_id = {m["id"]: m for m in saved}
    ids = list(by_id)
    mine = [i for i in ids if strategy is not None and by_id[i]["strategy"] == strategy.name]
    picked = st.selectbox(
        "Show sweep", ids, index=ids.index(mine[0]) if mine else 0, key="sweep.pick",
        format_func=lambda i: f"{i}  ·  {by_id[i]['variants']:,} variants")
    meta, table = _load_sweep(str(data_dir), picked)
    summary, n = meta["summary"], meta["variants"]
    best, default = summary["best"], summary["default"]

    st.markdown(f"**{meta['title']}**, {meta['start']} to {meta['end']}: {n:,} variants")
    tiles = st.columns(4)
    tiles[0].metric("Beat SPY's Sharpe ratio", f"{summary['beat_spy_sharpe']:.0%}",
                    help=f"SPY's was {summary['spy']['Sharpe ratio']:.2f}.")
    tiles[1].metric("Median Sharpe ratio", f"{summary['sharpe']['median']:.2f}",
                    f"{summary['sharpe']['median'] - summary['spy']['Sharpe ratio']:+.2f} vs SPY")
    tiles[2].metric("Default's rank", f"{default['sharpe_rank']:,} of {n:,}" if default
                    else "not in grid", help="By Sharpe ratio; 1 is best.")
    tiles[3].metric("Significant after all tries", f"{summary['significant']:,}",
                    help=f"Variants whose alpha is significant at 5% once the number tried "
                         f"is allowed for. Taken one at a time, "
                         f"{summary['significant_alone']:,} would look significant.")
    settings_text = ", ".join(f"{k} = {best[k]}" for k in meta["grid"])
    st.markdown(
        f"The best variant by alpha ({settings_text}) shows {best['alpha']:+.1%} a year "
        f"with a t-statistic of {best['alpha_t']:.1f}. Tested alone, its p-value is "
        f"{sweep.format_p(best['p_alone'])}; as the best of {n:,} tries it is "
        f"**{sweep.format_p(best['adjusted_p'])}**"
        + (", so it survives." if best["adjusted_p"] < 0.05 else
           ", which luck alone would produce that often.")
        + (f" The default settings: alpha {default['alpha']:+.1%} a year, p-value "
           f"{sweep.format_p(default['p_alone'])} alone and "
           f"{sweep.format_p(default['adjusted_p'])} as one of {n:,}." if default else ""))

    markers = {"SPY": summary["spy"]["Sharpe ratio"]}
    if default:
        markers["Default"] = default["Sharpe ratio"]
    st.markdown("**Sharpe ratio across the variants**")
    st.altair_chart(charts.histogram(table["Sharpe ratio"], markers, "Sharpe ratio"),
                    width="stretch")

    if summary["effects"]:
        st.markdown("**Which settings matter**")
        st.caption("The median across every variant with each value. A setting that barely "
                   "moves the median doesn't matter much; one where a single value stands "
                   "far above its neighbours deserves suspicion.")
        effects = pd.DataFrame([{"setting": name, **row}
                                for name, rows in summary["effects"].items() for row in rows])
        st.dataframe(effects, hide_index=True, column_config={
            "setting": "Setting", "value": "Value",
            "variants": st.column_config.NumberColumn("Variants", format="%d"),
            "median_sharpe": st.column_config.NumberColumn("Median Sharpe", format="%.2f"),
            "median_cagr": st.column_config.NumberColumn("Median CAGR", format="percent"),
            "median_alpha": st.column_config.NumberColumn("Median alpha", format="percent"),
            "beat_spy_sharpe": st.column_config.NumberColumn("Beat SPY's Sharpe",
                                                             format="percent")})

    st.markdown("**Every variant**")
    order = [*meta["grid"], "CAGR", "Sharpe ratio", "Max drawdown", "Beta to SPY",
             "Turnover per year", "Trades per rebalance", "alpha", "alpha_t", "p_alone",
             "adjusted_p", "is_default"]
    order = [c for c in order if c in table.columns]
    st.dataframe(table.sort_values("alpha_t", ascending=False)[order], hide_index=True,
                 column_config=VARIANT_COLUMNS)
    st.caption(f"Sweep {meta['id']} · code {meta['code']} · {meta['seconds']:.0f} s on "
               f"{meta['workers']} workers")


def _run_label(meta: dict) -> str:
    cagr = meta["stats"]["CAGR"]["strategy"]
    return f"{meta['id']}  ·  CAGR {cagr:.1%}"


def _compare(settings, saved: list[dict]) -> None:
    by_id = {m["id"]: m for m in saved}
    chosen = st.multiselect(
        "Compare runs", list(by_id), max_selections=charts.MAX_SERIES,
        format_func=lambda rid: _run_label(by_id[rid]), key="compare",
    )
    # A run keeps its color while it stays selected, whatever else is added or removed.
    slots = st.session_state.setdefault("compare_slots", {})
    for rid in [r for r in slots if r not in chosen]:
        del slots[rid]
    for rid in chosen:
        if rid not in slots:
            slots[rid] = min(set(range(charts.MAX_SERIES)) - set(slots.values()))
    if not chosen:
        return

    curves, colors, earliest = [], {}, None
    for rid in sorted(chosen, key=slots.get):
        meta, frames = _load_run(str(settings.data_dir), rid)
        daily = frames["daily"]
        label = f"{meta['title']} {rid[:15]}"
        curves.append((1 + daily["strategy"]).cumprod().rename(label))
        colors[label] = charts.series_color(slots[rid])
        if earliest is None or daily.index[0] < earliest.index[0]:
            earliest = daily
    curves.append((1 + earliest["benchmark"]).cumprod().rename("SPY"))
    colors["SPY"] = charts.reference_color()
    wide = pd.concat(curves, axis=1)
    long = (wide.rename_axis("date").reset_index()
            .melt(id_vars="date", var_name="series", value_name="value").dropna())
    st.altair_chart(charts.lines(long, colors, "Value of $1 invested", "$.2f"), width="stretch")
    with st.expander("Table view"):
        st.dataframe(wide, column_config={
            c: st.column_config.NumberColumn(c, format="dollar") for c in wide.columns})


def backtest_tab(strategy, data: Dataset, settings) -> None:
    calendar = data.calendar
    first = calendar[min(strategy.warmup, len(calendar) - 1)]
    c1, c2, c3 = st.columns([2, 2, 1], vertical_alignment="bottom")
    start = c1.date_input("First signal", value=first.date(), min_value=calendar[0].date(),
                          max_value=calendar[-1].date(),
                          help=f"{strategy.title} needs {strategy.warmup} trading days of "
                               "history, so the earliest possible signal is the default.")
    end = c2.date_input("Last day", value=calendar[-1].date(), min_value=calendar[0].date(),
                        max_value=calendar[-1].date())
    if c3.button("Run backtest", type="primary", width="stretch"):
        try:
            with st.spinner(f"Backtesting {strategy.title}…"):
                result = backtest.run(strategy, data, start=start, end=end)
                st.session_state["run_id"] = runs.save(result, settings.data_dir, data.version)
        except ValueError as exc:
            st.error(str(exc))

    saved = runs.list_runs(settings.data_dir)
    if not saved:
        st.info("No backtests yet. Pick a strategy in the sidebar and run one.")
        st.divider()
        _sweeps(strategy, settings)
        return
    ids = [m["id"] for m in saved]
    by_id = {m["id"]: m for m in saved}
    current = st.session_state.get("run_id")
    run_id = st.selectbox("Show run", ids, index=ids.index(current) if current in ids else 0,
                          format_func=lambda rid: _run_label(by_id[rid]))
    st.session_state["run_id"] = run_id
    meta, frames = _load_run(str(settings.data_dir), run_id)
    st.divider()
    _show_run(meta, frames)
    note = _cash_note(meta, data)
    if note:
        st.caption(note)
    st.divider()
    st.subheader("Compare saved runs")
    _compare(settings, saved)
    st.divider()
    _sweeps(strategy, settings)
