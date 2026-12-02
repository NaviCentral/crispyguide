"""Web UI for the portfolio: holdings, performance and risk, trade lists, the
plan journal, watchlists, and imports."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from crispyguide.portfolio import db, importers, sync
from crispyguide.portfolio import holdings as holdings_mod
from crispyguide.portfolio.brokers import AuthorizationRequired, BrokerError
from crispyguide.portfolio import risk as risk_mod
from crispyguide.portfolio import trades as trade_lists
from crispyguide.research import backtest, track
from crispyguide.research.data import RISK_FREE, STALE_PRICE_DAYS, Dataset, to_returns
from crispyguide.research.strategies import params_dict
from crispyguide.web import charts


def _money(label: str):
    return st.column_config.NumberColumn(label, format="dollar")


def _pct(label: str):
    return st.column_config.NumberColumn(label, format="percent")


def _number(label: str, fmt: str = "%.2f"):
    return st.column_config.NumberColumn(label, format=fmt)


HOLDINGS_COLUMNS = {
    "name": st.column_config.Column("Name"),
    "sector": st.column_config.Column("Sector"),
    "quantity": _number("Shares", "%.4g"),
    "avg_cost": _money("Average cost"),
    "price": _money("Price"),
    "value": _money("Value"),
    "weight": _pct("Weight"),
    "unrealized": _money("Unrealised profit"),
    "unrealized_pct": _pct("Unrealised %"),
    "model_score": st.column_config.NumberColumn(
        "Model pctile", format="%.2f",
        help="Where the averaged tree model ranks the stock among those it scores, at the latest "
             "close: 1 is best, 0 worst. Blank for funds and for stocks outside its universe."),
}
INSIDER_COLUMNS = {
    "insider_buyers": st.column_config.NumberColumn(
        "Insider buyers", format="%d",
        help="Different insiders who bought shares on the open market in the past 6 "
             "months, from Form 4 filings. Two or more is a cluster."),
    "insider_sellers": st.column_config.NumberColumn(
        "Insider sellers", format="%d",
        help="Different insiders who sold on the open market in the past 6 months. "
             "Insiders sell for many reasons, so this says less than buying does."),
}
WARNING_COLUMNS = {
    "warnings": st.column_config.Column(
        "Warnings",
        help="What the company disclosed in the past year that has warned of trouble: a "
             "change of auditor, accounts restated, a listing notice, shares sold privately, "
             "or risk factors heavily rewritten in its annual report."),
}
HOLDINGS_COLUMNS.update(INSIDER_COLUMNS)
HOLDINGS_COLUMNS.update(WARNING_COLUMNS)
FLAG_MODEL = "xgb_avg"  # the model whose worst fifth is flagged: ml-stocks' default
FLAG_BELOW = 0.2


@st.cache_data(max_entries=4, show_spinner="Scoring stocks with the model…")
def _model_scores(_data: Dataset, key: str):
    """Each scored stock's percentile in the model's ranking at the latest close, or
    None when no model is trained."""
    from crispyguide.ml import predict

    try:
        table = predict.ranked(_data, FLAG_MODEL, [_data.calendar[-1]]).get(_data.calendar[-1])
    except ValueError:
        return None
    return None if table is None else table["score"]


def _scores(data: Dataset):
    from crispyguide.ml import predict

    try:
        trained = predict.meta(data, FLAG_MODEL)["trained_at"]
    except ValueError:
        return None
    return _model_scores(data, json.dumps([data.version, trained]))


@st.cache_data(max_entries=4, show_spinner=False)
def _insider_activity(_data: Dataset, key: str):
    """Insider buyers and sellers over 6 months for every stock that had any, at
    the latest close; None when the lake has no insider filings."""
    if _data.insider_coverage() is None:
        return None
    active = _data.insider_activity([_data.calendar[-1]]).set_index("ticker")
    return active.rename(columns={"buyers_6m": "insider_buyers",
                                  "sellers_6m": "insider_sellers"})[
        ["insider_buyers", "insider_sellers"]]


def _with_insiders(table: pd.DataFrame, data: Dataset) -> pd.DataFrame:
    """Add insider counts for the stocks in a table indexed by symbol. Funds have none."""
    active = _insider_activity(data, json.dumps(data.version))
    if active is None:
        return table
    stocks = data.describe(table.index)
    stocks = stocks.index[stocks["kind"] == "stock"]
    counts = active.reindex(stocks).fillna(0).reindex(table.index)  # no filings: none traded
    return table.join(counts)


@st.cache_data(max_entries=4, show_spinner=False)
def _warnings(_data: Dataset, key: str):
    """Each warned stock's red flags in words at the latest close (research/flags.py)."""
    from crispyguide.research import flags

    return flags.latest(_data)


def _with_warnings(table: pd.DataFrame, data: Dataset) -> pd.DataFrame:
    """Add the warnings column to a table indexed by symbol, when any are on record."""
    warned = _warnings(data, json.dumps(data.version))
    if not len(warned):
        return table
    return table.assign(warnings=warned.reindex(table.index).fillna("").to_numpy())


def _warn(table: pd.DataFrame) -> None:
    """Say which of the table's stocks carry warnings, and what to make of them."""
    if "warnings" not in table:
        return
    warned = table.loc[table["warnings"] != "", "warnings"]
    if len(warned):
        st.warning(WARNING_NOTE.format(
            names="; ".join(f"{symbol}: {text}" for symbol, text in warned.items())))


WARNING_NOTE = (
    "Disclosed in the past year: {names}. Stocks with two or more of these warnings have "
    "gone on to lag, also against stocks the model scored alike; one alone says less. "
    "It's a reason to read the filing, not a sell signal."
)


def _flag(symbols, scores) -> list[str]:
    """The symbols the model ranks in its worst fifth."""
    if scores is None:
        return []
    ranked = scores.reindex(list(symbols))
    return ranked.index[ranked <= FLAG_BELOW].tolist()


FLAG_NOTE = (
    "The model ranks {names} in its worst fifth of stocks, the group that did worst in its "
    "walk-forward test. That's a reason to look again, not a sell signal."
)


# Everything below is recomputed only when the lake or the portfolio changes.
def _key(data: Dataset, data_dir: Path, account: int) -> str:
    return json.dumps([data.version, str(data_dir), account, db.revision(data_dir)])


@st.cache_data(max_entries=20, show_spinner=False)
def _holdings(_data: Dataset, data_dir: str, account: int, key: str):
    return holdings_mod.holdings(_data, Path(data_dir), account)


@st.cache_data(max_entries=20, show_spinner="Measuring performance…")
def _performance(_data: Dataset, data_dir: str, account: int, key: str):
    return holdings_mod.performance(_data, Path(data_dir), account)


@st.cache_data(max_entries=20, show_spinner="Measuring risk…")
def _risk(_data: Dataset, _current, key: str):
    return risk_mod.risk(_data, _current)


def portfolio_tab(settings, data: Dataset, strategy) -> None:
    data_dir = settings.data_dir
    flash = st.session_state.pop("portfolio.flash", None)
    if flash:
        st.success(flash)
    accounts = db.accounts(data_dir)
    if accounts.empty:
        if sync.configured_brokers():
            st.info("No accounts yet. Sync from your broker to bring them in.")
            _broker_panel(data_dir, "first")
        else:
            st.info("No accounts yet. Create one for your Webull account, then record its "
                    "holdings under Import.")
        _new_account_form(data_dir, "first")
        return
    name = st.selectbox("Account", accounts["name"].tolist(), key="portfolio.account")
    account = int(accounts.set_index("name").loc[name, "id"])
    key = _key(data, data_dir, account)
    current = _holdings(data, str(data_dir), account, key)

    tabs = st.tabs(["Holdings", "Performance and risk", "Trade list", "Journal", "Watchlists",
                    "Import"])
    with tabs[0]:
        _holdings_view(current, _scores(data), data)
    with tabs[1]:
        _performance_and_risk(data, data_dir, account, current, key)
    with tabs[2]:
        _trade_list(data, data_dir, account, current, strategy)
    with tabs[3]:
        _journal(data_dir, account)
    with tabs[4]:
        _watchlists(data, data_dir)
    with tabs[5]:
        _import(data, data_dir, account, current)


def _empty(current) -> bool:
    return current.since is None and current.trades_applied == 0


def _new_york(stamp: str) -> str:
    return pd.Timestamp(stamp).tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M ET")


def _broker_panel(data_dir: Path, key: str) -> None:
    """Sync status and buttons for each broker with credentials in .env."""
    brokers = sync.configured_brokers()
    if not brokers:
        st.caption("To sync holdings and orders from Webull automatically, set WEBULL_APP_KEY "
                   "and WEBULL_APP_SECRET in .env on the server.")
        return
    for broker in brokers:
        label = broker.capitalize()
        status = db.broker_status(data_dir, broker)
        if status is None:
            st.caption(f"{label}: not synced yet. The server syncs every morning after the "
                       "data update.")
        elif status["ok"]:
            st.caption(f"{label}: last synced {_new_york(status['checked_at'])}. "
                       f"{status['message']}")
        else:
            st.warning(f"{label} sync failed at {_new_york(status['checked_at'])}: "
                       f"{status['message']}")
        c1, c2 = st.columns(2)
        if c1.button(f"Sync {label} now", key=f"{key}.sync.{broker}"):
            _run_sync(data_dir, broker, wait=10, message=f"Syncing {label}…")
        if status is None or not status["ok"]:
            if c2.button("Approve access and sync", key=f"{key}.approve.{broker}",
                         help="Sends an approval request to the Webull app and waits up to "
                              "two minutes for you to approve it."):
                _run_sync(data_dir, broker, wait=120, message=(
                    "Approve the request in the Webull app (Menu > Messages > OpenAPI "
                    "Notifications)…"))


def _run_sync(data_dir: Path, broker: str, wait: int, message: str) -> None:
    try:
        with st.spinner(message):
            results = sync.sync_broker(data_dir, broker, wait_seconds=wait)
    except AuthorizationRequired as exc:
        st.warning(str(exc))
        return
    except BrokerError as exc:
        st.error(str(exc))
        return
    st.session_state["portfolio.flash"] = "Synced. " + "; ".join(
        f"{r.account}: {r.positions} positions, {r.trades_added} new trades" for r in results)
    st.rerun()


def _new_account_form(data_dir: Path, key: str) -> None:
    with st.form(f"new_account.{key}", clear_on_submit=True):
        name = st.text_input("New account name", placeholder="Webull individual")
        if st.form_submit_button("Create account"):
            try:
                db.create_account(data_dir, name)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))


# ---------------------------------------------------------------- holdings


def _holdings_view(current, scores=None, data=None) -> None:
    if _empty(current):
        st.info("No holdings recorded yet. Add a snapshot or import Webull orders under Import.")
        return
    table = current.table.set_index("symbol")
    if scores is not None:
        table["model_score"] = scores.reindex(table.index)
    if data is not None:
        table = _with_warnings(_with_insiders(table, data), data)
    unrealized = table["unrealized"].sum(min_count=1)
    tiles = st.columns(4)
    tiles[0].metric("Market value", f"${current.value:,.0f}",
                    help=f"{len(table)} positions, at the latest close.")
    tiles[1].metric("Cash", "unknown" if current.cash is None else f"${current.cash:,.0f}",
                    help="From the latest snapshot, less what trades since then spent.")
    tiles[2].metric("Unrealised profit", "unknown" if pd.isna(unrealized) else f"${unrealized:,.0f}",
                    help="Positions without a recorded cost are left out.")
    tiles[3].metric("Realised since snapshot", f"${current.realized:,.0f}",
                    help="Average-cost method, after fees. Dividends are not included.")
    since = f"the snapshot of {current.since:%Y-%m-%d}" if current.since is not None else "no snapshot"
    st.caption(f"Valued at the close on {current.as_of:%Y-%m-%d}, from {since} plus "
               f"{current.trades_applied} trades after it.")
    if current.unpriced:
        st.warning(f"No price in the lake for {', '.join(current.unpriced)}. Check the symbol, "
                   "or record a new snapshot if it was renamed or delisted.")
    columns = [c for c in HOLDINGS_COLUMNS if c in table.columns]
    st.dataframe(table[columns], column_config=HOLDINGS_COLUMNS)
    flagged = _flag(table.index, scores)
    if flagged:
        st.warning(FLAG_NOTE.format(names=", ".join(flagged)))
    _warn(table)


# ---------------------------------------------------------------- performance and risk


def _performance_and_risk(data, data_dir, account, current, key) -> None:
    if _empty(current):
        st.info("Nothing to measure yet.")
        return
    perf = _performance(data, str(data_dir), account, key)
    st.markdown("**Performance of what the account held**")
    if len(perf) < 2:
        st.info("Performance starts once there are holdings on at least two closes.")
    else:
        rf = to_returns(data.fund_prices([RISK_FREE]))[RISK_FREE].reindex(perf.index).fillna(0.0)
        mine = backtest.metrics(perf["portfolio"], rf, perf["benchmark"])
        spy = backtest.metrics(perf["benchmark"], rf, perf["benchmark"])
        tiles = st.columns(4)
        for column, metric in zip(tiles, ("Total return", "Volatility", "Max drawdown")):
            column.metric(metric, f"{mine[metric]:.1%}",
                          f"{(mine[metric] - spy[metric]) * 100:+.1f} pts vs SPY",
                          delta_color="inverse" if metric == "Volatility" else "normal")
        tiles[3].metric("Beta to SPY", f"{mine['Beta to SPY']:.2f}")
        equity = (1 + perf[["portfolio", "benchmark"]]).cumprod()
        names = {"portfolio": "This account", "benchmark": "SPY"}
        long = (equity.rename(columns=names).rename_axis("date").reset_index()
                .melt(id_vars="date", var_name="series", value_name="value"))
        colors = {"This account": charts.series_color(0), "SPY": charts.reference_color()}
        st.altair_chart(charts.lines(long, colors, "Value of $1", "$.2f"), width="stretch")
        st.caption(
            f"From {perf.index[0]:%Y-%m-%d}. Each day's return is the previous close's holdings "
            "times that day's total return, dividends included, so deposits and withdrawals "
            "don't count as gains. Trades count from the close of their day."
        )
        with st.expander("Table view"):
            st.dataframe(equity.rename(columns=names), column_config={
                n: _money(n) for n in names.values()})

    st.markdown("**Risk**")
    if current.table.empty:
        st.info("No open positions, so there's no risk to measure.")
        return
    result = _risk(data, current, key)
    tiles = st.columns(4)
    tiles[0].metric("Beta to SPY", f"{result.beta:.2f}", help="From the past year of daily returns.")
    tiles[1].metric("Volatility", f"{result.volatility:.1%}",
                    help="Expected annual volatility of today's holdings, from the past year's "
                         "daily returns and correlations.")
    tiles[2].metric("Largest five positions", f"{result.largest_five:.0%}")
    tiles[3].metric("Sectors", f"{len(result.sectors)}")
    if result.coverage < 0.999:
        st.caption(f"Beta and volatility cover {result.coverage:.0%} of the portfolio; the rest "
                   "has less than six months of prices.")
    left, right = st.columns(2)
    with left:
        st.markdown("Sector weights")
        st.dataframe(
            result.sectors.rename("weight").to_frame(),
            column_config={"weight": st.column_config.ProgressColumn(
                "Weight", format="percent", min_value=0.0, max_value=1.0)},
        )
    with right:
        st.markdown("Factor tilts of the stocks held")
        if result.tilts.empty:
            st.caption("No held stocks are in the stock-factors universe.")
        else:
            st.dataframe(
                result.tilts.rename("percentile").to_frame(),
                column_config={"percentile": st.column_config.ProgressColumn(
                    "Average percentile", format="%.2f", min_value=0.0, max_value=1.0)},
            )
            st.caption(
                "Where the stocks you hold rank among all eligible US stocks, weighted by "
                f"position size; 0.5 is average. Covers {result.factor_coverage:.0%} of the "
                "stock holdings."
            )
    if result.bets:
        b = result.bets
        text = (f"**Separate bets.** With the market's part of their moves taken out, these "
                f"{b['holdings']} holdings have behaved like about **{b['bets']:.1f}** "
                "separate bets over the past year.")
        for names, weight in zip(b["together"][:3], b["weight_together"]):
            text += (f" {', '.join(names[:8])}{' and others' if len(names) > 8 else ''} move "
                     f"together ({weight:.0%} of the holdings).")
        st.markdown(text)
        st.caption("Twenty stocks that all move together are one bet; twenty unrelated ones "
                   "are close to twenty. Holdings are joined when their moves apart from the "
                   "market correlate above 0.5.")
    if len(result.pairs):
        st.markdown("Most correlated holdings (past year of daily returns)")
        st.dataframe(result.pairs, hide_index=True, column_config={
            "a": "Holding", "b": "Holding", "correlation": _number("Correlation")})
    if not result.factors.empty:
        with st.expander("Factor percentiles by holding"):
            st.dataframe(result.factors, column_config={
                "name": "Name", "weight": _pct("Weight"),
                "momentum_rank": _number("Momentum"), "value_rank": _number("Value"),
                "quality_rank": _number("Quality"), "score": _number("Score"),
                "rank": _number("Rank", "%d"),
            })


# ---------------------------------------------------------------- trade list


REBALANCE_NOTE_DAYS = 10  # how long into a month the rebalance note shows


def _rebalance_due(data, data_dir, account, today=None) -> pd.Timestamp | None:
    """Last month's final close, while no plan has been saved from it or later."""
    if today is None:
        today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    closed = track.month_closed(data.calendar, today)
    if closed is None or (today - closed).days > REBALANCE_NOTE_DAYS:
        return None
    plans = db.plans(data_dir, account)
    if len(plans) and (pd.to_datetime(plans["signal_date"]) >= closed).any():
        return None
    return closed


def _trade_list(data, data_dir, account, current, strategy) -> None:
    due = _rebalance_due(data, data_dir, account)
    if due is not None:
        st.info(f"Rebalance due: {due:%B}'s last close ({due:%Y-%m-%d}) is in. The backtests "
                "and the Track record trade month-end picks at the next close. Build the list "
                "below and save it as a plan; that clears this note.")
    if strategy is None:
        st.info("Fix the strategy parameters in the sidebar.")
        return
    st.caption(
        f"Orders that move this account to **{strategy.title}**, the strategy chosen in the "
        "sidebar, at the latest close. Holdings the strategy can't hold are left alone."
    )
    c1, c2, c3 = st.columns([2, 2, 1], vertical_alignment="bottom")
    in_account = max(current.cash or 0.0, 0.0)
    cash = c1.number_input("Cash to invest as well ($)", min_value=0.0,
                           value=float(round(in_account, 2)), step=500.0,
                           key=f"trade_list.cash.{account}",
                           help="Starts at the account's cash from the latest snapshot.")
    min_order = c2.number_input(
        "Skip resizing orders under ($)", min_value=0.0, value=100.0, step=50.0,
        key=f"trade_list.min_order.{account}",
        help="Small top-ups or trims of positions that stay open. New positions and full "
             "exits are always listed.",
    )
    state_key = f"trade_list.{account}"
    if c3.button("Build trade list", type="primary", width="stretch"):
        try:
            st.session_state[state_key] = trade_lists.trade_list(
                strategy, data, current, cash, min_order)
        except ValueError as exc:
            st.session_state.pop(state_key, None)
            st.error(str(exc))
    tl = st.session_state.get(state_key)
    if tl is None:
        return
    if tl.strategy != strategy.name or tl.params != params_dict(strategy):
        st.warning("This list was built with other strategy settings. Build it again.")

    tiles = st.columns(4)
    tiles[0].metric("Capital", f"${tl.capital:,.0f}", help="Managed holdings plus cash added.")
    tiles[1].metric("Orders", f"{len(tl.orders)}")
    tiles[2].metric("Estimated cost", f"${tl.estimated_cost:,.2f}",
                    help=f"{strategy.params.cost_bps:g} bps of the amount traded.")
    tiles[3].metric("Cash left", f"${tl.cash_after:,.0f}")
    st.caption(f"Priced at the close on {tl.signal_date:%Y-%m-%d}. Sells are listed first.")
    st.dataframe(tl.orders.set_index("symbol"), column_config={
        "name": "Name", "side": "Side", "quantity": _number("Shares", "%.4g"),
        "price": _money("Price"), "value": _money("Value"), "current": _number("Now", "%.4g"),
        "target": _number("Target", "%.4g"), "target_weight": _pct("Target weight"),
    })
    if len(tl.unmanaged):
        st.caption("Left alone, outside this strategy: " + ", ".join(tl.unmanaged["symbol"]))
    note = st.text_input("Note for the journal (optional)", key=f"trade_list.note.{account}")
    if st.button("Save as plan"):
        plan = db.save_plan(data_dir, account, tl.strategy, tl.params, tl.signal_date,
                            tl.capital, tl.orders, note or None)
        st.success(f"Saved as plan {plan}. Once you've imported the trades, the Journal "
                   "compares them with it.")


# ---------------------------------------------------------------- journal


def _journal(data_dir, account) -> None:
    plans = db.plans(data_dir, account)
    if plans.empty:
        st.info("No plans yet. Build a trade list and save it as a plan.")
        return
    labels = [
        f"{trade_lists.market_day(p.created_at):%Y-%m-%d} · {p.strategy} · ${p.capital:,.0f}"
        for p in plans.itertuples()
    ]
    index = st.selectbox("Plan", range(len(plans)), format_func=labels.__getitem__,
                         key=f"journal.plan.{account}")
    plan = plans.iloc[index]
    newer = plans.iloc[index - 1]["created_at"] if index > 0 else None
    review = trade_lists.review(data_dir, account, plan, newer)
    counts = review["status"].value_counts()
    tiles = st.columns(4)
    for column, status in zip(tiles, ("done", "partly done", "not done", "not in plan")):
        column.metric(status.capitalize(), f"{counts.get(status, 0)}")
    st.dataframe(review.set_index("symbol"), column_config={
        "side": "Side", "planned": _number("Planned", "%.4g"), "traded": _number("Traded", "%.4g"),
        "plan_price": _money("Plan price"), "avg_price": _money("Average fill"),
        "slippage": _pct("Slippage"), "status": "Status",
    })
    st.caption(
        f"Trades from the day the plan was saved until the next plan, or "
        f"{trade_lists.REVIEW_WINDOW_DAYS} days. Slippage is the average fill against the "
        "close the plan was priced at; positive means it cost money."
    )
    note = st.text_area("Notes", value=plan["note"] or "", key=f"journal.note.{plan['id']}")
    if st.button("Save notes", key=f"journal.save.{plan['id']}"):
        db.set_plan_note(data_dir, int(plan["id"]), note)
        st.success("Saved.")


# ---------------------------------------------------------------- watchlists


def _watchlist_table(data: Dataset, symbols: list[str]) -> pd.DataFrame:
    info = data.describe(symbols)
    prices = data.prices(symbols, "closeadj").ffill(limit=STALE_PRICE_DAYS)
    close = data.prices(symbols, "close").ffill(limit=STALE_PRICE_DAYS).iloc[-1]
    table = pd.DataFrame(index=pd.Index(symbols, name="symbol"))
    table["name"] = info["name"]
    table["sector"] = info["sector"].where(info["kind"] == "stock", "Funds")
    table["price"] = close
    for label, days in (("1m", 21), ("3m", 63), ("12m", 252)):
        if len(prices) > days:
            table[f"return_{label}"] = prices.iloc[-1] / prices.iloc[-1 - days] - 1
    return table


def _watchlists(data, data_dir) -> None:
    lists = db.watchlists(data_dir)
    with st.form("new_watchlist", clear_on_submit=True):
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        name = c1.text_input("New watchlist", placeholder="Ideas")
        if c2.form_submit_button("Create"):
            try:
                db.create_watchlist(data_dir, name)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    if lists.empty:
        return
    chosen = st.selectbox("Watchlist", lists["name"].tolist(), key="watchlist.current")
    watchlist = int(lists.set_index("name").loc[chosen, "id"])
    with st.form(f"watchlist.add.{watchlist}", clear_on_submit=True):
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        text = c1.text_input("Add symbols", placeholder="AAPL, MSFT, XLE")
        if c2.form_submit_button("Add"):
            db.add_to_watchlist(data_dir, watchlist, re.split(r"[\s,;]+", text.upper()))
            st.rerun()
    symbols = db.watchlist_symbols(data_dir, watchlist)
    if not symbols:
        st.caption("This watchlist is empty.")
        return
    table = _watchlist_table(data, symbols)
    scores = _scores(data)
    if scores is not None:
        table["model_score"] = scores.reindex(table.index)
    table = _with_warnings(_with_insiders(table, data), data)
    st.dataframe(table, column_config={
        "name": "Name", "sector": "Sector", "price": _money("Price"),
        "return_1m": _pct("1 month"), "return_3m": _pct("3 months"), "return_12m": _pct("12 months"),
        "model_score": HOLDINGS_COLUMNS["model_score"], **INSIDER_COLUMNS, **WARNING_COLUMNS,
    })
    st.caption("Returns include dividends.")
    flagged = _flag(table.index, scores)
    if flagged:
        st.warning(FLAG_NOTE.format(names=", ".join(flagged)))
    _warn(table)
    unknown = table.index[table["price"].isna()].tolist()
    if unknown:
        st.caption(f"No prices for {', '.join(unknown)}.")
    remove = st.multiselect("Remove", symbols, key=f"watchlist.remove.{watchlist}")
    if remove and st.button("Remove selected"):
        db.remove_from_watchlist(data_dir, watchlist, remove)
        st.rerun()


# ---------------------------------------------------------------- import


def _import(data, data_dir, account, current) -> None:
    st.markdown("**Broker sync**")
    _broker_panel(data_dir, "import")
    st.divider()

    linked = account in set(db.broker_links(data_dir)["account_id"])
    st.markdown("**Webull orders export**")
    if linked:
        st.caption("This account syncs from Webull's API, so CSV imports are turned off: "
                   "the same orders would be counted twice.")
        upload = None
    else:
        st.caption(
            "In Webull, open Account, then Orders, and export. Webull emails the file "
            "(Webull_Orders_Records.csv). Filled stock and ETF orders are imported; options, "
            "crypto and cancelled orders are skipped, and orders already imported are "
            "recognised."
        )
        upload = st.file_uploader("Orders CSV", type=["csv"], key=f"import.orders.{account}")
    if upload is not None:
        try:
            parsed, skipped = importers.parse_webull_orders(upload.getvalue())
        except importers.FormatError as exc:
            st.error(str(exc))
        else:
            notes = [f"{n} {reason}" for reason, n in skipped.items()]
            st.caption(f"{len(parsed)} filled orders read"
                       + (f"; skipped {', '.join(notes)}." if notes else "."))
            st.dataframe(parsed.drop(columns="source_key"), hide_index=True, column_config={
                "executed_at": st.column_config.DatetimeColumn("Filled"), "symbol": "Symbol",
                "side": "Side", "quantity": _number("Shares", "%.4g"), "price": _money("Price"),
                "fees": _money("Fees"),
            })
            if st.button(f"Import {len(parsed)} trades", disabled=parsed.empty, type="primary"):
                added, existing = db.add_trades(data_dir, account, parsed, "webull")
                st.success(f"{added} trades added, {existing} were already imported.")

    st.divider()
    st.markdown("**Holdings snapshot**")
    st.caption(
        "What the account held at the close of a date. Holdings are the latest snapshot plus "
        "the trades imported after it, so record one when you start and whenever something "
        "drifts (transfers, corporate actions, trades older than the export). The table starts "
        "from the current holdings; edit it, or load a CSV with symbol, quantity and cost columns."
    )
    as_of = st.date_input("As of the close on", value=data.calendar[-1].date(),
                          max_value=data.calendar[-1].date(), key=f"snapshot.as_of.{account}")
    upload = st.file_uploader("Holdings CSV (optional)", type=["csv"],
                              key=f"import.holdings.{account}")
    base = current.table[["symbol", "quantity", "avg_cost"]].rename(
        columns={"avg_cost": "cost_basis"})
    if upload is not None:
        try:
            base = importers.parse_holdings(upload.getvalue())
        except importers.FormatError as exc:
            st.error(str(exc))
    edited = st.data_editor(
        base.reset_index(drop=True), num_rows="dynamic", hide_index=True,
        key=f"snapshot.editor.{account}.{upload.name if upload else 'current'}",
        column_config={
            "symbol": st.column_config.TextColumn("Symbol", required=True),
            "quantity": st.column_config.NumberColumn("Shares", required=True, format="%.4g"),
            "cost_basis": st.column_config.NumberColumn("Average cost per share", format="dollar"),
        },
    )
    if st.button("Save snapshot"):
        try:
            rows = edited.dropna(subset=["symbol", "quantity"])
            db.save_snapshot(data_dir, account, as_of, rows)
            st.success(f"Saved {len(rows)} positions as of {as_of:%Y-%m-%d}.")
        except ValueError as exc:
            st.error(str(exc))

    st.divider()
    st.markdown("**Accounts**")
    snaps = db.snapshots(data_dir, account)
    if len(snaps):
        st.caption("Snapshots for this account: " + ", ".join(
            f"{s.as_of} ({s.positions} positions)" for s in snaps.itertuples()))
    _new_account_form(data_dir, "more")
