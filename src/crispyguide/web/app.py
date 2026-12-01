"""Web interface. Start with `cg web`."""

from __future__ import annotations

import hmac
import os

import duckdb
import pandas as pd
import streamlit as st

from crispyguide import config, store, validate
from crispyguide.web import ask_views, portfolio_views, research_views

st.set_page_config(page_title="crispyguide", layout="wide")
settings = config.load()

# Optional password (CG_WEB_PASSWORD in .env), because the portfolio shows
# personal holdings. Plain HTTP: it keeps out the rest of the household, not a
# determined attacker on the LAN.
password = os.environ.get("CG_WEB_PASSWORD", "")
if password and not st.session_state.get("authenticated"):
    st.title("crispyguide")
    entered = st.text_input("Password", type="password")
    if entered:
        if hmac.compare_digest(entered.encode(), password.encode()):
            st.session_state["authenticated"] = True
            st.rerun()
        st.error("Wrong password.")
    st.stop()

tables = store.read_manifest(settings.lake)["tables"]
st.title("crispyguide")
if not tables:
    st.warning("The lake is empty. Run `cg sample` or `cg backfill` on the server.")
    st.stop()
if any(meta["source"] == "sample" for meta in tables.values()):
    st.info("Showing Sharadar's free sample data (AAPL and SPY only).")

con = store.connect(settings.lake, sandbox=True)
strategy = research_views.strategy_sidebar()
portfolio_tab, ask_tab, screener_tab, backtest_tab, ticker_tab, sql_tab, health_tab = st.tabs(
    ["Portfolio", "Ask", "Screener", "Backtest", "Ticker", "SQL", "Data health"]
)

try:
    data = research_views.dataset(settings.lake)
    data_error = None
except ValueError as exc:
    data, data_error = None, str(exc)

with portfolio_tab:
    if data_error:
        st.error(data_error)
    else:
        portfolio_views.portfolio_tab(settings, data, strategy)

with ask_tab:
    if data_error:
        st.error(data_error)
    else:
        ask_views.ask_tab(settings, data)

for tab, view in ((screener_tab, research_views.screener_tab),
                  (backtest_tab, research_views.backtest_tab)):
    with tab:
        if data_error:
            st.error(data_error)
        elif strategy is None:
            st.info("Fix the strategy parameters in the sidebar.")
        elif view is research_views.backtest_tab:
            view(strategy, data, settings)
        else:
            view(strategy, data)

with health_tab:
    st.subheader("Tables")
    st.dataframe(
        pd.DataFrame(
            {
                "table": name,
                "rows": meta["rows"],
                "size (MB)": round(meta["size"] / 1e6, 1),
                "source": meta["source"],
                "synced (UTC)": meta["synced_at"],
            }
            for name, meta in sorted(tables.items())
        ),
        hide_index=True,
    )
    st.subheader("Checks")
    for check in validate.run(settings.lake):
        text = f"**{check.name}**: {check.detail}"
        if check.ok:
            st.success(text)
        elif check.level == "warn":
            st.warning(text)
        else:
            st.error(text)

with ticker_tab:
    price_tables = [t for t in ("stocks", "funds") if t in tables]
    symbol = st.text_input("Ticker", value="AAPL").strip().upper()
    if symbol and price_tables:
        union = " UNION ALL ".join(
            f"SELECT date, closeadj FROM {t} WHERE ticker = $t" for t in price_tables
        )
        prices = con.execute(f"{union} ORDER BY date", {"t": symbol}).df()
        if prices.empty:
            st.warning(f"No prices for {symbol}.")
        else:
            if "tickers" in tables:
                info = con.execute(
                    "SELECT name, exchange, sector, industry, isdelisted FROM tickers "
                    "WHERE ticker = $t LIMIT 1",
                    {"t": symbol},
                ).fetchone()
                if info:
                    parts = [info[0] + (" (delisted)" if info[4] == "Y" else ""), *info[1:4]]
                    st.caption(" · ".join(p for p in parts if p))
            st.subheader("Adjusted close (USD)")
            st.line_chart(prices, x="date", y="closeadj", x_label="", y_label="")
            if "fundamentals" in tables:
                st.subheader("Quarterly fundamentals, as reported")
                st.caption("`date` is the filing date: the first day the row was public.")
                st.dataframe(
                    con.execute(
                        "SELECT date, fiscalperiod, revenue, netinc, eps, fcf, debt, equity "
                        "FROM fundamentals WHERE ticker = $t AND dimension = 'ARQ' "
                        "ORDER BY date DESC LIMIT 12",
                        {"t": symbol},
                    ).df(),
                    hide_index=True,
                )

with sql_tab:
    st.caption("Read-only. Tables: " + ", ".join(sorted(tables)))
    query = st.text_area(
        "Query",
        value=(
            "SELECT ticker, max(date) AS latest, count(*) AS days\n"
            "FROM stocks GROUP BY ticker ORDER BY ticker LIMIT 100"
        ),
        height=140,
    )
    if st.button("Run"):
        try:
            statements = duckdb.extract_statements(query)
            if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
                st.error("Only a single SELECT statement is allowed.")
            else:
                result = con.execute(statements[0]).df()
                st.caption(f"{len(result):,} rows")
                st.dataframe(result, hide_index=True)
        except duckdb.Error as exc:
            st.error(str(exc))
