"""The Ticker tab: one symbol's price history and its recent quarterly results.

Every number is in US dollars, with its unit in the column name and thousands
separated by commas. Companies that report in another currency are converted at
Sharadar's rate for each quarter (the fxusd column), as Sharadar's own USD
columns are.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from crispyguide.web import charts

QUARTERS = """
SELECT date AS filed, fiscalperiod,
       revenue / nullif(fxusd, 0) AS revenue,
       netinc / nullif(fxusd, 0) AS netinc,
       eps / nullif(fxusd, 0) AS eps,
       fcf / nullif(fxusd, 0) AS fcf,
       debt / nullif(fxusd, 0) AS debt,
       equity / nullif(fxusd, 0) AS equity,
       fxusd
FROM fundamentals WHERE ticker = $t AND dimension = 'ARQ'
ORDER BY date DESC LIMIT 12
"""
AMOUNTS = {"revenue": "Revenue", "netinc": "Net income", "fcf": "Free cash flow",
           "debt": "Debt", "equity": "Equity"}


def quarters_table(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict, str]:
    """Amounts scaled to millions, or thousands for a small company (as filings do),
    with column settings that name the unit and separate thousands."""
    biggest = frame[list(AMOUNTS)].abs().max().max()
    scale, unit = (1e6, "USD M") if pd.notna(biggest) and biggest >= 1e9 else (1e3, "USD K")
    frame = frame.copy()
    frame[list(AMOUNTS)] = frame[list(AMOUNTS)] / scale
    config = {
        "filed": st.column_config.DateColumn("Filed"),
        "fiscalperiod": st.column_config.TextColumn("Fiscal period"),
        **{column: st.column_config.NumberColumn(f"{label} ({unit})", format="%,.0f")
           for column, label in AMOUNTS.items()},
        "eps": st.column_config.NumberColumn("EPS (USD)", format="%,.2f"),
        "fxusd": None,  # hidden; only says whether anything was converted
    }
    return frame, config, unit


def ticker_tab(con, tables) -> None:
    price_tables = [t for t in ("stocks", "funds") if t in tables]
    symbol = st.text_input("Ticker", value="AAPL").strip().upper()
    if not symbol or not price_tables:
        return
    union = " UNION ALL ".join(
        f"SELECT date, closeadj AS value FROM {t} WHERE ticker = $t" for t in price_tables)
    prices = con.execute(f"{union} ORDER BY date", {"t": symbol}).df()
    if prices.empty:
        st.warning(f"No prices for {symbol}.")
        return
    if "tickers" in tables:
        info = con.execute(
            "SELECT name, exchange, sector, industry, isdelisted FROM tickers "
            "WHERE ticker = $t LIMIT 1", {"t": symbol}).fetchone()
        if info:
            parts = [info[0] + (" (delisted)" if info[4] == "Y" else ""), *info[1:4]]
            st.caption(" · ".join(p for p in parts if p))

    st.subheader("Price (USD)")
    st.caption("Adjusted for splits and dividends, so older prices differ from what they "
               "traded at.")
    prices["series"] = symbol
    st.altair_chart(charts.lines(prices, {symbol: charts.series_color(0)}, None, "$,.2~f",
                                 tooltip_format="$,.2f"), width="stretch")

    if "fundamentals" not in tables:
        return
    quarters = con.execute(QUARTERS, {"t": symbol}).df()
    if quarters.empty:
        return
    st.subheader("Quarterly results, as reported")
    frame, config, unit = quarters_table(quarters)
    st.dataframe(frame, hide_index=True, column_config=config)
    scale = "millions" if unit.endswith("M") else "thousands"
    notes = [f"{unit} is {scale} of US dollars. Filed is the filing date: the first day the "
             "numbers were public."]
    if (quarters["fxusd"].dropna() != 1).any():
        notes.append("Reported in another currency and converted to USD at Sharadar's rate "
                     "for each quarter. EPS is per ordinary share, which for an ADR may not "
                     "be one ADR.")
    st.caption(" ".join(notes))
