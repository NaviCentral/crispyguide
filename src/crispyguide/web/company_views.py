"""The Company tab: one company, all of it (crispyguide/company.py).

Who it is, how the stock has done against SPY, ten years of results each as first
reported, its valuation against its own history and against every stock today,
and its recent quarterly results. A fund gets its identity and its prices.

Every number is in US dollars, with its unit in the column name and thousands
separated by commas. Companies that report in another currency are converted at
Sharadar's rate for each period (the fxusd column), as Sharadar's own USD
columns are.
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from crispyguide import company
from crispyguide.research.data import BENCHMARK, Dataset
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
YEAR_AMOUNTS = {"revenue": "Revenue", "fcf": "Free cash flow", "net_debt": "Net debt"}
PERIODS = {"1 year": 252, "5 years": 1260, "10 years": 2520, "All": None}
MARGINS = {"gross_margin": "Gross", "operating_margin": "Operating",
           "fcf_margin": "Free cash flow"}


def _scale(values: pd.DataFrame) -> tuple[float, str]:
    """Millions, or thousands for a small company, as filings do."""
    biggest = values.abs().max().max()
    return (1e6, "USD M") if pd.notna(biggest) and biggest >= 1e9 else (1e3, "USD K")


def quarters_table(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict, str]:
    """Amounts scaled to millions, or thousands for a small company (as filings do),
    with column settings that name the unit and separate thousands."""
    scale, unit = _scale(frame[list(AMOUNTS)])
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


def years_table(years: pd.DataFrame) -> tuple[pd.DataFrame, dict, str]:
    """The ten years of results for display: amounts scaled like the quarterly table,
    shares as a change, and the columns named."""
    scale, unit = _scale(years[list(YEAR_AMOUNTS)])
    frame = years.copy()
    frame[list(YEAR_AMOUNTS)] = frame[list(YEAR_AMOUNTS)] / scale

    def pct(label, help=None):
        return st.column_config.NumberColumn(label, format="percent", help=help)

    config = {
        "period": st.column_config.DateColumn("Year to", format="YYYY-MM"),
        "filed": st.column_config.DateColumn("Filed"),
        **{column: st.column_config.NumberColumn(f"{label} ({unit})", format="%,.0f")
           for column, label in YEAR_AMOUNTS.items()},
        "revenue_growth": pct("Growth", "Revenue against the year before."),
        "gross_margin": pct("Gross margin"),
        "operating_margin": pct("Operating margin"),
        "net_margin": pct("Net margin", "Net income to common shareholders, of revenue."),
        "fcf_margin": pct("FCF margin", "Free cash flow, of revenue."),
        "roic": pct("ROIC", "Return on invested capital, as Sharadar works it out; left out "
                    "where invested capital is at or below zero."),
        "eps": st.column_config.NumberColumn("EPS (USD)", format="%,.2f",
                                             help="Diluted earnings per share."),
        "dps": st.column_config.NumberColumn("Dividend (USD)", format="%,.2f",
                                             help="Dividends a share."),
        "share_change": pct("Shares", "Change in the diluted share count on the year "
                                      "before: below zero is buybacks, above is dilution."),
        "shares": None, "converted": None, "listed": None,
    }
    order = ["period", "filed", "revenue", "revenue_growth", "gross_margin",
             "operating_margin", "net_margin", "fcf", "fcf_margin", "roic", "net_debt", "eps",
             "dps", "share_change"]
    return frame[order + ["shares", "converted", "listed"]], config, unit


@st.cache_data(max_entries=20, show_spinner=False)
def _profile(_data: Dataset, ticker: str, key: str) -> dict:
    """Everything the page shows of one symbol, read once per symbol and data version."""
    who = company.identity(_data, ticker)
    if who is None:
        return {"who": None}
    history, summary = company.valuation(_data, ticker)
    return {"who": who, "perf": company.performance(_data, ticker),
            "worth": company.market_value(_data, ticker),
            "years": company.annual(_data, ticker), "history": history, "summary": summary}


def company_tab(settings, con, tables, data: Dataset | None) -> None:
    symbol = st.text_input("Ticker", value="AAPL").strip().upper()
    if not symbol:
        return
    if data is None:  # the lake can't be read as a whole: prices and quarters only
        _price_only(con, tables, symbol)
        _quarters(con, tables, symbol)
        return
    found = _profile(data, symbol, json.dumps(data.version))
    who = found["who"]
    if who is None:
        st.warning(f"No {symbol} in the lake.")
        return
    _header(who, found)
    _prices(data, symbol, found["perf"])
    if who["kind"] == "stock":
        _results(found["years"])
        _valuation(found["history"], found["summary"])
        _assumes(data, symbol)
        _peers(data, settings.data_dir, symbol)
        _signals(data, settings.data_dir, symbol)
        _reports(settings.data_dir, symbol)
        _connections(data, settings.data_dir, symbol)
        _quarters(con, tables, symbol)


def _peer_sources(data: Dataset, data_dir) -> tuple:
    """Who reads alike, who sells to whom and what moves with what, as the Connections
    tab holds them (None for any not worked out here), and a key that changes with
    any of them."""
    from crispyguide.filings import customers, kinship
    from crispyguide.observatory import links, measures
    from crispyguide.web import connections_views as cv

    def stamp(file) -> str:
        return str(file.stat().st_mtime) if file.exists() else "0"

    kin_file = kinship.folder(data_dir) / "kinship.json"
    cust_file = customers.links_folder(data_dir) / "customers.json"
    try:
        kin = cv._kinship(str(data_dir), stamp(kin_file))
    except ValueError:
        kin = None
    try:
        cust = cv._customers(str(data_dir), stamp(cust_file))
    except ValueError:
        cust = None
    moves = None
    links_key = json.dumps(measures.stamp(data), sort_keys=True)
    if links.ready(data, data_dir):
        moves = cv._links(data, str(data_dir), links_key)
    key = json.dumps([data.version, stamp(kin_file), stamp(cust_file),
                      links_key if moves is not None else None], sort_keys=True)
    return kin, cust, moves, key


@st.cache_data(max_entries=40, show_spinner=False)
def _among(_data: Dataset, ticker: str, key: str, _kin, _cust, _moves) -> dict:
    return company.among_peers(_data, ticker, _kin, _cust, _moves)


def _peers(data: Dataset, data_dir, symbol: str) -> None:
    st.subheader("Against its peers")
    kin, cust, moves, key = _peer_sources(data, data_dir)
    found = _among(data, symbol, key, kin, cust, moves)
    for line in company.describe_peers(found):
        st.markdown(_plain(line))
    if len(found["peers"]):
        me = {**found["me"].to_dict(), "ticker": symbol, "why": "this company"}
        middle = {**found["median"].to_dict(), "ticker": "", "name": "Median of its peers",
                  "why": f"of {len(found['peers'])}"}
        _peer_table(pd.concat([pd.DataFrame([me, middle]), found["peers"]], ignore_index=True),
                    "peers")
    if len(found["chain"]):
        st.markdown("**Its customers, suppliers and the companies its reports name**")
        _peer_table(found["chain"], "chain")
    st.caption(
        "Peers are the companies whose annual reports describe a business most like its own "
        "(\"reads alike\", 0 to 1), and the stocks whose weekly moves, the market's part "
        f"taken out, have gone with its own (\"moves alike\", a correlation of "
        f"{company.MOVES_ALIKE} or more); not a sector code. Customers and suppliers are "
        "from the shares of revenue reports give; a company named "
        f"{company.NAMED_TIMES} or more times may be a rival, a partner or a buyer. "
        "Revenue and margins are the past four quarters as first reported, in dollars; the "
        "ratios are at the latest close, any below zero left out.")


def _peer_table(frame: pd.DataFrame, key: str) -> None:
    shown = frame.assign(marketcap=frame["marketcap"] / 1e9, revenue=frame["revenue"] / 1e9)

    def percent(label: str, help: str | None = None):
        return st.column_config.NumberColumn(label, format="percent", help=help)

    def ratio(label: str):
        return st.column_config.NumberColumn(label, format="%.1f")

    st.dataframe(shown, hide_index=True, key=f"company.{key}", column_order=[
        "ticker", "name", "why", "marketcap", "revenue", "revenue_growth", "gross_margin",
        "operating_margin", "net_margin", "roic", "pe", "evebitda", "ps", "return_1y"],
        column_config={
            "ticker": "Ticker", "name": "Company", "why": st.column_config.Column(
                "Why", width="medium"),
            "marketcap": st.column_config.NumberColumn("Market value ($bn)", format="%.1f"),
            "revenue": st.column_config.NumberColumn("Revenue ($bn)", format="%.2f",
                                                     help="The past four quarters."),
            "revenue_growth": percent("Growth"), "gross_margin": percent("Gross margin"),
            "operating_margin": percent("Operating margin"), "net_margin": percent("Net margin"),
            "roic": percent("ROIC", "Return on invested capital; left out where invested "
                            "capital is at or below zero."),
            "pe": ratio("P/E"), "evebitda": ratio("EV/EBITDA"),
            "ps": ratio("P/S"), "return_1y": percent("1 year")})


@st.cache_data(max_entries=40, show_spinner=False)
def _signal_table(_panel, ticker: str, key: str) -> pd.DataFrame | None:
    return company.signals(_panel, ticker)


@st.cache_data(max_entries=40, show_spinner=False)
def _reports_found(data_dir: str, ticker: str, key: str, themes_key: str) -> dict | None:
    from crispyguide.web import reports_views

    try:
        held = reports_views._themes(data_dir, themes_key)
    except ValueError:  # indexed, but not yet sorted into themes
        held = None
    return company.reports(data_dir, ticker, themes=held)


def _reports(data_dir, symbol: str) -> None:
    from crispyguide.filings import embed, quarterly, trends

    st.subheader("What its reports newly say")
    held = trends.meta(data_dir)
    if held is None:
        st.caption("The annual reports aren't indexed here: they are on the server.")
        return
    themes_key = json.dumps(held["stamp"], sort_keys=True)  # as the Reports tab keys them
    built = [trends.folder(data_dir) / "themes" / "themes.json",
             quarterly.local(data_dir) / "themes.json", quarterly.local(data_dir) / "judged.json"]
    key = themes_key + "".join(str(f.stat().st_mtime) if f.exists() else "-" for f in built)
    found = _reports_found(str(data_dir), symbol, key, themes_key)
    for line in company.describe_reports(found):
        st.markdown(_plain(line))
    if found is None or found["annual"] is None:
        return
    new = found["new"]
    if len(new):
        st.markdown(f"**The least like anything before**, of the annual report filed "
                    f"{found['annual']['filed']:%Y-%m-%d}")
        for r in new.head(company.PASSAGES).itertuples():
            _passage(r)
        if len(new) > company.PASSAGES:
            with st.expander(f"The other {len(new) - company.PASSAGES} newly said"):
                for r in new.iloc[company.PASSAGES:].itertuples():
                    st.markdown(f"*{r.label or 'No theme'}* (closest {r.closest:.2f})")
                    st.markdown(_quoted(r.text))
    added = found["quarterly"]
    if added is not None and len(added):
        st.markdown("**Added by its quarterly reports**, newest first")
        for r in added.head(company.PASSAGES).itertuples():
            _passage(r, when=r.filed)
        if len(added) > company.PASSAGES:
            st.caption(f"And {len(added) - company.PASSAGES} more.")
    st.caption(
        f"A passage is newly said when nothing in the report before comes within "
        f"{embed.CLOSE} of it in meaning (1 is the same thing said); \"closest\" is how near "
        "the nearest came. Its theme is the group the Reports tab sorted it into.")


def _passage(r, when=None) -> None:
    title = (f"{when:%Y-%m-%d} · " if when is not None else "") + (
        f"{r.label or 'No theme'} · closest {r.closest:.2f} · {r.words} words")
    with st.expander(title):
        st.markdown(_quoted(r.text))


def _quoted(text: str) -> str:
    """A passage as a quotation, on one line, its dollar signs and the like kept as
    they are rather than read as Markdown (two dollar signs would make a formula)."""
    flat = " ".join(str(text).split())
    for ch in "\\`*_[]<>$#|~":
        flat = flat.replace(ch, "\\" + ch)
    return "> " + flat


def _said(exc: Exception) -> str:
    """Why a part can't be shown, as a sentence."""
    text = str(exc)
    return text[:1].upper() + text[1:] + ("" if text.endswith(".") else ".")


def _plain(line: str) -> str:
    """A sentence with dollar amounts in it, shown as written: two dollar signs in one
    line of Markdown would make what lies between them a formula."""
    return line.replace("$", "\\$")


def _signals(data: Dataset, data_dir, symbol: str) -> None:
    from crispyguide.observatory import measures
    from crispyguide.web import observatory_views

    st.subheader("What the signals say")
    if measures.ready(data, data_dir) is None:
        # Never built from this page: every tab renders on each visit, and building takes
        # a minute or two. The scheduler builds it each morning, the Study tab on first use.
        st.caption("Today's measures aren't prepared yet: the scheduler prepares them each "
                   "morning, and the Study tab when it is first opened.")
        return
    key = json.dumps(measures.stamp(data), sort_keys=True)
    panel = observatory_views._panel(data, str(data_dir), key)
    table = _signal_table(panel, symbol, key)
    for line in company.describe_signals(table):
        st.markdown(_plain(line))
    if table is None:
        return
    shown = table.assign(now=table["value"].map(company._figure),
                         then=table["value_before"].map(company._figure))
    shown.attrs = {}  # its dates are in the headings; Streamlit can't carry them
    day, before = table.attrs["date"], table.attrs["before"]
    st.dataframe(shown, hide_index=True, height=420, column_order=[
        "section", "what", "measure", "now", "rank", "then", "rank_before"], column_config={
        "section": "Group",
        "what": st.column_config.Column("Measure", width="large"),
        "measure": st.column_config.Column("Name", help="Its name in a Study condition."),
        "now": st.column_config.Column(f"{day:%Y-%m-%d}", help="Its value, in its own units."),
        "rank": st.column_config.ProgressColumn(
            "Higher than", min_value=0.0, max_value=1.0, format="percent",
            help=f"The share of the {table.attrs['stocks']:,} stocks the models rank with a "
                 "lower value."),
        "then": st.column_config.Column(f"{before:%Y-%m-%d}" if before is not None
                                        else "A year before"),
        "rank_before": st.column_config.ProgressColumn(
            "Higher than then", min_value=0.0, max_value=1.0, format="percent"),
    })
    st.caption("The measures the Study tab can use, as known at the close. Higher isn't "
               "better or worse in itself: what each has gone with is for the Study tab "
               "to find. A missing value is one the lake doesn't have for this stock.")


def _connections(data: Dataset, data_dir, symbol: str) -> None:
    """What the Connections tab knows of this one company, from what is already worked
    out: nothing is built from this page."""
    from crispyguide.filings import customers, kinship
    from crispyguide.observatory import links, measures
    from crispyguide.web import connections_views as cv

    st.subheader("Whom it is connected to")
    moves, words, selling = st.tabs(["Moves with", "Reads like", "Customers"])
    with moves:
        if not links.ready(data, data_dir):
            st.caption("What moves with what isn't worked out from today's data yet: the "
                       "scheduler does it each morning, the Connections tab when asked.")
        else:
            held = cv._links(data, str(data_dir), json.dumps(measures.stamp(data),
                                                             sort_keys=True))
            try:
                lines, near = links.describe(held, symbol), links.peers(held, symbol)
            except ValueError as exc:  # not among the stocks ranked
                st.caption(_said(exc))
            else:
                for line in lines:
                    st.markdown(_plain(line))
                st.dataframe(near, hide_index=True, column_config={
                    "ticker": "Ticker", "name": "Company", "sector": "Sector",
                    "industry": "Industry", "correlation": st.column_config.NumberColumn(
                        "Correlation", format="%.2f",
                        help="Of its weekly moves with this stock's, the market's part "
                             "taken out of both.")})
    with words:
        built = kinship.folder(data_dir) / "kinship.json"
        try:
            held = cv._kinship(str(data_dir), str(built.stat().st_mtime if built.exists()
                                                  else 0))
            lines, found = kinship.describe(held, symbol), kinship.one(held, symbol)
        except ValueError as exc:
            st.caption(_said(exc))
        else:
            for line in lines:
                st.markdown(_plain(line))
            st.dataframe(found["peers"].head(10), hide_index=True, column_config={
                "peer": "Ticker", "name": "Company", "sector": "Sector",
                "alike": st.column_config.NumberColumn(
                    "Alike", format="%.2f", help="How alike the two annual reports' "
                                                 "descriptions of the business read, 0 to 1.")})
    with selling:
        built = customers.links_folder(data_dir) / "customers.json"
        try:
            held = cv._customers(str(data_dir), str(built.stat().st_mtime if built.exists()
                                                    else 0))
        except ValueError as exc:
            st.caption(_said(exc))
        else:
            names = cv._names(data, json.dumps(data.version, sort_keys=True))
            for line in customers.describe(held, symbol, names):
                st.markdown(_plain(line))
    st.caption("More in the Connections tab: what each sector moves like, what responds to "
               "oil, rates and the dollar, and who is named most.")


def _header(who: dict, found: dict) -> None:
    st.subheader(f"{who['name']} ({who['ticker']})")
    facts = [who[k] for k in ("sector", "industry", "exchange", "location") if who[k]]
    if who["listed"] is not None:
        facts.append(f"priced since {who['listed']:%Y}")
    if who["delisted"]:
        facts.append(f"delisted, last priced {who['last_price']:%Y-%m-%d}"
                     if who["last_price"] is not None else "delisted")
    links = [f"[{label}]({url})" for label, url in (("Website", who["website"]),
                                                     ("SEC filings", who["filings"])) if url]
    st.caption(" · ".join(facts + links))
    perf, worth, years = found["perf"], found["worth"], found["years"]
    if perf is None:
        return
    tiles = st.columns(5)
    tiles[0].metric(f"Close, {perf['date']:%Y-%m-%d}", f"${perf['close']:,.2f}",
                    help=f"The year's range: ${perf['low']:,.2f} to ${perf['high']:,.2f}.")
    year = perf["returns"].get("1 year")
    if year:
        mine, spy = year
        versus = None if who["ticker"] == BENCHMARK or pd.isna(spy) else \
            f"{(mine - spy) * 100:+.1f} pts against {BENCHMARK}"
        tiles[1].metric("Past year", f"{mine:+.1%}", versus,
                        help="Total return, dividends included.")
    if worth:
        tiles[2].metric("Market value", company.money(worth[1]))
    pe = found["summary"].set_index("measure")["now"].get("pe") \
        if len(found["summary"]) else None
    if pe is not None:
        tiles[3].metric("P/E", "n/m" if pd.isna(pe) else f"{pe:,.1f}",
                        help="Not meaningful (n/m) while the company makes losses.")
    if len(years) and pd.notna(years["revenue"].iloc[0]):
        latest = years.iloc[0]
        growth = latest["revenue_growth"]
        tiles[4].metric(f"Revenue, year to {latest['period']:%Y-%m}",
                        company.money(latest["revenue"]),
                        None if pd.isna(growth) else f"{growth:+.1%} on the year before")


def _prices(data: Dataset, symbol: str, perf: dict | None) -> None:
    if perf is None:
        st.info(f"No prices for {symbol}.")
        return
    c1, c2 = st.columns([3, 2])
    view = c1.radio("Show", ["Price", f"Against {BENCHMARK}"], horizontal=True,
                    key="company.view", label_visibility="collapsed")
    period = c2.radio("Period", list(PERIODS), index=1, horizontal=True,
                      key="company.period", label_visibility="collapsed")
    days = PERIODS[period]
    if view == "Price":
        st.markdown("**Price (USD)**")
        prices = data.prices([symbol], "close")[symbol].loc[: perf["date"]].dropna()
        prices = prices.iloc[-days:] if days else prices
        long = pd.DataFrame({"date": prices.index, "series": symbol, "value": prices.values})
        st.altair_chart(charts.lines(long, {symbol: charts.series_color(0)}, None, "$,.2~f",
                                     tooltip_format="$,.2f"), width="stretch")
        st.caption("Adjusted for splits, so older prices differ from what they traded at.")
    else:
        st.markdown(f"**Growth of $100 against {BENCHMARK}, dividends reinvested**")
        both = data.prices({symbol, BENCHMARK}, "closeadj").loc[: perf["date"]]
        both = both[both[symbol].notna()]
        both = both.iloc[-days:] if days else both
        grown = both / both.iloc[0] * 100
        colors = {symbol: charts.series_color(0)}
        if symbol != BENCHMARK:
            colors[BENCHMARK] = charts.reference_color()
        long = grown[list(colors)].reset_index(names="date").melt(
            "date", var_name="series", value_name="value").dropna()
        st.altair_chart(charts.lines(long, colors, None, "$,.0f", tooltip_format="$,.2f"),
                        width="stretch")
    rows = [{"period": label, "return": mine, "spy": spy, "difference": mine - spy}
            for label, (mine, spy) in perf["returns"].items()]
    if rows:
        against = symbol != BENCHMARK  # the benchmark isn't set against itself
        st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
            "period": "Over", "return": st.column_config.NumberColumn(symbol, format="percent"),
            "spy": st.column_config.NumberColumn(BENCHMARK, format="percent") if against
            else None,
            "difference": st.column_config.NumberColumn("Difference", format="percent")
            if against else None})
    notes = []
    if pd.notna(perf["volatility"]):
        notes.append(f"Volatility over the past year: {perf['volatility']:.0%} a year")
    if pd.notna(perf["beta"]):
        notes.append(f"beta to {BENCHMARK}: {perf['beta']:.2f}")
    if notes:
        st.caption("; ".join(notes) + ". Returns include dividends.")


def _results(years: pd.DataFrame) -> None:
    st.subheader("Ten years of results")
    if years.empty:
        st.caption("No annual results in the lake for this company.")
        return
    frame, config, unit = years_table(years)
    st.dataframe(frame, hide_index=True, column_config=config)
    grew = company.growth_a_year(years)
    scale = "millions" if unit.endswith("M") else "thousands"
    notes = [f"Each year as first reported. {unit} is {scale} of US dollars; net debt is debt "
             "less cash. Filed is the day the year's report was public."]
    if pd.notna(grew):
        notes.append(f"Revenue {'grew' if grew >= 0 else 'shrank'} {abs(grew):.1%} a year "
                     "over the years shown.")
    if not years["listed"].all():
        notes.append("The share count's change is left out for years after one that ended "
                     "before the stock was priced: it was a private company's.")
    if years["converted"].any():
        notes.append("Reported in another currency and converted to USD at Sharadar's rate "
                     "for each year.")
    st.caption(" ".join(notes))
    shown = [c for c in MARGINS if years[c].notna().sum() >= 2]
    if shown:
        st.markdown("**Margins**")
        colors = {MARGINS[c]: charts.series_color(i) for i, c in enumerate(MARGINS)}
        colors = {MARGINS[c]: colors[MARGINS[c]] for c in shown}  # a series keeps its color
        long = years[["period", *shown]].rename(columns=MARGINS).melt(
            "period", var_name="series", value_name="value").rename(columns={"period": "date"})
        st.altair_chart(charts.lines(long.dropna(), colors, None, ".0%",
                                     tooltip_format=".1%", height=260), width="stretch")


def _valuation(history: pd.DataFrame, summary: pd.DataFrame) -> None:
    st.subheader("Valuation against its own history")
    if summary.empty or history.empty:
        st.caption("No daily valuation in the lake for this company.")
        return
    since = history["date"].iloc[0]
    st.dataframe(summary, hide_index=True, column_config={
        "measure": None, "days": None,
        "label": "Measure",
        "now": st.column_config.NumberColumn("Now", format="%,.1f"),
        "median": st.column_config.NumberColumn("Median", format="%,.1f",
                                                help=f"Since {since:%Y-%m-%d}."),
        "low": st.column_config.NumberColumn("Low", format="%,.1f",
                                             help="The 10th percentile of its own history."),
        "high": st.column_config.NumberColumn("High", format="%,.1f",
                                              help="The 90th percentile of its own history."),
        "own": st.column_config.NumberColumn(
            "Higher than on", format="percent",
            help=f"The share of days since {since:%Y-%m-%d} with a lower value than now."),
        "market": st.column_config.NumberColumn(
            "Higher than stocks", format="percent",
            help="The share of stocks with a lower value on the latest day."),
    })
    st.caption(f"From the daily valuation since {since:%Y-%m-%d}. P/E is Sharadar's "
               "(Damodaran's method). A ratio below zero (losses, or equity below zero) isn't "
               "meaningful and is left out, so Now is empty while it lasts.")
    usable = summary[summary["days"] > 0]
    if usable.empty:
        return
    label = st.selectbox("Over time", usable["label"].tolist(), key="company.measure")
    row = usable.set_index("label").loc[label]
    series = history[["date", row["measure"]]].dropna()
    long = pd.concat([
        pd.DataFrame({"date": series["date"], "series": label, "value": series[row["measure"]]}),
        pd.DataFrame({"date": series["date"], "series": "Median", "value": row["median"]}),
    ])
    st.altair_chart(charts.lines(long, {label: charts.series_color(0),
                                        "Median": charts.reference_color()}, None, ",.1f",
                                 height=260), width="stretch")


@st.cache_data(max_entries=40, show_spinner=False)
def _implied(_data: Dataset, ticker: str, key: str) -> dict | None:
    return company.implied(_data, ticker)


def _assumes(data: Dataset, symbol: str) -> None:
    st.subheader("What the price assumes")
    found = _implied(data, symbol, json.dumps(data.version))
    for line in company.describe_implied(found):
        st.markdown(_plain(line))
    if not found or "grid" not in found:
        return
    grid, usual = found["grid"], round(found["margin"], 4)
    rates = {f"at_{i}": r for i, r in enumerate(grid.columns)}
    needs = pd.DataFrame({
        "margin": [f"{m:.1%}" + ("  its usual" if m == usual else "") for m in grid.index],
        **{name: [company.growth_text(g) for g in grid[r]] for name, r in rates.items()}})
    left, right = st.columns(2)
    with left:
        st.markdown(f"**Revenue growth a year for {company.AHEAD} years the price needs**")
        st.dataframe(needs, hide_index=True, key="company.implied", column_config={
            "margin": "Cash margin",
            **{name: f"Discounted at {r:.1%}" for name, r in rates.items()}})
    base = found["base"]
    if base and base["reporting"]:
        with right:
            st.markdown(f"**How fast companies with revenue of "
                        f"{_plain(company.band_name(base['low'], base['high']))} went on to "
                        f"grow it**")
            st.dataframe(base["spread"], hide_index=True, key="company.base", column_config={
                "grew": f"A year over {base['years']} years",
                "times": st.column_config.NumberColumn("Times", format="%,d"),
                "share": st.column_config.NumberColumn("Share", format="percent")})
    st.caption(
        "A discounted cash flow run backwards: the business, its market value and its debt "
        "less its cash, is taken to be worth the cash it will make, each year's discounted at "
        f"the 10-year Treasury yield and {company.OVER_TREASURY * 100:g} points. The cash "
        "margin is free cash flow (cash from operations less capital spending) with interest "
        f"added back after {company.TAX:.0%} tax and the pay given in shares taken off, of "
        f"revenue; its usual one is the median of its past {company.USUAL_YEARS} fiscal years. "
        f"Growth is held for {company.AHEAD} years, then {company.LATER:.1%} a year for ever. "
        "The base rates count every year a company had revenue in the band, from Sharadar's "
        "annual results with delisted companies; those that stopped reporting (bought, merged "
        "or failed) are left out of the shares.")


def _price_only(con, tables, symbol: str) -> None:
    price_tables = [t for t in ("stocks", "funds") if t in tables]
    if not price_tables:
        return
    union = " UNION ALL ".join(
        f"SELECT date, close AS value FROM {t} WHERE ticker = $t" for t in price_tables)
    prices = con.execute(f"{union} ORDER BY date", {"t": symbol}).df()
    if prices.empty:
        st.warning(f"No prices for {symbol}.")
        return
    st.subheader("Price (USD)")
    prices["series"] = symbol
    st.altair_chart(charts.lines(prices, {symbol: charts.series_color(0)}, None, "$,.2~f",
                                 tooltip_format="$,.2f"), width="stretch")


def _quarters(con, tables, symbol: str) -> None:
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
