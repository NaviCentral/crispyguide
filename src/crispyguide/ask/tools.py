"""The Ask agent's tools: read-only, run on this machine.

Each tool returns text for the model and, separately, the tables behind it for
the web page to show. Results are capped in size, and SQL is limited to one
SELECT on the sandboxed connection with a time limit.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field, fields
from pathlib import Path

import duckdb
import pandas as pd

from .. import store
from ..portfolio import db
from ..portfolio import holdings as holdings_mod
from ..portfolio import risk as risk_mod
from ..portfolio import trades as trade_lists
from ..research import backtest, runs, significance, strategies
from ..research.data import Dataset

MAX_RESULT_CHARS = 20_000  # what one tool result may add to the conversation
MAX_SQL_ROWS = 500
SQL_TIMEOUT_SECONDS = 30


@dataclass
class ToolOutput:
    text: str  # what the model reads
    tables: list[tuple[str, pd.DataFrame]] = field(default_factory=list)  # what the page shows
    is_error: bool = False


def _csv(frame: pd.DataFrame, limit: int = MAX_RESULT_CHARS) -> str:
    text = frame.to_csv(index=False, float_format="%.6g")
    if len(text) > limit:
        text = text[:limit].rsplit("\n", 1)[0] + f"\n... (cut to fit; {len(frame)} rows in all)"
    return text


def _params_schema() -> dict:
    return {
        "type": "object",
        "description": "Parameter overrides by name, e.g. {\"top_n\": 30, \"rebalance\": "
                       "\"weekly\"}. Omit for the defaults. list_strategies gives the names, "
                       "defaults and allowed values.",
        "additionalProperties": True,
    }


STRATEGY = {"type": "string", "enum": list(strategies.STRATEGIES),
            "description": "Strategy name."}
ACCOUNT = {"type": "string", "description": "Portfolio account name. Omit when there is "
                                            "only one account."}

DEFINITIONS = [
    {
        "name": "describe_tables",
        "description": "The tables in the data lake with their columns and row counts, or the "
                       "columns of one table. Call this before writing SQL against a table you "
                       "haven't used yet in this conversation.",
        "input_schema": {"type": "object", "properties": {
            "table": {"type": "string", "description": "One table's name; omit for all."}}},
    },
    {
        "name": "run_sql",
        "description": "Run one read-only DuckDB SELECT (WITH ... SELECT is fine) against the "
                       "lake and return the rows as CSV. Use LIMIT and aggregate in SQL rather "
                       f"than fetching raw rows; at most {MAX_SQL_ROWS} rows come back and "
                       f"queries stop after {SQL_TIMEOUT_SECONDS} seconds.",
        "input_schema": {"type": "object", "properties": {
            "sql": {"type": "string", "description": "A single SELECT statement."},
            "max_rows": {"type": "integer", "description": f"Rows to return, up to "
                                                           f"{MAX_SQL_ROWS} (default 100)."},
        }, "required": ["sql"]},
    },
    {
        "name": "list_strategies",
        "description": "The strategies available to screen, backtest and build trade lists "
                       "with, and every parameter with its default and allowed values.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "screen",
        "description": "Rank a strategy's universe at the latest close: the top rows with "
                       "their factor scores, and the target portfolio for a fresh start.",
        "input_schema": {"type": "object", "properties": {
            "strategy": STRATEGY, "params": _params_schema(),
            "rows": {"type": "integer", "description": "Rows of the ranking (default 25)."},
        }, "required": ["strategy"]},
    },
    {
        "name": "backtest",
        "description": "Backtest a strategy over history and save the run (the user can open "
                       "it in the Backtest tab). Returns statistics against SPY and, for the "
                       "stock strategy, returns by score quintile. Takes a few seconds.",
        "input_schema": {"type": "object", "properties": {
            "strategy": STRATEGY, "params": _params_schema(),
            "start": {"type": "string", "description": "First signal date, YYYY-MM-DD. "
                                                      "Default: as early as the data allows."},
            "end": {"type": "string", "description": "Last day simulated, YYYY-MM-DD. "
                                                    "Default: the latest close."},
        }, "required": ["strategy"]},
    },
    {
        "name": "list_backtests",
        "description": "Backtests saved earlier, newest first, with their parameters and "
                       "headline statistics.",
        "input_schema": {"type": "object", "properties": {
            "limit": {"type": "integer", "description": "How many (default 10)."}}},
    },
    {
        "name": "sweeps",
        "description": "Robustness sweeps: a strategy backtested under hundreds of settings, "
                       "showing how typical the default result is, which settings matter, and "
                       "whether the best variant's alpha survives a test that allows for how "
                       "many were tried. Without an id: the saved sweeps; with one: its "
                       "summary and best variants. Sweeps are run from the Backtest tab or "
                       "`cg sweep run`; this tool only reads them.",
        "input_schema": {"type": "object", "properties": {
            "id": {"type": "string", "description": "A sweep id from the list."}}},
    },
    {
        "name": "track_record",
        "description": "Forward tracking: each tracked strategy's month-end picks, recorded "
                       "at the time and never recomputed, and how they have done since "
                       "against SPY, with the forward IC of each month's whole ranking. This "
                       "is real out-of-sample evidence, unlike a backtest. Without a track "
                       "name: every track's record; with one: its months and latest picks.",
        "input_schema": {"type": "object", "properties": {
            "track": {"type": "string", "description": "A track's name, e.g. 'ml-stocks xgb'."}}},
    },
    {
        "name": "holdings",
        "description": "The user's holdings in a portfolio account at the latest close: "
                       "shares, average cost, value, weight, profit, and cash.",
        "input_schema": {"type": "object", "properties": {"account": ACCOUNT}},
    },
    {
        "name": "portfolio_risk",
        "description": "Risk of an account's current holdings: beta to SPY, expected "
                       "volatility, sector weights, the most correlated pairs, and where the "
                       "stocks held rank on momentum, value and quality.",
        "input_schema": {"type": "object", "properties": {"account": ACCOUNT}},
    },
    {
        "name": "market",
        "description": "Gauges of what is changing: about fifty monthly readings (how many "
                       "stocks are rising, which styles have paid, valuations, insider "
                       "buying, short interest, share issuance, companies with warnings, "
                       "rates and the economy), each placed in its own history, many also "
                       "by sector. Without a gauge: every gauge's latest reading and the "
                       "ones furthest from normal, for the market and by sector. With a "
                       "gauge (and optionally a sector): its history and what the average "
                       "stock did after earlier readings like today's, counted in separate "
                       "spells. Few spells are few examples: say how many.",
        "input_schema": {"type": "object", "properties": {
            "gauge": {"type": "string", "description": "A gauge's name, from the list this "
                      "tool returns when called without one."},
            "sector": {"type": "string", "description": "With a gauge worked out by sector: "
                       "that sector's reading, against its own history."}}},
    },
    {
        "name": "scan",
        "description": "What the machine's own search found: gauges that have gone before "
                       "returns (found in the first half of history, confirmed in the "
                       "second), measures on which an input pays differently, how many "
                       "such relations a search of scrambled data finds by luck, and how "
                       "the model's ranking depends on each input. Always give the count "
                       "found by chance beside the count found.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "connections",
        "description": "How stocks are connected, from their prices. With a ticker: the "
                       "sector it trades like (the market's part taken out), the group it "
                       "moves with, its closest companies by behaviour, and what it "
                       "responds to among the market, the 10-year yield, credit spreads, "
                       "oil, gold and the dollar. With a driver: the stocks that rose and "
                       "fell most with it. With neither: stocks trading unlike their own "
                       "sector, those that changed in the past year, the tightest groups, "
                       "and each sector's responses.",
        "input_schema": {"type": "object", "properties": {
            "ticker": {"type": "string"},
            "driver": {"type": "string", "enum": ["market", "rates", "credit", "oil", "gold",
                                                  "dollar"]}}},
    },
    {
        "name": "report_phrase",
        "description": "How many companies' annual reports (10-K, since 2006, about 8,000 "
                       "companies) use a word or phrase: the share of companies by filing "
                       "year, by sector now and three years ago, who used it first, and who "
                       "took it up or dropped it in their latest report. Whole words in "
                       "order; a trailing * on a word stands for any ending. Searches the "
                       "risk factors, management's discussion, or either.",
        "input_schema": {"type": "object", "properties": {
            "phrase": {"type": "string", "description": "e.g. \"supply chain\" or \"tariff*\""},
            "section": {"type": "string", "enum": ["either", "risk", "mdna"],
                        "description": "Default either."}},
            "required": ["phrase"]},
    },
    {
        "name": "report_themes",
        "description": "Risks companies have newly written into their annual reports, "
                       "grouped by meaning into themes, each titled by Claude from its "
                       "passages (or, where not titled, named by its distinctive words). "
                       "Without a theme: the themes ranked by how far the share of "
                       "companies adding to them this year stands above the average of the "
                       "five years before (or, with fading, below). With a theme's number: "
                       "its share by year, typical passages, who raised it first and which "
                       "sectors. The names are machine-made: quote a passage rather than "
                       "rely on one.",
        "input_schema": {"type": "object", "properties": {
            "theme": {"type": "integer", "description": "A theme's number, from the ranking."},
            "fading": {"type": "boolean", "description": "Rank the themes falling away."}}},
    },
    {
        "name": "list_measures",
        "description": "The measures and functions a study's condition can use: what each "
                       "means and the month its values begin. Call this before writing a "
                       "condition.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "study",
        "description": "What followed when stocks met a condition. At each month end the "
                       "ranked stocks meeting it are set against those that don't, over the "
                       "next 1, 3, 6 and 12 months: against the rest, against stocks of the "
                       "same sector and size, and against stocks the model scored alike, "
                       "each with a t-statistic, then by halves of the history and by "
                       "company size, with the stocks meeting it now. Use this, not SQL, to "
                       "test whether a pattern has mattered. Every different condition "
                       "studied is counted and the count comes back with the result: the "
                       "more that are tried, the likelier the best is luck, so study the "
                       "question asked rather than hunting through variants.",
        "input_schema": {"type": "object", "properties": {
            "condition": {"type": "string", "description": "Comparisons of measures joined "
                          "with and, or, not, e.g. \"shi_ratio > 0.1 and pct(mom_12_1) < "
                          "0.2\". list_measures gives the names and functions."},
            "among": {"type": "string", "description": "Optional: keep both sides of the "
                      "comparison to stocks meeting this, e.g. \"marketcap < 2000\"."},
            "entered": {"type": "boolean", "description": "Count a stock only in the month "
                        "it starts to meet the condition (an event, not a state). "
                        "Default false."},
            "horizon": {"type": "integer", "enum": [1, 3, 6, 12], "description": "Months of "
                        "return the headline, halves and sizes are for (default 3). All "
                        "four horizons are in the table either way."},
        }, "required": ["condition"]},
    },
    {
        "name": "findings",
        "description": "Findings the person recorded from past studies: each as it stood "
                       "when found, and on the month ends since, which could not have "
                       "shaped it. With a name: that finding in detail. Read-only: findings "
                       "are recorded from the Study tab.",
        "input_schema": {"type": "object", "properties": {
            "finding": {"type": "string", "description": "A finding's name. Omit for all."}}},
    },
    {
        "name": "trade_list",
        "description": "The orders, in whole shares, that would move an account to a "
                       "strategy's targets at the latest close. A calculation only: nothing is "
                       "traded or saved.",
        "input_schema": {"type": "object", "properties": {
            "strategy": STRATEGY, "params": _params_schema(), "account": ACCOUNT,
            "cash": {"type": "number", "description": "Cash to invest as well, USD. Default: "
                                                     "the account's cash."},
            "min_order": {"type": "number", "description": "Skip resizing orders smaller than "
                                                          "this, USD (default 100)."},
        }, "required": ["strategy"]},
    },
]


def _overrides(params) -> dict[str, str]:
    """Tool input values (numbers, booleans, lists) as the text overrides strategies take."""
    if not params:
        return {}
    if not isinstance(params, dict):
        raise ValueError("params must be an object of parameter names and values")
    text = {}
    for name, value in params.items():
        if isinstance(value, bool):
            text[name] = "true" if value else "false"
        elif isinstance(value, (list, tuple)):
            text[name] = ",".join(str(v) for v in value)
        else:
            text[name] = str(value)
    return text


class Toolbox:
    def __init__(self, data: Dataset, data_dir: Path):
        self.data = data
        self.data_dir = data_dir

    def run(self, name: str, tool_input: dict) -> ToolOutput:
        handler = getattr(self, f"_{name}", None)
        if handler is None or name not in {d["name"] for d in DEFINITIONS}:
            return ToolOutput(f"No tool called {name!r}.", is_error=True)
        try:
            return handler(**(tool_input or {}))
        except (ValueError, KeyError, TypeError, duckdb.Error) as exc:
            return ToolOutput(f"{type(exc).__name__}: {exc}", is_error=True)

    # ------------------------------------------------------------ data

    def _describe_tables(self, table: str | None = None) -> ToolOutput:
        manifest = store.read_manifest(self.data.lake)["tables"]
        names = [table] if table else sorted(manifest)
        if table and table not in manifest:
            raise ValueError(f"no table {table!r}; tables: {', '.join(sorted(manifest))}")
        with store.connect(self.data.lake, sandbox=True) as con:
            lines = [f"Prices run {self.data.calendar[0].date()} to "
                     f"{self.data.calendar[-1].date()} (the latest close)."]
            for name in names:
                columns = con.execute(f"DESCRIBE {store.quote(name)}").fetchall()
                described = ", ".join(f"{c[0]} {c[1]}" for c in columns)
                lines.append(f"{name} ({manifest[name]['rows']:,} rows): {described}")
        return ToolOutput("\n".join(lines))

    def _run_sql(self, sql: str, max_rows: int = 100) -> ToolOutput:
        statements = duckdb.extract_statements(sql)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise ValueError("only a single SELECT statement is allowed")
        max_rows = max(1, min(int(max_rows), MAX_SQL_ROWS))
        con = store.connect(self.data.lake, sandbox=True)
        timer = threading.Timer(SQL_TIMEOUT_SECONDS, con.interrupt)
        timer.start()
        try:
            cursor = con.execute(statements[0])
            columns = [d[0] for d in cursor.description]
            rows = cursor.fetchmany(max_rows + 1)
        except duckdb.InterruptException:
            raise ValueError(f"the query ran past {SQL_TIMEOUT_SECONDS} seconds and was "
                             "stopped; aggregate more or add filters") from None
        finally:
            timer.cancel()
            con.close()
        frame = pd.DataFrame(rows[:max_rows], columns=columns)
        more = len(rows) > max_rows
        note = (f"{len(frame)} rows" + (f" (more exist; only the first {max_rows} returned)"
                                        if more else ""))
        return ToolOutput(f"{note}\n{_csv(frame)}", [("Query result", frame)])

    # ------------------------------------------------------------ research

    def _list_strategies(self) -> ToolOutput:
        lines = []
        for name, (cls, params_cls) in strategies.STRATEGIES.items():
            lines.append(f"{name}: {cls.title}. {cls.description}")
            for f in fields(params_cls):
                default = f.default
                shown = ",".join(map(str, default)) if isinstance(default, tuple) else default
                choices = f.metadata.get("choices")
                lines.append(f"  {f.name} = {shown}" + (f" (one of {list(choices)})" if choices
                                                        else "") + f": {f.metadata['help']}")
        return ToolOutput("\n".join(lines))

    def _screen(self, strategy: str, params=None, rows: int = 25) -> ToolOutput:
        made = strategies.make(strategy, _overrides(params))
        date, table, weights = backtest.screen(made, self.data)
        columns = [c for c in made.display_columns if c in table.columns]
        shown = table.head(max(1, min(int(rows), 200)))[columns].rename_axis("ticker").reset_index()
        target = weights.rename("target_weight").rename_axis("ticker").reset_index()
        text = (f"{made.title} as of the close on {date.date()}: {len(table)} eligible.\n"
                f"Ranking:\n{_csv(shown)}\nTarget portfolio for a fresh start:\n{_csv(target)}")
        return ToolOutput(text, [("Ranking", shown), ("Target portfolio", target)])

    def _backtest(self, strategy: str, params=None, start: str | None = None,
                  end: str | None = None) -> ToolOutput:
        made = strategies.make(strategy, _overrides(params))
        result = backtest.run(made, self.data, start=start, end=end)
        run_id = runs.save(result, self.data_dir, self.data.version)
        stats = pd.DataFrame([
            {"metric": m, "strategy": backtest.format_metric(m, r["strategy"]),
             "SPY": backtest.format_metric(m, r["benchmark"])}
            for m, r in result.stats.iterrows()
        ])
        daily = result.daily
        text = [f"{made.title}, {daily.index[0].date()} to {daily.index[-1].date()}, "
                f"{len(result.rebalances)} rebalances. Saved as run {run_id}.",
                f"Parameters: {json.dumps(strategies.params_dict(made))}", _csv(stats)]
        tables = [("Statistics", stats)]
        if result.quantile_summary is not None:
            quintiles = result.quantile_summary.rename_axis("quintile").reset_index()
            ic = result.ic_summary.rename_axis("factor").reset_index()
            text += ["Whole universe by score quintile, equal weight, before costs:",
                     _csv(quintiles), "Information coefficients:", _csv(ic)]
            tables += [("Quintiles", quintiles), ("Information coefficients", ic)]
        if result.confidence:
            text += ["How sure the result is:", *significance.describe(result.confidence)]
        return ToolOutput("\n".join(text), tables)

    def _list_backtests(self, limit: int = 10) -> ToolOutput:
        saved = runs.list_runs(self.data_dir)[: max(1, min(int(limit), 50))]
        if not saved:
            return ToolOutput("No saved backtests yet.")
        frame = pd.DataFrame([
            {"run": m["id"], "strategy": m["strategy"], "start": m["start"], "end": m["end"],
             "CAGR": m["stats"]["CAGR"]["strategy"], "SPY CAGR": m["stats"]["CAGR"]["benchmark"],
             "Sharpe": m["stats"]["Sharpe ratio"]["strategy"],
             "max drawdown": m["stats"]["Max drawdown"]["strategy"],
             "params": json.dumps(m["params"])}
            for m in saved
        ])
        return ToolOutput(_csv(frame), [("Saved backtests", frame)])

    def _sweeps(self, id: str | None = None) -> ToolOutput:
        from ..research import sweep

        if id is None:
            saved = sweep.list_sweeps(self.data_dir)
            if not saved:
                return ToolOutput("No sweeps saved yet. They are run from the Backtest tab "
                                  "or with `cg sweep run STRATEGY` on the server.")
            frame = pd.DataFrame([
                {"id": m["id"], "strategy": m["strategy"], "start": m["start"], "end": m["end"],
                 "variants": m["variants"],
                 "median Sharpe": m["summary"]["sharpe"]["median"],
                 "SPY Sharpe": m["summary"]["spy"]["Sharpe ratio"],
                 "share beating SPY Sharpe": m["summary"]["beat_spy_sharpe"],
                 "significant after all tries": m["summary"]["significant"]}
                for m in saved])
            return ToolOutput(_csv(frame), [("Saved sweeps", frame)])
        meta, table = sweep.load(self.data_dir, id)
        columns = [*meta["grid"], "CAGR", "Sharpe ratio", "Max drawdown", "alpha", "alpha_t",
                   "p_alone", "adjusted_p", "is_default"]
        top = table.sort_values("alpha_t", ascending=False).head(15)[columns].reset_index()
        return ToolOutput("\n".join([*sweep.describe(meta), "Top variants by alpha t-statistic "
                                     "(adjusted_p allows for the number tried):", _csv(top)]),
                          [("Top variants", top)])

    # ------------------------------------------------------------ observatory

    def _panel(self):
        from ..observatory import measures

        return measures.panel(self.data, self.data_dir)

    def _market(self, gauge: str | None = None, sector: str | None = None) -> ToolOutput:
        from ..observatory import gauges

        held = gauges.load(self.data, self.data_dir)
        columns = ["gauge", "title", "latest", "percentile", "months", "ago_3m", "ago_12m",
                   "unusual", "meaning"]
        if gauge is None:
            table = gauges.table(held)
            sectors = gauges.sector_table(held)
            odd = sectors[sectors["unusual"]].sort_values("far", ascending=False).head(25)
            text = (f"Readings at the close on {held.through.date()}. percentile: the share "
                    "of the gauge's earlier months it is higher than; unusual: in the top "
                    f"or bottom twentieth of at least {gauges.MIN_HISTORY} months. Shares "
                    "and returns are fractions (0.25 = 25%); yields and spreads are in "
                    "percent.\nEvery gauge:\n" + _csv(table[["group", *columns]])
                    + "\nSector readings furthest from that sector's own normal:\n"
                    + _csv(odd[["sector", *columns[:-1]]]))
            return ToolOutput(text, [
                ("Furthest from normal", table[table["unusual"]][columns]),
                ("Sectors furthest from their own normal", odd[["sector", *columns[:-1]]])])
        lines = gauges.describe(held, gauge, sector)
        series = gauges.history(held, gauge, sector).tail(36)
        recent = pd.DataFrame({"month": series.index.strftime("%Y-%m"),
                               "reading": series.to_numpy()})
        tables = [(gauges.BY_NAME[gauge].title + (f", {sector}" if sector else ""), recent)]
        text = "\n".join(lines) + "\nThe last 36 readings:\n" + _csv(recent)
        if sector is None and gauges.BY_NAME[gauge].sectors:
            by = gauges.sector_table(held)
            by = by[by["gauge"] == gauge][["sector", "latest", "percentile", "ago_3m",
                                           "ago_12m"]]
            text += "\nBy sector, each against its own history:\n" + _csv(by)
            tables.append(("By sector", by))
        return ToolOutput(text, tables)

    def _scan(self) -> ToolOutput:
        from ..observatory import findings as record
        from ..observatory import scan

        held = scan.load(self.data_dir)
        s = held.summary
        leads = scan.passed(held.leads).drop(columns=["key", "passes"])
        where = scan.passed(held.where).drop(columns=["passes"])
        text = "\n".join([
            f"Scan of {s['ran_at'][:10]}, data through {s['through']}.",
            "One thing before another: "
            + scan.verdict(s["leads"], "pairs of a gauge and what followed"),
            "Passed (after_high and after_low: the outcome after readings in the top and "
            "bottom third):", _csv(leads),
            "Where an input pays: " + scan.verdict(s["where"], "pairs of an input and a split"),
            "Passed (gap_low and gap_high: the input's best fifth less its worst, a year, "
            "where the split measure is low and high):", _csv(where),
            "What the model learned about each input (its average placing of stocks, 0 "
            "worst to 1 best, by tenth of the input, d1 lowest):", _csv(held.shapes),
            "Relations on record and how they fared in later scans:",
            _csv(record.relations(self.data_dir).drop(columns=["key"]))])
        return ToolOutput(text, [("One thing before another: passed", leads),
                                 ("Where an input pays: passed", where),
                                 ("What the model learned", held.shapes)])

    def _connections(self, ticker: str | None = None, driver: str | None = None) -> ToolOutput:
        from ..observatory import links

        held = links.load(self.data, self.data_dir)
        note = ("effect: the stock's move that went with a typical week's rise in the "
                "driver, the other drivers held still, over about three years of weeks; "
                "|t| under 2 can't be told from chance.")
        if ticker:
            found = links.one(held, ticker)
            text = "\n".join([*links.describe(held, ticker), "Closest company (correlation "
                              "of daily moves, the market's part taken out):",
                              _csv(found["peers"]), "Responds to (" + note + "):",
                              _csv(found["responds"])])
            tables = [(f"{ticker.upper()}: closest company", found["peers"]),
                      (f"{ticker.upper()}: responds to", found["responds"])]
            try:  # and by what its annual report says, where the reports are indexed
                from ..filings import kinship

                said = kinship.load(self.data_dir)
                own = kinship.one(said, ticker)
                text += "\n" + "\n".join([
                    "From its latest annual report (risk factors and discussion; the "
                    "naming is a sample, and a link not marked sure rests on one word "
                    "alone, which may mean something else than the company):",
                    *kinship.describe(said, ticker), "Reads most like:", _csv(own["peers"]),
                    "Named by:", _csv(own["named_by"].head(40))])
                tables.append((f"{ticker.upper()}: reads most like", own["peers"]))
            except ValueError:
                pass
            return ToolOutput(text, tables)
        if driver:
            up, down = links.most(held, driver)
            title = links.DRIVERS[driver][0]
            return ToolOutput(f"{title} ({links.DRIVERS[driver][1]}). {note}\nRose with it "
                              f"most:\n{_csv(up)}\nFell with it most:\n{_csv(down)}",
                              [(f"Rose most with {title.lower()}", up),
                               (f"Fell most with {title.lower()}", down)])
        stocks = held.stocks
        columns = ["ticker", "name", "sector", "like", "like_fit", "own_fit", "like_before"]
        unlike = stocks[stocks["unlike"]].sort_values("marketcap", ascending=False)[columns]
        changed = stocks[stocks["changed"]].sort_values("marketcap", ascending=False)[columns]
        sectors = links.sector_responses(held)
        text = "\n".join([
            f"{len(stocks):,} stocks ranked at {held.meta['through']}; past "
            f"{held.meta['days']} trading days, the market's part taken out.",
            f"Trading unlike their own sector ({len(unlike)}; the largest 30):",
            _csv(unlike.head(30)),
            f"Trading like a different sector from a year ago ({len(changed)}; largest 30):",
            _csv(changed.head(30)),
            "Groups that move as one, the tightest first:", _csv(held.groups.head(20)),
            "Sector responses (" + note + " t in the t_ columns):", _csv(sectors)])
        return ToolOutput(text, [("Trading unlike their own sector", unlike.head(100)),
                                 ("Groups that move as one", held.groups),
                                 ("Sector responses", sectors)])

    def _report_phrase(self, phrase: str, section: str = "either") -> ToolOutput:
        from ..filings import trends

        found = trends.phrase(self.data_dir, phrase, section)
        lines = trends.describe_phrase(found)
        if not found.companies:
            return ToolOutput("\n".join(lines))
        known = trends.companies(self.data)
        years = found.by_year()
        sectors = found.by_sector(known["sector"])
        added, dropped = found.changed()

        def named(rows, limit=40):
            shown = rows.head(limit).assign(name=lambda f: f["ticker"].map(known["name"]))
            return shown[["ticker", "name", "filed"]]

        text = "\n".join([
            *lines, "By filing year (share of the companies filing):", _csv(years),
            f"By sector, {sectors.attrs['year']} (share) against {sectors.attrs['before']} "
            "(share_before):", _csv(sectors),
            "First to use it:", _csv(named(found.first(20))),
            f"New in their latest report ({len(added)} companies):", _csv(named(added)),
            f"Gone from their latest report ({len(dropped)} companies):", _csv(named(dropped))])
        return ToolOutput(text, [(f"\"{found.phrase}\" by filing year", years),
                                 ("By sector", sectors),
                                 ("New in their latest report", named(added, 200))])

    def _report_themes(self, theme: int | None = None, fading: bool = False) -> ToolOutput:
        from ..filings import trends

        held = trends.themes(self.data_dir)
        latest = held.meta["latest"]
        if theme is None:
            ranked = trends.spreading(held, fading=bool(fading)).head(40)
            ranked = ranked.rename(columns={"name": "words"})[
                ["theme", "title", "words", "share", "usual", "last_year", "companies",
                 "peak_year"]]
            note = (f"{held.meta['themes']} themes from {held.meta['passages']:,} risk "
                    "passages that had no match in the same company's report of the year "
                    f"before. share: companies adding to the theme in {latest}, of those "
                    f"whose report could be compared; usual: the average of the "
                    f"{trends.USUAL_YEARS} years before. "
                    + ("Falling away most:" if fading else "Spreading most:"))
            return ToolOutput(note + "\n" + _csv(ranked), [("Themes", ranked)])
        known = trends.companies(self.data)
        one = trends.theme(held, int(theme), known["sector"])
        row = one["row"]
        early = one["early"].assign(name=lambda f: f["ticker"].map(known["name"]))
        text = "\n".join([
            f"Theme {row['theme']}: {trends.label(row)}"
            + (f" ({row['summary']} Its distinctive words: {row['name']}.)"
               if row.get("summary") else "")
            + f". {row['companies']} companies added to it "
            f"in {latest}: {row['share']:.1%} of those compared, against {row['usual']:.1%} "
            f"usually. Peak: {row['peak']:.1%} in {row['peak_year']}.",
            "By filing year:", _csv(one["years"]),
            f"Passages most typical of it in {latest}:",
            *(f"- {e['ticker']} ({e['filed']}): {e['text'][:900]}" for e in one["examples"]),
            f"First to raise it in the past {trends.USUAL_YEARS} years:",
            _csv(early[["ticker", "name", "filed"]]),
            f"Companies adding to it in {latest}, by sector:", _csv(one["sectors"])])
        return ToolOutput(text, [(f"Theme {row['theme']} by filing year", one["years"]),
                                 ("First to raise it", early[["ticker", "name", "filed"]])])

    def _list_measures(self) -> ToolOutput:
        from ..observatory import expression, measures

        panel = self._panel()
        known, covered = measures.catalogue(), panel.coverage()
        frame = pd.DataFrame([
            {"group": section, "measure": name, "meaning": known[name],
             "values_from": covered.get(name, "")[:7]}
            for section, names in measures.SECTIONS.items() for name in names])
        text = ("One row per ranked stock and month end, from " + panel.meta.get("from", "")
                + " to " + panel.meta.get("to", "") + ". Ranked stocks: at least $5 a share, "
                "$300M of market value and $2M traded a day, without financials and real "
                "estate. A stock with no value for a measure doesn't meet a condition on "
                "it. 20% means 0.2.\nFunctions:\n"
                + "\n".join(expression.FUNCTIONS.values()) + "\nMeasures:\n" + _csv(frame))
        return ToolOutput(text, [("Measures", frame)])

    def _study(self, condition: str, among: str = "", entered: bool = False,
               horizon: int = 3) -> ToolOutput:
        from ..observatory import findings, study

        result = study.run(self._panel(), study.Spec(condition, among or "", bool(entered),
                                                     int(horizon)))
        looks = findings.note_look(self.data_dir, result, "ask")
        latest = result.latest.head(40)
        text = "\n".join([
            *study.describe(result, looks),
            "By horizon (returns and gaps are a year; comparable: same sector and size; "
            "alike: same fifth of the model's ranking):", _csv(result.horizons),
            "By halves of the months:", _csv(result.halves),
            "By company size:", _csv(result.sizes),
            f"Meeting it at {result.summary['latest']}, largest first"
            + (f" (the first {len(latest)} of {len(result.latest)})"
               if len(result.latest) > len(latest) else "") + ":", _csv(latest)])
        return ToolOutput(text, [("What followed, by horizon", result.horizons),
                                 ("By company size", result.sizes),
                                 (f"Meeting it at {result.summary['latest']}", result.latest)])

    def _findings(self, finding: str | None = None) -> ToolOutput:
        from ..observatory import findings as record
        from ..observatory import study

        if finding is None:
            if not record.findings(self.data_dir):
                return ToolOutput("No findings recorded yet. They are recorded from the "
                                  "Study tab, or with `cg study run CONDITION --save NAME`.")
            frame = record.summary(self._panel(), self.data_dir)
            note = ("gap and t: the finding as it stood when found, at its own horizon; "
                    "looks: the conditions looked at to find it; best_of_p: at most this "
                    "likely by luck given those looks. The _since columns are month ends "
                    "after it was found: the honest test, thin until months accumulate.")
            return ToolOutput(note + "\n" + _csv(frame), [("Findings", frame)])
        found = record.finding(self.data_dir, finding)
        was = found["result"]["summary"]
        lines = [f"{found['name']}: found {found['found_at'][:10]} with data through "
                 f"{found['seen_through']}, the best of {found['looks']} conditions looked at."
                 + ("" if found["active"] else " Since dropped."),
                 f"Condition: {found['condition']}"
                 + (f"; among: {found['among']}" if found["among"] else "")
                 + ("; counted in the month a stock starts to meet it" if found["entered"]
                    else ""),
                 f"Note: {found['note']}" if found["note"] else "",
                 f"When found: {json.dumps(was, default=str)}"]
        after = record.since_found(self._panel(), found)
        tables = []
        if after is None:
            lines.append("Since found: no month end yet.")
        else:
            lines += ["Since found (month ends after that close only):",
                      *study.describe(after), _csv(after.horizons)]
            tables.append(("Since found, by horizon", after.horizons))
        return ToolOutput("\n".join(line for line in lines if line), tables)

    def _track_record(self, track: str | None = None) -> ToolOutput:
        from ..research import track as tracking

        tracking.ensure_defaults(self.data_dir)
        if track is None:
            frame = tracking.summary(self.data, self.data_dir)
            note = ("Returns are since each track's first trade date, after costs. "
                    "forward_ic is the mean rank correlation of a month's scores with the "
                    "returns that followed, over ic_months completed months.")
            if not frame["months"].any():
                note = ("Nothing recorded yet: each month end is recorded once the next "
                        "trading day's close is in. ") + note
            return ToolOutput(note + "\n" + _csv(frame), [("Forward-tracked strategies", frame)])
        rec = tracking.performance(self.data, self.data_dir, track)
        months = rec.entries[["signal_date", "trade_date", "recorded_at", "days_late",
                              "positions", "model"]]
        held = rec.holdings.assign(
            name=lambda f: self.data.describe(f["ticker"])["name"].reindex(f["ticker"]).values)
        text = (f"{track}: {rec.track['strategy']} with {json.dumps(rec.track['params'])}. "
                f"Record: {json.dumps(rec.stats, default=str)}\nMonths:\n{_csv(months)}\n"
                f"Latest picks:\n{_csv(held)}")
        return ToolOutput(text, [(f"{track}: months recorded", months),
                                 (f"{track}: latest picks", held)])

    # ------------------------------------------------------------ portfolio

    def _account(self, account: str | None) -> tuple[int, str]:
        accounts = db.accounts(self.data_dir)
        if accounts.empty:
            raise ValueError("there are no portfolio accounts yet")
        if account is None:
            if len(accounts) > 1:
                raise ValueError("several accounts; name one of: "
                                 + ", ".join(accounts["name"]))
            row = accounts.iloc[0]
            return int(row["id"]), row["name"]
        match = accounts[accounts["name"].str.lower() == account.strip().lower()]
        if match.empty:
            raise ValueError(f"no account {account!r}; accounts: " + ", ".join(accounts["name"]))
        return int(match.iloc[0]["id"]), match.iloc[0]["name"]

    def _holdings(self, account: str | None = None) -> ToolOutput:
        account_id, name = self._account(account)
        current = holdings_mod.holdings(self.data, self.data_dir, account_id)
        columns = ["symbol", "name", "sector", "quantity", "avg_cost", "price", "value", "weight",
                   "unrealized", "unrealized_pct"]
        table = current.table[columns]
        since = current.since.date() if current.since is not None else "none"
        cash = "unknown" if current.cash is None else f"{current.cash:,.2f}"
        text = (f"Account {name}, valued at the close on {current.as_of.date()} (latest "
                f"snapshot {since}, {current.trades_applied} trades since). Market value "
                f"{current.value:,.2f} USD, cash {cash} USD, realised profit since the snapshot "
                f"{current.realized:,.2f} USD." + (f" No price for: {', '.join(current.unpriced)}."
                                                   if current.unpriced else "")
                + f"\n{_csv(table) if len(table) else 'No open positions.'}")
        return ToolOutput(text, [("Holdings", table)] if len(table) else [])

    def _portfolio_risk(self, account: str | None = None) -> ToolOutput:
        account_id, name = self._account(account)
        current = holdings_mod.holdings(self.data, self.data_dir, account_id)
        if current.table.empty:
            return ToolOutput(f"Account {name} has no open positions, so there is no risk "
                              "to measure.")
        result = risk_mod.risk(self.data, current)
        sectors = result.sectors.rename("weight").rename_axis("sector").reset_index()
        tilts = result.tilts.rename("average_percentile").rename_axis("factor").reset_index()
        text = [f"Account {name} at the close on {current.as_of.date()}: beta to SPY "
                f"{result.beta:.2f}, expected annual volatility {result.volatility:.1%}, largest "
                f"five positions {result.largest_five:.0%} of value (beta and volatility cover "
                f"{result.coverage:.0%} of the portfolio).", "Sector weights:", _csv(sectors)]
        tables = [("Sector weights", sectors)]
        if result.bets:
            b = result.bets
            text.append(f"Separate bets: with the market's part taken out, the "
                        f"{b['holdings']} holdings behaved like about {b['bets']:.1f} separate "
                        "bets over the past year. Moving together (residual correlation "
                        "above 0.5): " + ("; ".join(
                            f"{', '.join(names)} ({weight:.0%} of the holdings)"
                            for names, weight in zip(b["together"], b["weight_together"]))
                            or "none") + ".")
        if len(result.pairs):
            text += ["Most correlated pairs:", _csv(result.pairs)]
            tables.append(("Correlated pairs", result.pairs))
        if len(tilts):
            text += [f"Factor percentiles of the stocks held (0.5 is average; covers "
                     f"{result.factor_coverage:.0%} of stock value):", _csv(tilts)]
            tables.append(("Factor tilts", tilts))
        return ToolOutput("\n".join(text), tables)

    def _trade_list(self, strategy: str, params=None, account: str | None = None,
                    cash: float | None = None, min_order: float = 100.0) -> ToolOutput:
        made = strategies.make(strategy, _overrides(params))
        account_id, name = self._account(account)
        current = holdings_mod.holdings(self.data, self.data_dir, account_id)
        if cash is None:
            cash = max(current.cash or 0.0, 0.0)
        tl = trade_lists.trade_list(made, self.data, current, float(cash), float(min_order))
        orders = tl.orders[["symbol", "name", "side", "quantity", "price", "value", "current",
                            "target", "target_weight"]]
        text = (f"{made.title} for account {name}, priced at the close on "
                f"{tl.signal_date.date()}: capital {tl.capital:,.2f} USD, estimated cost "
                f"{tl.estimated_cost:,.2f}, cash left {tl.cash_after:,.2f}. Not traded or saved."
                + (f" Left alone (outside this strategy): {', '.join(tl.unmanaged['symbol'])}."
                   if len(tl.unmanaged) else "")
                + f"\n{_csv(orders) if len(orders) else 'No orders needed.'}")
        return ToolOutput(text, [("Orders", orders)] if len(orders) else [])
