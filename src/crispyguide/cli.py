"""Command line entry point: `cg <command>`."""

from __future__ import annotations

import argparse
import functools
import http.server
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from . import config, ingest, store, validate
from .mirror import mirror

log = logging.getLogger("crispyguide")


def _print_checks(settings: config.Settings) -> bool:
    checks = validate.run(settings.lake)
    for c in checks:
        mark = "ok  " if c.ok else ("FAIL" if c.level == "fail" else "warn")
        print(f"[{mark}] {c.name}: {c.detail}")
    return all(c.ok for c in checks if c.level == "fail")


def cmd_status(settings, args) -> int:
    tables = store.read_manifest(settings.lake)["tables"]
    print(f"lake: {settings.lake}")
    print(f"nas:  {config.nas_status(settings)[1]}")
    if not tables:
        print("empty. Run `cg sample` to try it, or `cg backfill` with an API key.")
        return 0
    for name, meta in sorted(tables.items()):
        print(
            f"{name:<14}{meta['rows']:>12,} rows {meta['size'] / 1e6:>9.1f} MB  "
            f"{meta['source']:<9}synced {meta['synced_at']}"
        )
    return 0


def cmd_update(settings, args) -> int:
    failed = ingest.refresh_all(settings, force=args.force)
    healthy = _print_checks(settings)
    return 1 if failed or not healthy else 0


def cmd_rates(settings, args) -> int:
    from . import rates

    try:
        if args.update:
            changed = rates.refresh(settings)
            print("rates: " + ("updated" if changed else "already up to date"))
        recent = rates.latest(settings.lake, args.days)
    except rates.RatesError as exc:
        log.error("%s", exc)
        return 1
    print(rates.describe(recent.iloc[-1]))
    if args.days > 1:
        shown = recent.dropna(axis=1, how="all")
        print()
        print(shown.to_string(index=False, float_format=lambda x: f"{x:.2f}", na_rep=""))
    return 0


def cmd_macro(settings, args) -> int:
    from . import fred

    try:
        if args.update:
            changed = fred.refresh(settings)
            print("macro: " + ("updated" if changed else "already up to date"))
        table = fred.summary(settings.lake)
    except fred.FredError as exc:
        log.error("%s", exc)
        return 1
    for r in table.to_dict("records"):
        earlier = r["a year before"]
        before = "" if earlier != earlier else f"   a year before {earlier:,.2f}"
        print(f"{r['series']:<13}{r['latest']:>14,.2f}  for {r['for']}, published "
              f"{r['published']}{before}")
        print(f"{'':<13}{r['what']} ({r['unit']}; from {r['since']})")
    print()
    print(fred.NOTICE)
    return 0


def cmd_factors(settings, args) -> int:
    from . import french

    try:
        if args.update:
            changed = french.refresh(settings, force=True)
            print("factor returns: " + ("updated" if changed else "already up to date"))
        table = french.summary(settings.lake)
    except french.FrenchError as exc:
        log.error("%s", exc)
        return 1
    a = table.attrs
    print(f"Factor returns from Kenneth French's data library: {a['days']:,} days, "
          f"{a['first']} to {a['last']}.\n")
    since = f"a year since {a['since'].year}" if a["since"] else "a year"
    print(f"{'':<8}{'':<15}{'latest year':>12}{since:>20}{'t':>7}")
    for r in table.to_dict("records"):
        print(f"{r['factor']:<8}{r['what']:<15}{r['latest year']:>12.1%}"
              f"{r['a year since']:>20.1%}{r['t']:>7.1f}")
    return 0


def cmd_short(settings, args) -> int:
    from . import finra

    try:
        if args.update:
            changed = finra.refresh(settings)
            print("short interest: " + ("updated" if changed else "already up to date"))
        info, rows = finra.summary(settings.lake, args.symbols)
    except finra.FinraError as exc:
        log.error("%s", exc)
        return 1
    print(f"Short interest from FINRA: {info['dates']} settlement dates, {info['first']} to "
          f"{info['last']}; {info['securities']:,} securities on the last.")
    for r in rows.to_dict("records"):
        cover = "" if r["days_to_cover"] != r["days_to_cover"] else \
            f", {r['days_to_cover']:.1f} days to cover"
        print(f"{r['symbol']:<7}{r['settlement']}  {int(r['short_interest']):>14,} shares short"
              f"{cover}")
    return 0


def cmd_sample(settings, args) -> int:
    ingest.load_sample(settings)
    _print_checks(settings)
    return 0


def cmd_validate(settings, args) -> int:
    return 0 if _print_checks(settings) else 1


def cmd_schedule(settings, args) -> int:
    hour, minute = (int(p) for p in args.at.split(":"))
    log.info("NAS storage: %s", config.nas_status(settings)[1])
    while True:
        now = datetime.now()
        run_at = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if run_at <= now:
            run_at += timedelta(days=1)
        log.info("next update at %s", run_at.isoformat(timespec="minutes"))
        time.sleep((run_at - now).total_seconds())
        try:
            failed = ingest.refresh_all(settings)
            healthy = _print_checks(settings)
            if failed or not healthy:
                log.error("update finished with problems: failed tables %s", failed or "none")
        except Exception:
            log.exception("update crashed; will retry at the next scheduled time")
        # Broker holdings don't depend on the update, so they sync either way.
        from .portfolio import sync

        sync.sync_all(settings.data_dir)
        # Record each tracked strategy's month-end picks, once the month has closed.
        try:
            from .research import track

            track.run(settings)
        except Exception:
            log.exception("forward tracking crashed; the month can still be recorded tomorrow")
        # Have the observatory's panel, gauges and connections ready for the day.
        try:
            from . import observatory

            observatory.daily(settings)
        except Exception:
            log.exception("the observatory's panel, gauges and connections weren't all "
                          "rebuilt; they will be when first asked for")
        # Then the favourites due today, against fresh data and holdings.
        try:
            from .ask import schedule

            schedule.run(settings)
        except Exception:
            log.exception("scheduled questions crashed; they stay due for tomorrow")
        # Once a month, last because it takes hours: the annual reports, start to finish.
        try:
            from .filings import refresh

            if refresh.due(settings.data_dir):
                log.info("the monthly filings refresh is due: running it (log in %s)",
                         settings.data_dir / "filings" / "refresh.log")
                code = refresh.in_subprocess(settings)
                if code:
                    log.error("the filings refresh stopped (exit %s): %s; it will be tried "
                              "again tomorrow", code, refresh.describe(settings.data_dir))
                else:
                    log.info("the filings refresh finished")
        except Exception:
            log.exception("the filings refresh couldn't be run; it will be tried tomorrow")


def cmd_serve_lake(settings, args) -> int:
    settings.lake.mkdir(parents=True, exist_ok=True)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(settings.lake))
    with http.server.ThreadingHTTPServer((args.host, args.port), handler) as httpd:
        log.info("serving %s read-only on http://%s:%s", settings.lake, args.host, args.port)
        httpd.serve_forever()
    return 0


def cmd_mirror(settings, args) -> int:
    updated = mirror(args.url, settings.lake)
    print("updated: " + (", ".join(updated) if updated else "nothing, already current"))
    return 0


def _strategy(args):
    from .research import strategies

    overrides = {}
    for pair in args.set:
        name, sep, value = pair.partition("=")
        if not sep:
            raise ValueError(f"--set needs NAME=VALUE, not {pair!r}")
        overrides[name.strip()] = value.strip()
    return strategies.make(args.strategy, overrides)


def _research_command(fn):
    """Report bad parameters or impossible date ranges as one line, not a traceback."""

    @functools.wraps(fn)
    def wrapper(settings, args) -> int:
        try:
            return fn(settings, args)
        except ValueError as exc:
            log.error("%s", exc)
            return 2

    return wrapper


def cmd_strategies(settings, args) -> int:
    import textwrap
    from dataclasses import fields

    from .research import strategies

    for name, (cls, params_cls) in strategies.STRATEGIES.items():
        print(f"{name}: {cls.title}")
        print(textwrap.fill(cls.description, 88, initial_indent="  ", subsequent_indent="  "))
        print("  parameters (change with --set name=value):")
        for f in fields(params_cls):
            default = ",".join(map(str, f.default)) if isinstance(f.default, tuple) else f.default
            print(f"    {f.name} = {default}")
            print(textwrap.fill(f.metadata["help"], 88, initial_indent=" " * 8,
                                subsequent_indent=" " * 8))
        print()
    return 0


@_research_command
def cmd_backtest(settings, args) -> int:
    from .research import backtest, runs
    from .research.data import Dataset

    strategy = _strategy(args)
    data = Dataset(settings.lake)
    result = backtest.run(strategy, data, start=args.start, end=args.end)
    run_id = runs.save(result, settings.data_dir, data.version)
    daily = result.daily
    print(
        f"{strategy.title}: {daily.index[0].date()} to {daily.index[-1].date()}, "
        f"{len(result.rebalances)} rebalances\n"
    )
    print(f"{'':<22}{'strategy':>10}{'SPY':>10}")
    for metric, row in result.stats.iterrows():
        cells = (backtest.format_metric(metric, row[c]) for c in ("strategy", "benchmark"))
        print(f"{metric:<22}" + "".join(f"{c:>10}" for c in cells))
    if result.quantile_summary is not None:
        print("\nWhole universe by score quintile (5 = best), equal weight, before costs:")
        for q, row in result.quantile_summary.iterrows():
            print(f"  {q:<10}{row['annualised return']:>8.1%} a year")
        print("\nInformation coefficient (rank correlation with next period's return):")
        for factor, row in result.ic_summary.iterrows():
            print(f"  {factor:<16}mean {row['mean IC']:+.3f}  t-stat {row['t-stat']:+.2f}")
    if result.confidence:
        from .research import significance

        print("\nHow sure is this?")
        for line in significance.describe(result.confidence):
            print("  " + line)
    print(f"\nsaved as run {run_id}")
    return 0


@_research_command
def cmd_screen(settings, args) -> int:
    from .research import backtest
    from .research.data import Dataset

    strategy = _strategy(args)
    data = Dataset(settings.lake)
    date, table, weights = backtest.screen(strategy, data)
    print(f"{strategy.title} as of the close on {date.date()}: {len(table)} eligible\n")
    note = strategy.status(data) if hasattr(strategy, "status") else None
    if note:
        print(note + "\n")
    columns = [c for c in strategy.display_columns if c in table.columns and c != "rank"]
    with_weights = table.assign(target=weights.reindex(table.index))
    print(with_weights.head(args.rows)[["rank", "target", *columns]].to_string(
        float_format=lambda x: f"{x:,.3f}", na_rep=""))
    extra = weights.drop(table.index, errors="ignore")
    for ticker, weight in extra.items():
        print(f"\n{ticker} (cash) target weight {weight:.1%}")
    return 0


def cmd_runs(settings, args) -> int:
    from .research import runs

    saved = runs.list_runs(settings.data_dir)
    if not saved:
        print("no saved runs yet; try `cg backtest etf-rotation`")
    for meta in saved[: args.limit]:
        stats = meta["stats"]

        def pair(metric, fmt):
            row = stats[metric]
            return f"{format(row['strategy'], fmt)} (SPY {format(row['benchmark'], fmt)})"

        print(
            f"{meta['id']}  {meta['start']} to {meta['end']}  CAGR {pair('CAGR', '.1%')}  "
            f"Sharpe {pair('Sharpe ratio', '.2f')}  code {meta['code']}"
        )
    return 0


@_research_command
def cmd_portfolio(settings, args) -> int:
    from .portfolio import db, holdings, importers, trades
    from .research.data import Dataset

    data_dir = settings.data_dir
    if args.action == "accounts":
        accounts = db.accounts(data_dir)
        print(accounts.to_string(index=False) if len(accounts) else "no accounts yet")
        return 0
    if args.action == "add-account":
        db.create_account(data_dir, args.account)
        print(f"created account {args.account!r}")
        return 0
    if args.action in ("sync", "webull-auth"):
        from .portfolio import sync
        from .portfolio.brokers import webull

        if args.action == "webull-auth":
            print("Waiting up to 5 minutes. If Webull asks, approve the request in the Webull "
                  "app: Menu > Messages > OpenAPI Notifications.")
            for account in webull.WebullConnector.from_env(data_dir, wait_seconds=300).accounts():
                print(f"access confirmed: {account.name}")
            return 0
        brokers = sync.configured_brokers()
        if not brokers:
            raise ValueError("no broker configured; set WEBULL_APP_KEY and WEBULL_APP_SECRET")
        for broker in brokers:
            for r in sync.sync_broker(data_dir, broker, days=args.days):
                skipped = ", ".join(f"{n} {kind}" for kind, n in r.skipped.items())
                print(f"{r.account}: {r.positions} positions as of {r.as_of.date()}, cash "
                      f"{'unknown' if r.cash is None else f'{r.cash:,.2f}'}, "
                      f"{r.trades_added} new and {r.trades_updated} updated trades"
                      + (f" (skipped {skipped})" if skipped else ""))
        return 0

    account = db.account_id(data_dir, args.account)
    if args.action == "import-webull":
        links = db.broker_links(data_dir)
        if account in set(links["account_id"]):
            raise ValueError("this account syncs from the broker's API; importing a CSV as "
                             "well would count its trades twice")
        parsed, skipped = importers.parse_webull_orders(Path(args.file).read_bytes())
        added, existing = db.add_trades(data_dir, account, parsed, "webull")
        print(f"{added} trades added, {existing} already imported")
        for reason, count in skipped.items():
            print(f"skipped {count}: {reason}")
        return 0
    if args.action == "snapshot":
        positions = importers.parse_holdings(Path(args.file).read_bytes())
        db.save_snapshot(data_dir, account, args.as_of, positions)
        print(f"saved {len(positions)} positions as of {args.as_of}")
        return 0

    data = Dataset(settings.lake)
    current = holdings.holdings(data, data_dir, account)
    if args.action == "holdings":
        since = current.since.date() if current.since is not None else "no snapshot"
        print(f"as of the close on {current.as_of.date()}; snapshot {since}, "
              f"{current.trades_applied} trades since\n")
        shown = current.table[["symbol", "quantity", "avg_cost", "price", "value", "weight",
                               "unrealized"]]
        print(shown.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
        print(f"\nvalue {current.value:,.2f}  realised since snapshot {current.realized:,.2f}")
        if current.unpriced:
            print(f"no price for: {', '.join(current.unpriced)}")
        return 0
    if args.action == "trade-list":
        strategy = _strategy(args)
        tl = trades.trade_list(strategy, data, current, args.cash, args.min_order)
        print(f"{strategy.title}, signal {tl.signal_date.date()}, capital {tl.capital:,.2f}\n")
        print(tl.orders[["symbol", "side", "quantity", "price", "value"]].to_string(
            index=False, float_format=lambda x: f"{x:,.2f}"))
        print(f"\nestimated cost {tl.estimated_cost:,.2f}, cash left {tl.cash_after:,.2f}")
        if len(tl.unmanaged):
            print("left alone: " + ", ".join(tl.unmanaged["symbol"]))
        if args.save:
            plan = db.save_plan(data_dir, account, tl.strategy, tl.params, tl.signal_date,
                                tl.capital, tl.orders)
            print(f"saved as plan {plan}")
        return 0
    raise ValueError(f"unknown portfolio action {args.action!r}")


def cmd_ask(settings, args) -> int:
    from .ask import agent, history, schedule, session
    from .ask.tools import Toolbox
    from .research.data import Dataset

    data_dir = settings.data_dir
    if args.history is not None:
        for e in history.entries(data_dir, limit=args.history):
            cost = "" if e["question_cost_cents"] is None else f"${e['question_cost_cents'] / 100:.2f}"
            by = "  (scheduled)" if e["scheduled"] else ""
            print(f"{e['id']:>5}  {e['asked_at'][:16].replace('T', ' ')}  {cost:>6}  "
                  f"{e['question']}{by}")
        return 0
    if args.favorites:
        favs = history.favorites(data_dir)
        if not favs:
            print("no favourites yet; save one with cg ask --save \"...\"")
        for f in favs:
            last = (f["last_asked_at"] or "never")[:16].replace("T", " ")
            print(f"{f['id']:>4}  last asked {last}  {schedule.describe(f['schedule']):<31}"
                  f"  {f['title'] or f['question']}")
        return 0
    if args.schedule:
        try:
            fid, when = int(args.schedule[0]), schedule.parse(args.schedule[1])
            history.set_schedule(data_dir, fid, when)
        except ValueError as exc:
            log.error("%s", exc)
            return 2
        print(f"favourite {fid}: {schedule.describe(when)}"
              + (" (asked after the morning update)" if when else ""))
        return 0
    if args.run_due:
        outcomes = schedule.run(settings)
        if not outcomes:
            print("nothing due")
        return 1 if any(o.status == "failed" for o in outcomes) else 0
    try:
        question = " ".join(args.question)
        if args.favorite is not None:
            question = history.favorite(data_dir, args.favorite)["question"]
        client = session.client_from_env()
        if args.setup:
            state = agent.ensure(client, data_dir)
            print(f"agent {state['agent_id']} version {state['agent_version']}, "
                  f"environment {state['environment_id']}")
            return 0
        if not question:
            raise session.AskError("ask a question, for example: cg ask \"which sector ETF has "
                                   "the best 6-month return?\"")
        asker = session.Asker(client, Toolbox(Dataset(settings.lake), settings.data_dir),
                              settings.data_dir)

        def progress(kind, detail):
            if kind == "tool":
                print(f"  [{detail}]", file=sys.stderr, flush=True)
            elif kind == "error":
                print(f"  ! {detail}", file=sys.stderr, flush=True)

        answer = asker.ask(question, args.continue_session, progress)
        if args.save:
            history.add_favorite(data_dir, question)
    except (session.AskError, ValueError) as exc:
        log.error("%s", exc)
        return 2
    print(answer.text or "(no answer)")
    for call in answer.calls:
        if call.name == "run_sql":
            print(f"\n-- {call.output.text.splitlines()[0]}\n{call.input.get('sql', '').strip()}")
    cost = "unknown" if answer.cost_cents is None else f"${answer.cost_cents / 100:.2f}"
    print(f"\n[{answer.stop_reason}; conversation cost so far {cost}; continue with "
          f"--continue {answer.session_id}]")
    return 0 if answer.stop_reason == "end_turn" else 1


def _pct(value) -> str:
    return "" if value is None or value != value else f"{value:+.1%}"


@_research_command
def cmd_track(settings, args) -> int:
    from .research import track
    from .research.data import Dataset

    data_dir = settings.data_dir
    if args.action == "add":
        overrides = {}
        for pair in args.set:
            name, sep, value = pair.partition("=")
            if not sep:
                raise ValueError(f"--set needs NAME=VALUE, not {pair!r}")
            overrides[name.strip()] = value.strip()
        from .research import strategies

        made = strategies.make(args.strategy, overrides)
        track.add(data_dir, args.name, args.strategy, strategies.params_dict(made))
        print(f"tracking {args.name}: recorded from the next month end")
        return 0
    if args.action == "stop":
        track.stop(data_dir, args.name)
        print(f"stopped {args.name}; its record so far stays")
        return 0
    track.ensure_defaults(data_dir)
    data = Dataset(settings.lake)
    if args.action == "record":
        outcomes = track.record_due(data, data_dir)
        for o in outcomes:
            print(f"{o.track:<20} {o.status:<9} {o.detail}")
        if not outcomes:
            print("no month end has closed yet in the data")
        return 1 if any(o.status == "failed" for o in outcomes) else 0
    if args.action == "show":
        rec = track.performance(data, data_dir, args.name)
        print(f"{args.name}: {rec.track['strategy']} {rec.track['params']}")
        for e in rec.entries.itertuples():
            late = f", {e.days_late} days late" if e.days_late else ""
            print(f"  {e.signal_date:%Y-%m-%d} traded {e.trade_date:%Y-%m-%d}, "
                  f"{e.positions} positions{late}")
        if len(rec.holdings):
            print("latest picks: " + ", ".join(
                f"{r.ticker} {r.weight:.0%}" for r in rec.holdings.itertuples()))
        return 0
    table = track.summary(data, data_dir)
    print(f"{'track':<20}{'since':>12}{'months':>7}{'return':>9}{'SPY':>9}{'excess':>9}"
          f"{'fwd IC':>8}")
    for r in table.itertuples():
        ic = "" if r.forward_ic != r.forward_ic else f"{r.forward_ic:.3f}"
        print(f"{r.track + ('' if r.active else ' (stopped)'):<20}{r.since or 'not yet':>12}"
              f"{r.months:>7}{_pct(r.total_return):>9}{_pct(r.spy):>9}{_pct(r.excess):>9}"
              f"{ic:>8}")
    return 0


@_research_command
def cmd_sweep(settings, args) -> int:
    from .research import sweep

    data_dir = settings.data_dir
    if args.action == "list":
        for m in sweep.list_sweeps(data_dir):
            s = m["summary"]
            print(f"{m['id']:<44}{m['variants']:>6} variants  median Sharpe "
                  f"{s['sharpe']['median']:.2f}  SPY {s['spy']['Sharpe ratio']:.2f}  "
                  f"significant {s['significant']}")
        for r in sweep.running(data_dir):
            print(f"{r['id']:<44}{r['stage']}: {r['done']:,} of {r['total']:,}")
        return 0
    if args.action == "show":
        meta, table = sweep.load(data_dir, args.id)
        for line in sweep.describe(meta):
            print(line)
        columns = [*meta["grid"], "CAGR", "Sharpe ratio", "Max drawdown", "alpha", "alpha_t",
                   "adjusted_p"]
        print(f"\nTop {args.rows} by alpha t-statistic:")
        print(table.sort_values("alpha_t", ascending=False).head(args.rows)[columns].to_string(
            float_format=lambda x: f"{x:.3f}"))
        return 0

    def progress(done, total, stage):
        print(f"\r{stage}: {done:,} of {total:,}   ", end="", file=sys.stderr, flush=True)

    grid = sweep.parse_grid(args.grid) if args.grid else None
    sweep_id = sweep.run(settings.lake, data_dir, args.strategy, grid, args.start, args.end,
                         args.workers, progress, args.preset)
    print(file=sys.stderr)
    meta, _ = sweep.load(data_dir, sweep_id)
    print(f"{meta['variants']:,} variants in {meta['seconds']:.0f} s on {meta['workers']} "
          f"workers\n")
    for line in sweep.describe(meta):
        print(line)
    print(f"\nsaved as sweep {sweep_id}")
    return 0


def _filings_trends(settings, args) -> int:
    """What the reports say over the years: read from the server's own index, so it
    works with the NAS off."""
    import textwrap

    from .filings import trends
    from .research.data import Dataset

    data_dir = settings.data_dir
    data = Dataset(settings.lake)
    known = trends.companies(data)

    def named(rows, limit=30) -> str:
        shown = [f"{r.ticker} ({r.filed:%Y-%m-%d})" for r in rows.head(limit).itertuples()]
        more = len(rows) - len(shown)
        return ", ".join(shown) + (f" and {more:,} more" if more > 0 else "")

    if args.action == "phrase" and args.quarterly:
        from .filings import quarterly

        by = quarterly.phrase(data_dir, args.text)
        print(f"\"{trends.tidy(args.text)}\" in management's discussion, quarter by quarter: "
              "each company's report of the quarter (the annual report in the quarter it is "
              "filed)")
        print(f"\n{'quarter':<9}{'companies':>10}{'using it':>10}{'share':>8}")
        for r in by.itertuples():
            print(f"{r.quarter:<9}{r.companies:>10,}{r.using:>10,}{r.share:>8.1%}")
        return 0
    if args.action == "phrase":
        found = trends.phrase(data_dir, args.text, args.section)
        for line in trends.describe_phrase(found):
            print(textwrap.fill(line, 96))
        if not found.companies:
            return 0
        print(f"\n{'year':<6}{'companies':>10}{'using it':>10}{'share':>8}")
        for r in found.by_year().itertuples():
            print(f"{r.year:<6}{r.companies:>10,}{r.using:>10,}{r.share:>8.1%}")
        sectors = found.by_sector(known["sector"])
        print(f"\nBy sector: the share using it in {sectors.attrs['year']}, and in "
              f"{sectors.attrs['before']}")
        for r in sectors.itertuples():
            print(f"  {r.sector:<26}{r.share:>7.1%}{_cell(r.share_before, '.1%'):>8}"
                  f"   of {int(r.companies):,}")
        added, dropped = found.changed()
        print("\nFirst to use it: " + named(found.first()))
        print(f"\nNew in their latest report ({len(added):,}): " + named(added))
        print(f"\nGone from their latest report ({len(dropped):,}): " + named(dropped))
        return 0
    if args.action == "kinship":
        from .filings import corpus, kinship

        if args.build:
            built = kinship.build(corpus.folder(settings), data_dir, known,
                                  lambda text: print("  " + text, flush=True))
            print(f"{built['companies']:,} companies' latest reports compared; "
                  f"{built['mentions']:,} cases of one naming another")
        held = kinship.load(data_dir)
        if args.ticker:
            for line in kinship.describe(held, args.ticker):
                print(textwrap.fill(line, 96))
                print()
            try:
                from .filings import customers

                for line in customers.describe(customers.load(data_dir), args.ticker,
                                               known["name"]):
                    print(textwrap.fill(line, 96))
                print()
            except ValueError:
                pass  # the customers haven't been worked out on this server
            found = kinship.one(held, args.ticker)
            print(f"{'reads most like':<46}{'sector':<24}{'alike':>8}")
            for r in found["peers"].itertuples():
                print(f"{(r.peer + ' ' + str(r.name))[:45]:<46}{str(r.sector)[:23]:<24}"
                      f"{r.alike:>8.2f}")
            return 0
        odd = kinship.unlike_their_sector(held)
        print(f"From {held.meta['companies']:,} companies' latest annual reports (risk "
              "factors and discussion).")
        print(f"\nReading like another sector: most of their ten closest are in it "
              f"({len(odd):,}; the first {min(len(odd), args.top)}):")
        for r in odd.head(args.top).itertuples():
            print(f"  {r.ticker:<7}{str(r.name)[:32]:<33}{str(r.sector)[:20]:<21}reads like "
                  f"{r.reads_like} ({r.reads_like_share:.0%})")
        print("\nNamed in the most other companies' reports (and in how many more by one "
              "word alone,\nwhich may mean something else):")
        for r in kinship.most_named(held, args.top).itertuples():
            print(f"  {r.names:<7}{str(r.name)[:32]:<33}{str(r.sector)[:20]:<21}"
                  f"{r.reports:>6,} reports" + (f"  (+{r.more:,})" if r.more else ""))
        print("\n`cg filings kinship TICKER` shows one company.")
        return 0
    if args.action == "customers":
        return _filings_customers(settings, args, data, known)
    if args.action == "themes" and args.build:
        built = trends.build_themes(data_dir, afresh=args.afresh)
        print(f"{built['themes']} themes from {built['passages']:,} newly said passages"
              + (", starting from the last ones" if built["start"] == "last" else ""))
    if args.action == "themes" and args.name:
        from .filings import titles

        def told(n, total, spent):
            print(f"  {n} of {total} themes asked about, ${spent:.2f} so far", flush=True)

        named = titles.name(data_dir, progress=told)
        print(f"named by {named['model']}: {named['asked']} asked about for "
              f"${named['spent_usd']:.2f}, {named['kept']} kept their earlier names, "
              f"{named['unnamed']} keep their words")
        for line in named["problems"][:10]:
            print("  " + line)
    held = trends.themes(data_dir)
    latest = held.meta["latest"]
    if args.action == "theme":
        one = trends.theme(held, args.number, known["sector"])
        row = one["row"]
        print(f"Theme {row['theme']}: {trends.label(row)}")
        if row.get("summary"):
            print(textwrap.fill(row["summary"], 96))
            print(f"(named by Claude from its passages; its distinctive words: {row['name']})")
        print(f"{row['companies']:,} companies added to it in {latest}: {row['share']:.1%} of "
              f"those whose report could be compared, against {row['usual']:.1%} on average "
              f"over the {trends.USUAL_YEARS} years before. Its peak was {row['peak']:.1%} in "
              f"{row['peak_year']}.")
        print("\n" + "  ".join(f"{r.year}: {r.share:.1%}" for r in one["years"].itertuples()))
        print(f"\nThe passages most typical of it in {latest}:")
        for e in one["examples"]:
            print(textwrap.fill(f"{e['ticker']} ({e['filed']}): {e['text'][:700]}", 96,
                                initial_indent="  ", subsequent_indent="    "))
        print(f"\nFirst to raise it in the past {trends.USUAL_YEARS} years: "
              + named(one["early"]))
        print("\nCompanies adding to it this year, by sector: " + ", ".join(
            f"{r.sector} {r.companies}" for r in one["sectors"].itertuples()))
        try:
            from .filings import quarterly

            by = quarterly.Quarters(data_dir).theme(args.number)["quarters"].tail(12)
            print("\nIn quarterly reports, the companies adding to it: " + "  ".join(
                f"{r.quarter} {r.share:.1%}" for r in by.itertuples()))
        except ValueError:
            pass  # the quarterly reports haven't been counted on this server
        return 0
    if args.quarterly:
        from .filings import quarterly

        quarters = quarterly.Quarters(data_dir)
        ranked = quarters.spreading(held, fading=args.fading).head(args.top)
        usual = ", ".join(quarters.usual_quarters())
        print(f"Risks quarterly reports added in {quarters.latest}: passages in no annual "
              "report or earlier quarterly report of the company's that year, put in the "
              f"nearest theme.\nshare: companies adding to the theme, of those filing a "
              f"quarterly report that could be compared. usual: the same quarter of the "
              f"years before ({usual}). {'Fading' if args.fading else 'Spreading'} most:\n")
        print(f"{'theme':>5}{'share':>8}{'usual':>8}{'last quarter':>14}{'companies':>11}"
              "  what its passages are about")
        for r in ranked.itertuples():
            print(f"{r.theme:>5}{r.share:>8.1%}{r.usual:>8.1%}{r.last_quarter:>14.1%}"
                  f"{r.companies:>11,}  {trends.label(r)}")
        return 0
    ranked = trends.spreading(held, fading=args.fading).head(args.top)
    print(f"Risks newly written about, grouped by meaning: {held.meta['themes']} themes from "
          f"{held.meta['passages']:,} passages that had no match in the company's report of "
          f"the year before.\nshare: companies adding to the theme in {latest}, of those whose "
          f"report could be compared. usual: the average of the {trends.USUAL_YEARS} years "
          f"before. {'Fading' if args.fading else 'Spreading'} most:\n")
    print(f"{'theme':>5}{'share':>8}{'usual':>8}{'last year':>11}{'companies':>11}{'peak':>7}"
          "  what its passages are about")
    for r in ranked.itertuples():
        print(f"{r.theme:>5}{r.share:>8.1%}{r.usual:>8.1%}{r.last_year:>11.1%}"
              f"{r.companies:>11,}{r.peak_year:>7}  {trends.label(r)}")
    if ranked["title"].isna().all():
        print("\nThe themes are named by their distinctive words: `cg filings themes --name` "
              "has Claude name them (this costs money).")
    print("\n`cg filings theme N` shows one: its years, typical passages and who raised it "
          "first.")
    return 0


def _filings_customers(settings, args, data, known) -> int:
    """Who sells to whom, from the customers annual reports name."""
    import textwrap

    import pandas as pd

    from .filings import corpus, customers

    data_dir = settings.data_dir
    if args.build:
        root = corpus.folder(settings)

        def progress(n, total):
            print(f"  {n} of {total} parts read", flush=True)

        got = customers.gather(root, data_dir, args.workers, progress)
        print(f"{got['read']:,} reports read now; {got['reports']:,} held in "
              f"{customers.folder(data_dir)}")
        built = customers.build(root, data_dir, data)
        print(f"{built['links']:,} links from {built['naming']:,} of {built['reports']:,} "
              f"reports: {built['suppliers']:,} companies naming {built['customers']:,} "
              f"customers; {built['with_share']:,} with a share of revenue")
    held = customers.load(data_dir)
    names = known["name"]
    if args.ticker:
        for line in customers.describe(held, args.ticker, names):
            print(textwrap.fill(line, 96, subsequent_indent="    "))
        found = customers.one(held, args.ticker)
        if len(found["customers"]):
            print("\nAs the latest report puts it:")
            for r in found["customers"].itertuples():
                print(textwrap.fill(f"{r.customer}: {r.sentence[:600]}", 96,
                                    initial_indent="  ", subsequent_indent="    "))
        return 0
    meta = held.meta
    print(f"From {meta['reports']:,} annual reports: {meta['naming']:,} name a large customer "
          f"the models could rank ({meta['links']:,} links, {meta['with_share']:,} with the "
          "customer's share of revenue).")
    print("\nNamed as a large customer in the most companies' latest reports:")
    for r in customers.most_named(held, args.top).itertuples():
        typical = (f", typically {r.median_share:g}% of their revenue"
                   if pd.notna(r.median_share) else "")
        print(f"  {r.customer:<7}{str(names.get(r.customer, ''))[:32]:<33}"
              f"{r.suppliers:>4} companies{typical}")
    print("\nThe most dependent: one customer's share of the company's revenue, in its latest "
          "report:")
    for r in customers.most_dependent(held, args.top).itertuples():
        print(f"  {r.ticker:<7}{str(names.get(r.ticker, ''))[:32]:<33}{r.share:>5g}%  from "
              f"{r.customer} ({str(names.get(r.customer, ''))[:30]})")
    print("\n`cg filings customers TICKER` shows one company, with the sentences.")
    return 0


def _filings_quarterly(settings, args) -> int:
    """The quarterly reports: fetch them, and what is held."""
    from .filings import corpus, edgar, quarterly
    from .research.data import Dataset

    root = corpus.folder(settings)
    if args.fetch:
        data = Dataset(settings.lake)
        universe = corpus.full_universe(data, corpus.FULL_SINCE)

        def progress(n, total, reports, size):
            print(f"  {n:,} of {total:,} companies asked; {reports:,} quarterly reports held, "
                  f"{size / 1e9:.2f} GB new", flush=True)

        client = edgar.Edgar(settings.sec_contact or "")
        got = quarterly.fetch(root, universe, client, limit=args.limit, progress=progress)
        print(f"{got['reports']:,} quarterly reports held ({got['added']:,} just added under "
              f"earlier SEC numbers); {len(got['failed'])} problems; {client.requests:,} "
              "requests to the SEC")
        for line in got["failed"][:10]:
            print("  " + line)
    data_dir = settings.data_dir
    if args.build:
        from .filings import embed

        def parts(n, total):
            print(f"  {n} of {total} parts", flush=True)

        read = quarterly.gather(root, data_dir, args.workers, parts)
        print(f"{read['read']:,} quarterly reports read now; {read['reports']:,} held",
              flush=True)
        judged = quarterly.newly_said(root, data_dir, embed.encoder(), parts)
        print(f"{judged['reports']:,} judged now: {judged['compared']:,} against an annual "
              f"report, {judged['with_risk']:,} with risk factors written out, "
              f"{judged['new']:,} passages added", flush=True)
        counted = quarterly.build_themes(data_dir)
        print(f"{counted['passages']:,} added passages counted by theme over "
              f"{counted['quarters']} quarters, to {counted['latest']}")
    held = corpus.index(quarterly.folder(root))
    print(f"quarterly reports held: {len(held):,} from {held['cik'].nunique():,} companies"
          + (f", filed {held['filed'].min()} to {held['filed'].max()}" if len(held) else ""))
    done = quarterly.status(data_dir)
    if done["text"]:
        print(f"read on this server: {done['text']['reports']:,}")
    if done["themes"]:
        print(f"risks added mid-year: {done['themes']['passages']:,} passages, counted to "
              f"{done['themes']['latest']}")
    return 0


@_research_command
def cmd_filings(settings, args) -> int:
    from .filings import changes as measures
    from .filings import corpus, edgar, study
    from .research.data import Dataset

    if args.action in ("phrase", "themes", "theme", "kinship", "customers"):
        return _filings_trends(settings, args)
    if args.action == "quarterly":
        return _filings_quarterly(settings, args)
    if args.action == "refresh":
        from .filings import refresh

        refresh.run(settings, say=lambda line: print(line, flush=True))
        print("the annual reports are up to date")
        return 0
    root = corpus.folder(settings)
    if args.action == "index":
        from .filings import trends

        def progress(n, total):
            print(f"  {n} of {total} parts", flush=True)

        built = trends.build(root, settings.data_dir, args.workers, progress, args.force)
        print(("indexed" if built["rebuilt"] else "already indexed (nothing new in the corpus)")
              + f": {built['reports']:,} reports, {built['compared']:,} with a previous year "
              f"to compare, {built['new']:,} newly said risk passages; in "
              f"{trends.folder(settings.data_dir)}")
        if built.get("unreadable"):
            print(f"{built['unreadable']:,} reports couldn't be read and are left out:")
            for line in built["problems"][:10]:
                print("  " + line)
        return 0
    if args.action == "status":
        held = corpus.index(root)
        print(f"filings folder: {root}")
        print(f"reports held: {len(held):,} from {held['cik'].nunique():,} companies, "
              f"{held['bytes'].sum() / 1e9:.2f} GB compressed"
              + (f", filed {held['filed'].min()} to {held['filed'].max()}" if len(held) else ""))
        moved = held[held["filer"] != held["cik"]]
        if len(moved):
            print(f"of them filed under an earlier SEC number: {len(moved):,}, by "
                  f"{moved['cik'].nunique():,} companies")
        try:
            data = Dataset(settings.lake)
            got = corpus.coverage(root, corpus.full_universe(data, corpus.FULL_SINCE),
                                  corpus.annual_dates(data, corpus.FULL_SINCE))
            if got["known"]:
                print(f"annual filings the fundamentals know of since {corpus.FULL_SINCE[:4]}: "
                      f"{got['known']:,}; held {got['held']:,} ({got['held'] / got['known']:.1%}); "
                      f"{got['unread']:,} more are of a kind that isn't read (20-F, 40-F, "
                      "10-KSB). The rest are mostly figures from a prospectus, before the "
                      "company's first annual report.")
        except Exception as exc:  # no lake here, or no fundamentals in it
            print(f"annual filings known to the fundamentals: not counted ({exc})")
        try:
            table = corpus.changes(settings.data_dir)
            print(f"measured: {len(table):,} reports, {int(table['risk_cosine'].notna().sum()):,} "
                  "with a previous year's risk section to compare")
        except ValueError as exc:
            print(f"measured: {exc}")
        print("SEC contact (CG_SEC_CONTACT): " + ("set" if settings.sec_contact else "not set"))
        from .filings import refresh, titles

        print(refresh.describe(settings.data_dir))
        named = titles.status(settings.data_dir)
        if named:
            print(f"theme titles: {named['asked'] + named['kept']} of "
                  f"{named['asked'] + named['kept'] + named['unnamed']} themes titled, by "
                  f"{named['model']}; the last naming cost ${named['spent_usd']:.2f}")
        from .filings import customers

        try:
            meta = customers.load(settings.data_dir).meta
            print(f"customers named: {meta['links']:,} links from {meta['naming']:,} of "
                  f"{meta['reports']:,} reports, built {meta['built_at'][:16]}")
        except ValueError as exc:
            print(f"customers named: {exc}")
        from .filings import quarterly

        held_quarters = corpus.index(quarterly.folder(root))
        counted = quarterly.status(settings.data_dir)["themes"]
        print(f"quarterly reports held: {len(held_quarters):,}"
              + (f"; risks they added counted by theme to {counted['latest']}" if counted
                 else "; not yet read on this server (`cg filings quarterly --build`)"))
        return 0
    data = Dataset(settings.lake)
    if args.action == "fetch":
        if args.universe == "pilot":
            since = args.since or corpus.REPORTS_SINCE
            universe = corpus.pilot_universe(data)
            which = f"in the S&P 500 at some time since {corpus.PILOT_SINCE[:4]}"
        else:
            since = args.since or corpus.FULL_SINCE
            universe = corpus.full_universe(data, since)
            which = (f"worth ${corpus.FULL_MIN_MCAP:,.0f}M or more at some time since "
                     f"{since[:4]}")
        since = datetime.strptime(since, "%Y-%m-%d").date().isoformat()  # or a ValueError
        try:
            client = edgar.Edgar(settings.sec_contact or "")
        except edgar.EdgarError as exc:
            raise ValueError(str(exc)) from None
        print(f"{len(universe):,} companies {which}; annual reports since "
              f"{since}; into {root}", flush=True)

        def progress(n, total, reports, size):
            print(f"  {n:,} of {total:,} companies, {reports:,} reports held, "
                  f"{size / 1e9:.2f} GB new", flush=True)

        try:
            done = corpus.fetch(root, universe, client, since, limit=args.limit,
                                progress=progress,
                                relist_days=0 if args.again else corpus.RELIST_DAYS)
        except edgar.EdgarError as exc:
            raise ValueError(str(exc)) from None
        print(f"{done['reports']:,} reports held after {client.requests:,} requests; "
              f"{len(done['failed'])} problems")
        for line in done["failed"][:10]:
            print("  " + line[:200])
        if args.limit is None:
            # And the reports a company filed before it took the SEC number it has now.
            annual = corpus.annual_dates(data, since)
            asked = client.requests
            try:
                mended = corpus.mend(root, universe, annual, client, since, progress=progress)
            except edgar.EdgarError as exc:
                raise ValueError(str(exc)) from None
            found = mended["found"]
            print(f"{len(found):,} earlier SEC numbers found for {found['cik'].nunique():,} "
                  f"companies; {mended['added']:,} of their reports added after "
                  f"{client.requests - asked:,} requests; {len(mended['failed'])} problems")
            if mended["renamed"]:
                print(f"{mended['renamed']:,} reports given their company's ticker of today")
            for line in mended["failed"][:10]:
                print("  " + line[:200])
        return 0
    if args.action == "embed":
        from .filings import embed

        def progress(n, total):
            print(f"  {n:,} of {total:,} companies", flush=True)

        table = embed.run(root, embed.encoder(args.model, args.device), progress)
        print(f"{len(table):,} reports embedded, {int(table['risk_semantic'].notna().sum()):,} "
              f"with a previous year to compare; saved to {root / 'semantic.parquet'}")
        for line in table.attrs.get("unread", [])[:10]:
            print("  couldn't be read: " + line)
        print(table[["risk_semantic", "risk_new_share", "risk_dropped_share"]].describe()
              .loc[["count", "mean", "25%", "50%", "75%"]]
              .to_string(float_format=lambda x: f"{x:.3f}"))
        return 0
    if args.action == "measure":
        def progress(n, total):
            print(f"  {n:,} of {total:,} companies", flush=True)

        table = corpus.measure(root, settings.data_dir, args.workers, progress)
        errors = int(table["error"].notna().sum())
        print(f"{len(table):,} reports measured, {int(table['risk_cosine'].notna().sum()):,} "
              f"with a previous year's risk section; {errors} couldn't be read")
        print(table[list(measures.MEASURES)].describe().loc[["count", "mean", "25%", "50%", "75%"]]
              .to_string(float_format=lambda x: f"{x:.3f}"))
        return 0
    table = corpus.changes(settings.data_dir)
    usual = ["risk_cosine", "sim_cosine", "mdna_cosine", "risk_jaccard",
             *[m for m in measures.SEMANTIC if m in table and table[m].notna().any()]]
    for measure in args.measure or usual:
        if args.by_size:
            print(f"\n{measure}: the gap between the least and most changed fifths, by the "
                  "companies' market value at the time")
            print(study.by_size(data, table, measure).to_string(
                index=False, float_format=lambda x: f"{x:.3f}"))
            continue
        result = study.study(data, table, measure, args.min_mcap or None)
        print(f"\n{measure}: fifths of companies by how similar the report was to the year "
              f"before, {result.attrs['from']:%Y-%m} to {result.attrs['to']:%Y-%m}")
        print(result.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return 0


@_research_command
def cmd_flags(settings, args) -> int:
    from .research import flags
    from .research.data import Dataset

    data = Dataset(settings.lake)
    if args.action == "study":
        from .ml import redflags

        model = None if args.model == "none" else args.model
        stocks = redflags.frame(data, model)
        sizes = [("all ranked stocks", None, None)]
        if args.by_size:
            sizes += [("under $2bn", None, 2000.0), ("$2bn and over", 2000.0, None)]
        for label, low, high in sizes:
            result = redflags.study(data, model, low, high, stocks)
            a = result.attrs
            print(f"\nRed flags among {label}, {a['from']:%Y-%m} to {a['to']:%Y-%m} (about "
                  f"{a['stocks']:,.0f} a month). Next month's return, a year: less the "
                  "average stock's, and less that of stocks the "
                  f"{model or 'model'} model scored alike.\n")
            print(f"{'':<24}{'stocks a month':>15}{'share':>8}{'excess':>9}{'t':>7}"
                  f"{'scored alike':>14}{'t':>7}")
            for kind in (True, False):
                if not kind:
                    print("tested with them, not warnings:")
                for r in result[result["warning"] == kind].to_dict("records"):
                    def cell(value, fmt):
                        return "" if value != value else format(value, fmt)

                    print(f"{r['flag']:<24}{r['stocks a month']:>15.0f}{r['share']:>8.1%}"
                          f"{cell(r['excess a year'], '.1%'):>9}{cell(r['t'], '.1f'):>7}"
                          f"{cell(r['against stocks scored alike'], '.1%'):>14}"
                          f"{cell(r['t alike'], '.1f'):>7}")
        return 0
    date = data.calendar[-1]
    first = flags.coverage(data)
    if first is None or date < first:
        print("no red flags on record: they need a year of 8-K filings in the events table")
        return 1
    table = flags.table(data, [date])
    print(f"Red flags in force at the close on {date.date()} (from the past year's filings):")
    def count(label, n, note=""):
        print(f"  {label:<24}{n:>6,} {'company' if n == 1 else 'companies'}{note}")

    for name in flags.COLUMNS:
        count(flags.LABELS[name], int(table[name].sum()),
              "" if name in flags.WARNINGS else "  (not a warning)")
    count("two or more warnings", int((table["warnings"] >= 2).sum()))
    warned = flags.latest(data, date)
    for ticker in [t.upper() for t in args.tickers]:
        print(f"{ticker}: {warned.get(ticker) or 'no warnings'}")
    return 0


def _cell(value, fmt: str) -> str:
    return "" if value is None or value != value else format(value, fmt)


def _print_study(result, lines) -> None:
    import textwrap

    spec = result.spec
    print(f"Condition: {spec.condition.strip()}"
          + (f"\nAmong:     {spec.among.strip()}" if spec.among.strip() else "")
          + ("\nCounted only in the month a stock starts to meet it." if spec.entered else ""))
    for line in lines:
        print()
        print(textwrap.fill(line, 96))
    print(f"\n{'after':<11}{'months':>7}{'stocks':>8}{'met it':>9}{'the rest':>10}{'gap':>9}"
          f"{'t':>7}{'comparable':>12}{'t':>7}{'scored alike':>14}{'t':>7}")
    for r in result.horizons.to_dict("records"):
        label = "1 month" if r["horizon"] == 1 else f"{r['horizon']} months"
        print(f"{label:<11}{r['months']:>7}{_cell(r['stocks'], '.0f'):>8}"
              f"{_cell(r['met_return'], '.1%'):>9}{_cell(r['rest_return'], '.1%'):>10}"
              f"{_cell(r['gap'], '+.1%'):>9}{_cell(r['t'], '.1f'):>7}"
              f"{_cell(r['comparable'], '+.1%'):>12}{_cell(r['comparable_t'], '.1f'):>7}"
              f"{_cell(r['alike'], '+.1%'):>14}{_cell(r['alike_t'], '.1f'):>7}")
    print("Returns and gaps are a year. Comparable: stocks of the same sector and size that "
          "didn't meet it.")
    over = "month" if spec.horizon == 1 else f"{spec.horizon} months"
    print(f"\nBy company size, over the next {over}:")
    print(f"{'':<16}{'months':>7}{'stocks':>8}{'gap':>9}{'t':>7}{'scored alike':>14}{'t':>7}")
    for r in result.sizes.to_dict("records"):
        print(f"{r['size']:<16}{r['months']:>7}{_cell(r['stocks'], '.0f'):>8}"
              f"{_cell(r['gap'], '+.1%'):>9}{_cell(r['t'], '.1f'):>7}"
              f"{_cell(r['alike'], '+.1%'):>14}{_cell(r['alike_t'], '.1f'):>7}")
    if len(result.latest):
        shown = result.latest["ticker"].head(40)
        more = len(result.latest) - len(shown)
        print(f"\nMeeting it at {result.summary['latest']}, largest first: "
              + ", ".join(shown) + (f" and {more} more" if more else ""))


@_research_command
def cmd_study(settings, args) -> int:
    from .observatory import expression, findings, measures, study
    from .research.data import Dataset

    data = Dataset(settings.lake)
    if args.action == "refresh":
        measures.refresh(data, settings.data_dir, force=True)
        panel = measures.panel(data, settings.data_dir)
        print(f"panel rebuilt: {panel.meta['rows']:,} stock-months, {panel.meta['months']} "
              f"month ends from {panel.meta['from']} to {panel.meta['to']}")
        return 0
    panel = measures.panel(data, settings.data_dir)
    if args.action == "measures":
        known, covered = measures.catalogue(), panel.coverage()
        print("What a condition can use. Each is as known at the month end; a stock with "
              "no value doesn't meet a condition on it.")
        for section, names in measures.SECTIONS.items():
            print(f"\n{section}")
            for name in names:
                since = f"  (from {covered[name][:7]})" if name in covered else "  (no values)"
                print(f"  {name:<22}{known[name]}{since}")
        print("\nFunctions")
        for text in expression.FUNCTIONS.values():
            print(f"  {text}")
        print('\nJoin comparisons with and, or, not. 20% means 0.2. Example:\n'
              '  cg study run "shi_ratio > 10% and pct(mom_12_1) < 0.2"')
        return 0
    if not args.condition:
        raise ValueError('give a condition, such as: cg study run "shi_ratio > 0.2"')
    spec = study.Spec(args.condition, args.among or "", args.entered, args.horizon,
                      args.since, args.until)
    result = study.run(panel, spec)
    looks = findings.note_look(settings.data_dir, result, "cli")
    _print_study(result, study.describe(result, looks))
    if args.save:
        findings.save(settings.data_dir, args.save, args.note or "", result)
        print(f"\nrecorded as the finding {args.save!r}: `cg findings show` follows it from "
              "here on")
    return 0


def _print_gauges(rows, known, sector: bool = False) -> None:
    from .observatory import gauges

    lead = f"{'sector':<24}" if sector else ""
    print(f"  {lead}{'gauge':<40}{'now':>10}{'above':>7}{'of months':>11}{'3 months ago':>14}"
          f"{'a year ago':>12}")
    for r in rows.to_dict("records"):
        g = known[r["gauge"]]
        lead = f"{r['sector']:<24}" if sector else ""
        print(f"  {lead}{r['title'][:39]:<40}{gauges.show(g, r['latest']):>10}"
              f"{r['percentile']:>7.0%}{r['months'] - 1:>11}"
              f"{gauges.show(g, r['ago_3m']):>14}{gauges.show(g, r['ago_12m']):>12}"
              + ("  (stale)" if r["stale"] else ""))


@_research_command
def cmd_market(settings, args) -> int:
    import textwrap

    from .observatory import gauges
    from .research.data import Dataset

    if args.action == "list":
        for group in gauges.GROUPS:
            print(f"\n{group}")
            for g in gauges.GAUGES:
                if g.group == group:
                    print(f"  {g.name:<24}{g.title}: {g.meaning}"
                          + (" (also by sector)" if g.sectors else ""))
        return 0
    held = gauges.load(Dataset(settings.lake, memoize=True), settings.data_dir)
    if args.action == "show":
        if not args.name:
            raise ValueError("which gauge? cg market show NAME [--sector SECTOR]; "
                             "`cg market list` names them")
        for line in gauges.describe(held, args.name, args.sector):
            print(textwrap.fill(line, 96))
            print()
        series = gauges.history(held, args.name, args.sector).tail(13)
        g = gauges.BY_NAME[args.name]
        print("Latest readings: " + ", ".join(f"{d:%Y-%m} {gauges.show(g, v)}"
                                              for d, v in series.items()))
        return 0
    table = gauges.table(held)
    print(f"The market at the close on {held.through.date()}: each reading against its own "
          "history.\nabove: the share of earlier months it is higher than.")
    odd = table[table["unusual"]].sort_values("far", ascending=False)
    print(f"\nFurthest from normal (the top or bottom twentieth of at least "
          f"{gauges.MIN_HISTORY} months):")
    if odd.empty:
        print("  nothing: every gauge is within its usual range")
    else:
        _print_gauges(odd, gauges.BY_NAME)
    sectors = gauges.sector_table(held)
    odd = sectors[sectors["unusual"]].sort_values("far", ascending=False).head(args.top)
    if len(odd):
        print(f"\nSectors furthest from their own normal (the first {len(odd)}):")
        _print_gauges(odd, gauges.BY_NAME, sector=True)
    for group in gauges.GROUPS:
        rows = table[table["group"] == group]
        if len(rows):
            print(f"\n{group}")
            _print_gauges(rows, gauges.BY_NAME)
    print("\n`cg market show NAME [--sector SECTOR]` gives one gauge's history and what "
          "followed readings like today's.")
    return 0


@_research_command
def cmd_company(settings, args) -> int:
    import textwrap

    import pandas as pd

    from . import company
    from .research.data import Dataset

    data = Dataset(settings.lake)
    for line in company.describe(data, args.ticker):
        print(textwrap.fill(line, 96))
    years = company.annual(data, args.ticker)
    if len(years):
        print(f"\n{'year to':<9}{'revenue':>10}{'growth':>8}{'gross':>8}{'operating':>11}"
              f"{'fcf':>8}{'roic':>8}{'net debt':>10}{'shares':>8}")
        print(f"{'':<17}{'':>10}{'margin':>8}{'margin':>11}{'margin':>8}")

        def pct(value):
            return f"{value:.1%}" if pd.notna(value) else "-"

        for r in years.itertuples():
            print(f"{r.period:%Y-%m}  {company.money(r.revenue):>10}{pct(r.revenue_growth):>8}"
                  f"{pct(r.gross_margin):>8}{pct(r.operating_margin):>11}{pct(r.fcf_margin):>8}"
                  f"{pct(r.roic):>8}{company.money(r.net_debt):>10}{pct(r.share_change):>8}")
        if years["converted"].any():
            print("Reported in another currency, converted to USD at each year's rate.")
    _, summary = company.valuation(data, args.ticker)
    if len(summary):
        print(f"\n{'':<11}{'now':>8}{'median':>8}{'low':>8}{'high':>8}   "
              f"{'higher than on':>15}{'higher than':>13}")
        print(f"{'':<43}{'days in 10 years':>18}{'stocks today':>13}")
        for r in summary.itertuples():
            def num(value):
                return f"{value:,.1f}" if pd.notna(value) else "-"

            print(f"{r.label:<11}{num(r.now):>8}{num(r.median):>8}{num(r.low):>8}{num(r.high):>8}"
                  f"{(f'{r.own:.0%}' if pd.notna(r.own) else '-'):>18}"
                  f"{(f'{r.market:.0%}' if pd.notna(r.market) else '-'):>13}")
        print("low and high: the 10th and 90th percentiles of its past ten years. A ratio "
              "below zero (losses) isn't meaningful and is left out.")
    if company.identity(data, args.ticker)["kind"] == "stock":
        _company_implied(data, args.ticker)
        held = _company_sources(settings, data)
        _company_peers(data, args.ticker, held)
        _company_signals(settings, data, args.ticker)
        _company_reports(settings, args.ticker)
        _company_connections(data, args.ticker, held)
    return 0


def _company_sources(settings, data) -> dict:
    """What moves with what, who reads alike and names whom, and who sells to whom:
    each loaded once (what moves with what is worked out first if stale, as `cg links`
    does), or the reason it can't be."""
    from .filings import customers, kinship
    from .observatory import links

    held = {}
    for name, load in (("moves", lambda: links.load(data, settings.data_dir)),
                       ("kin", lambda: kinship.load(settings.data_dir)),
                       ("cust", lambda: customers.load(settings.data_dir))):
        try:
            held[name] = load()
        except ValueError as exc:
            held[name] = exc
    return held


def _sentence(exc: Exception) -> str:
    text = str(exc)
    return text[:1].upper() + text[1:] + ("" if text.endswith(".") else ".")


def _company_implied(data, ticker: str) -> None:
    import textwrap

    from . import company

    found = company.implied(data, ticker)
    print("\nWhat the price assumes")
    for line in company.describe_implied(found):
        print(textwrap.fill(line, 96, subsequent_indent="  "))
    if not found or "grid" not in found:
        return
    grid = found["grid"]
    print("\nRevenue growth a year for ten years the price needs, by cash margin and the "
          "rate each year is discounted at")
    print(f"{'cash margin':<20}" + "".join(f"{f'at {r:.1%}':>12}" for r in grid.columns))
    for margin, row in grid.iterrows():
        label = f"{margin:.1%}" + ("  its usual" if margin == round(found["margin"], 4) else "")
        print(f"{label:<20}" + "".join(f"{company.growth_text(g):>12}" for g in row))
    base = found["base"]
    if base and base["reporting"]:
        spread = "; ".join(f"{r.grew} {r.share:.0%}" for r in base["spread"].itertuples())
        print(textwrap.fill(
            f"How fast companies with revenue of {company.band_name(base['low'], base['high'])} "
            f"went on to grow it a year over {base['years']} years: {spread}.", 96,
            subsequent_indent="  "))


def _company_peers(data, ticker: str, held: dict) -> None:
    import textwrap

    from . import company

    def usable(name):
        return None if isinstance(held[name], Exception) else held[name]

    found = company.among_peers(data, ticker, usable("kin"), usable("cust"), usable("moves"))
    print("\nAgainst its peers")
    for line in company.describe_peers(found):
        print(textwrap.fill(line, 96, subsequent_indent="  "))
    if found["peers"].empty:
        return
    columns = ("revenue_growth", "operating_margin", "roic", "pe", "evebitda", "ps",
               "return_1y")
    heads = ("growth", "op. margin", "roic", "P/E", "EV/EBITDA", "P/S", "1 year")
    print(f"\n{'':<8}{'market value':>13}" + "".join(f"{h:>11}" for h in heads))
    rows = [(ticker.upper(), found["me"]), ("median", found["median"])]
    rows += [(r["ticker"], r) for r in found["peers"].to_dict("records")]
    for label, r in rows:
        print(f"{label:<8}{company.shown('marketcap', r['marketcap']):>13}"
              + "".join(f"{company.shown(c, r[c]):>11}" for c in columns))


def _company_connections(data, ticker: str, held: dict) -> None:
    import textwrap

    from .filings import customers, kinship, trends
    from .observatory import links

    print("\nWhom it is connected to")
    lines = []
    for name, say in (("moves", lambda h: links.describe(h, ticker)),
                      ("kin", lambda h: kinship.describe(h, ticker)),
                      ("cust", lambda h: customers.describe(h, ticker,
                                                            trends.companies(data)["name"]))):
        try:
            if isinstance(held[name], Exception):
                raise held[name]
            lines += say(held[name])
        except ValueError as exc:  # not worked out here, or not among those it covers
            lines.append(_sentence(exc))
    for line in lines:
        print(textwrap.fill(line, 96, subsequent_indent="  "))


def _company_reports(settings, ticker: str) -> None:
    import textwrap

    from . import company

    found = company.reports(settings.data_dir, ticker)
    print("\nWhat its reports newly say")
    for line in company.describe_reports(found):
        print(textwrap.fill(line, 96))
    if found is None:
        return
    for label, rows in (("Least like anything before, in the annual report", found["new"]),
                        ("Added by its quarterly reports, newest first", found["quarterly"])):
        if rows is None or rows.empty:
            continue
        print(f"\n{label}:")
        for r in rows.head(3).itertuples():
            head = f"{r.filed:%Y-%m-%d} " + (f"[{r.label}] " if r.label else "")
            print(textwrap.fill(head + f"(closest {r.closest:.2f}) " + " ".join(r.text.split()),
                                96, initial_indent="  ", subsequent_indent="    ",
                                max_lines=5, placeholder=" ..."))


def _company_signals(settings, data, ticker: str) -> None:
    import sys
    import textwrap

    import pandas as pd

    from . import company
    from .observatory import measures

    if measures.ready(data, settings.data_dir) is None:
        print("\n(preparing the measures for every stock and month end: a minute or two, "
              "once a day)", file=sys.stderr, flush=True)
    table = company.signals(measures.panel(data, settings.data_dir), ticker)
    print("\nWhat the signals say")
    for line in company.describe_signals(table):
        print(textwrap.fill(line, 96))
    if table is None:
        return
    day, before = table.attrs["date"], table.attrs["before"]
    dates = [day] + ([before] if before is not None else [])
    print("\n" + f"{'':<52}" + "".join(f"{f'{d:%Y-%m-%d}':>24}" for d in dates))
    print(f"{'':<52}" + f"{'value':>11}{'higher than':>13}" * len(dates))

    def rank(value):
        return f"{value:.0%}" if pd.notna(value) else "-"

    def shortened(text, width=48):
        return text if len(text) <= width else text[:width - 3].rstrip(" ,(") + "..."

    section = None
    for r in table.itertuples():
        if r.section != section:
            section = r.section
            print(section)
        line = f"  {r.measure:<22}{shortened(r.what, 27):<28}"
        line += f"{company._figure(r.value):>11}{rank(r.rank):>13}"
        if before is not None:
            line += f"{company._figure(r.value_before):>11}{rank(r.rank_before):>13}"
        print(line)
    print(f"higher than: the share of the {table.attrs['stocks']:,} stocks the models rank with "
          "a lower value. cg study measures says what each measure is.")


@_research_command
def cmd_links(settings, args) -> int:
    import textwrap

    from .observatory import links
    from .research.data import Dataset

    held = links.load(Dataset(settings.lake, memoize=True), settings.data_dir)
    meta = held.meta
    if args.action == "show":
        if not args.name:
            raise ValueError("which stock? cg links show TICKER")
        for line in links.describe(held, args.name):
            print(textwrap.fill(line, 96))
            print()
        found = links.one(held, args.name)
        print(f"{'closest company':<44}{'sector':<24}{'correlation':>12}")
        for r in found["peers"].itertuples():
            print(f"{(r.ticker + ' ' + str(r.name))[:43]:<44}{str(r.sector)[:23]:<24}"
                  f"{r.correlation:>12.2f}")
        return 0
    if args.action == "driver":
        if not args.name:
            raise ValueError("which? cg links driver " + " | ".join(links.DRIVERS))
        up, down = links.most(held, args.name)
        for label, rows in (("Rose with it most", up), ("Fell with it most", down)):
            print(f"\n{label}: a typical week's rise in {links.DRIVERS[args.name][0].lower()} "
                  "went with")
            for r in rows.itertuples():
                print(f"  {r.ticker:<7}{str(r.name)[:34]:<35}{str(r.sector)[:22]:<23}"
                      f"{r.effect:>+8.1%}  (t {r.t:.1f})")
        return 0
    stocks = held.stocks
    print(f"Connections among the {len(stocks):,} stocks ranked at {meta['through']}: the past "
          f"{meta['days']} trading days, the market's part taken out.")
    unlike = stocks[stocks["unlike"]].sort_values("marketcap", ascending=False)
    print(f"\nTrading unlike their own sector ({len(unlike):,}; the largest):")
    for r in unlike.head(args.top).itertuples():
        print(f"  {r.ticker:<7}{str(r.name)[:30]:<31}{str(r.sector)[:20]:<21}trades like "
              f"{r.like} ({r.like_fit:.2f} against {_cell(r.own_fit, '.2f')})")
    changed = stocks[stocks["changed"]].sort_values("marketcap", ascending=False)
    print(f"\nTrading like a different sector from a year ago ({len(changed):,}; the largest):")
    for r in changed.head(args.top).itertuples():
        print(f"  {r.ticker:<7}{str(r.name)[:30]:<31}{r.like_before} then, {r.like} now")
    print(f"\nGroups that move as one (the tightest of {len(held.groups)}):")
    for r in held.groups.head(args.top).itertuples():
        print(f"  {r.stocks:>4} stocks, {r.sector_share:.0%} {r.sector}: {r.industries}. "
              f"{r.largest}")
    table = links.sector_responses(held)
    order = [d for d in links.DRIVERS if d in table.columns]
    if order:
        print(f"\nWhat went with a typical week's rise in each, over {meta['weeks']} weeks "
              "(blank: not told from chance):")
        print(f"  {'':<24}" + "".join(f"{links.DRIVERS[d][0][:13]:>15}" for d in order))
        for r in table.to_dict("records"):
            cells = "".join(
                f"{(format(r[d], '+.1%') if abs(r['t_' + d]) >= 2 else ''):>15}" for d in order)
            print(f"  {r['sector'][:23]:<24}{cells}")
    print("\n`cg links show TICKER` gives one stock; `cg links driver oil` the stocks that "
          "respond most.")
    return 0


@_research_command
def cmd_scan(settings, args) -> int:
    import textwrap

    from .observatory import findings, scan
    from .research.data import Dataset

    data_dir = settings.data_dir
    if args.run:
        summary, new = scan.record(Dataset(settings.lake, memoize=True), data_dir)
        print(f"scanned with data through {summary['through']}; {new} relations are new to "
              "the record\n")
    held = scan.load(data_dir)
    s = held.summary
    print(f"The scan of {s['ran_at'][:10]}, data through {s['through']}. To pass, a relation "
          f"needs a t of {s['rule']['found']} in the first half of its months and, with the "
          f"same sign, {s['rule']['confirmed']} in the second.\n")
    print(textwrap.fill("One thing before another. "
                        + scan.verdict(s["leads"], "pairs of a gauge and what followed"), 96))
    table = (held.leads.reindex(held.leads["t"].abs().sort_values(ascending=False).index)
             if args.all else scan.passed(held.leads)).head(args.top)
    if len(table):
        print(f"\n{'t: first':>9}{'second':>8}{'all':>7}{'after high':>12}{'after low':>11}"
              f"{'months':>8}  what")
        for r in table.itertuples():
            print(f"{r.t_first:>9.1f}{r.t_second:>8.1f}{r.t:>7.1f}{r.after_high:>12.1%}"
                  f"{r.after_low:>11.1%}{r.months:>8}  {r.leads}  ->  {r.follows}")
    print()
    print(textwrap.fill("Where an input pays. "
                        + scan.verdict(s["where"], "pairs of an input and a split"), 96))
    table = (held.where.reindex(held.where["t"].abs().sort_values(ascending=False).index)
             if args.all else scan.passed(held.where)).head(args.top)
    if len(table):
        print(f"\n{'t: first':>9}{'second':>8}{'all':>7}{'gap, low':>10}{'gap, high':>11}"
              f"{'months':>8}  input, split on")
        for r in table.itertuples():
            print(f"{r.t_first:>9.1f}{r.t_second:>8.1f}{r.t:>7.1f}{r.gap_low:>10.1%}"
                  f"{r.gap_high:>11.1%}{r.months:>8}  {r.input}, {r.split_on}")
    if len(held.shapes):
        print("\nWhat the model learned about each input alone: where it places stocks "
              "(0 worst, 1 best) from the input's lowest tenth to its highest.")
        for r in held.shapes.head(args.top).to_dict("records"):
            tenths = " ".join(f"{r[f'd{k}']:.2f}" for k in range(1, 11))
            print(f"  {r['input']:<22}likes {r['likes']:<11}{tenths}")
    kept = findings.relations(data_dir)
    if len(kept):
        print(f"\nRelations on record ({len(kept)}; the first {min(len(kept), args.top)}): "
              "found, and how they have fared in the scans since")
        for r in kept.head(args.top).itertuples():
            print(f"  {r.found_at[:10]}  passed {r.passed} of {r.scans} scans"
                  f"{'' if r.passing else ' (not the last)'}  {r.what}")
    return 0


@_research_command
def cmd_findings(settings, args) -> int:
    import textwrap

    from .observatory import findings, measures, study
    from .research.data import Dataset

    data_dir = settings.data_dir
    if args.action == "looks":
        table = findings.looks(data_dir, args.limit)
        print(f"{findings.looks_since_last(data_dir)} different conditions looked at since "
              "the last finding. The latest:")
        for r in table.to_dict("records"):
            print(f"  {r['looked_at'][:16]}  {r['source']:<5}{_cell(r['gap'], '+.1%'):>8}"
                  f"{_cell(r['t'], '.1f'):>6}  {r['condition']}"
                  + (f"  [among {r['among']}]" if r["among"] else "")
                  + ("  [entered]" if r["entered"] else ""))
        return 0
    if args.action == "drop":
        if not args.name:
            raise ValueError("which finding? cg findings drop NAME")
        findings.drop(data_dir, args.name)
        print(f"dropped {args.name}; it stays in the record, marked as dropped")
        return 0
    panel = measures.panel(Dataset(settings.lake), data_dir)
    if args.action == "show":
        if not args.name:
            raise ValueError("which finding? cg findings show NAME")
        found = findings.finding(data_dir, args.name)
        was = found["result"]["summary"]
        print(f"{found['name']}" + ("" if found["active"] else " (dropped)")
              + f": found {found['found_at'][:10]} with data through {found['seen_through']}, "
              f"the best of {found['looks']} condition"
              f"{'' if found['looks'] == 1 else 's'} looked at.")
        if found["note"]:
            print(textwrap.fill(found["note"], 96))
        print(f"Condition: {found['condition']}"
              + (f"\nAmong:     {found['among']}" if found["among"] else ""))
        print(f"\nWhen found: {_cell(was['gap'], '+.1%')} a year against the rest over "
              f"{was['months']} months (t {_cell(was['t'], '.1f')}).")
        after = findings.since_found(panel, found)
        if after is None:
            print("Since found: no month end yet.")
        else:
            print("\nSince found (month ends after that close only):")
            _print_study(after, study.describe(after))
        return 0
    table = findings.summary(panel, data_dir)
    if table.empty:
        print('No findings recorded yet. Record one with: cg study run "CONDITION" --save NAME')
        return 0
    print(f"{'finding':<28}{'found':>11}{'looks':>6}{'months':>7}{'gap':>8}{'t':>6}"
          f"{'  since: months':>16}{'gap':>8}{'t':>6}{'  now':>6}")
    for r in table.to_dict("records"):
        name = r["finding"] + ("" if r["active"] else " (dropped)")
        print(f"{name:<28}{r['found']:>11}{r['looks']:>6}{r['months']:>7}"
              f"{_cell(r['gap'], '+.1%'):>8}{_cell(r['t'], '.1f'):>6}{r['months_since']:>16}"
              f"{_cell(r['gap_since'], '+.1%'):>8}{_cell(r['t_since'], '.1f'):>6}"
              f"{_cell(r['meeting_now'], '.0f'):>6}")
    print("gap: the return of stocks meeting the condition less the rest's, a year, at each "
          "finding's own horizon. since: on month ends after it was found.")
    return 0


def _print_ml_scores(report: dict, key: str) -> None:
    print(f"{'':<36}{'months':>7}{'mean IC':>9}{'t-stat':>8}{'IC > 0':>8}"
          f"{'best-worst':>12}{'best-avg':>10}")
    for m in report["models"].values():
        e = m.get(key) or {}
        if not e.get("months"):
            print(f"{m['title']:<36}{0:>7}")
            continue
        t = "" if e["ic_t_stat"] is None else f"{e['ic_t_stat']:.2f}"
        print(f"{m['title']:<36}{e['months']:>7}{e['mean_ic']:>9.3f}{t:>8}"
              f"{e['months_ic_positive']:>8.0%}{e['top_minus_bottom_a_year']:>12.1%}"
              f"{e['top_minus_average_a_year']:>10.1%}")


def _print_ml_ablation(group: str, a: dict) -> None:
    t = "" if a["gain_t"] is None else f", t {a['gain_t']:.1f}"
    verb = "add" if a.get("used", True) else "would add (on trial: the models don't use them)"
    months = a.get("horizon_months", 1)
    over = "" if months == 1 else f" ranking {months}-month returns"
    print(f"\nWhat the {group} signals {verb} to {a['model']}{over}, {a['months']} months from "
          f"{a['from']}: mean IC {a['ic_with']:.3f} with them, {a['ic_without']:.3f} "
          f"without (gain {a['ic_gain']:+.4f}{t}); best-worst fifth "
          f"{a['spread_with']:.1%} against {a['spread_without']:.1%} a year.")


def _print_ml_report(report: dict) -> None:
    from .ml.train import SLOW, SLOW_EVALUATION

    print(f"trained {report['trained_at'][:16].replace('T', ' ')} UTC on {report['host']} "
          f"({report['device']}), data through {report['data_through']}: "
          f"{report['months']} month ends, {report['months_with_returns']} with returns\n")
    _print_ml_scores(report, "evaluation")
    first = next(iter(report["models"].values()))["evaluation"]
    if first.get("months"):
        print(f"\nOut of sample, {first['first']} to {first['last']}. IC: rank correlation of "
              "score with the next month's return.\nbest-worst and best-avg: the best-scored "
              "fifth's return less the worst fifth's, and less the average stock's, a year.")
    if any((m.get(SLOW_EVALUATION) or {}).get("months") for m in report["models"].values()):
        print(f"\nThe same scores against the return over the next {SLOW} months "
              "(t-statistics allow for the months each return shares with the next):")
        _print_ml_scores(report, SLOW_EVALUATION)
    for m in report["models"].values():
        a = m.get("against")
        if not a:
            continue

        def versus(c):
            t = "" if c["gain_t"] is None else f" (t of the difference {c['gain_t']:.1f})"
            return f"mean IC {c['ic_with']:.3f} against {c['ic_without']:.3f}{t}"

        def over(months):
            return ("the next month's return" if months == 1
                    else f"the next {months} months' returns")

        parts = [f"Ranking {over(months)}, {a[f'{months}m']['months']} months: "
                 f"{versus(a[f'{months}m'])}." for months in (1, SLOW) if f"{months}m" in a]
        print(f"\n{m['title']} against {report['models'][a['model']]['title']}, on the "
              f"months both ranked. {' '.join(parts)}")
    moved = [m for m in report["models"].values() if m.get("stability")]
    if moved:
        print("\nHow far this training moved each model's picks from the one before, on the "
              "months both ranked (the same data gives the same picks; revisions to the "
              "history move them):")
    for m in moved:
        s = m["stability"]
        since = (s.get("previous") or "")[:10]
        if s["identical"]:
            print(f"{m['title']:<36}unchanged since {since}")
        else:
            tops = ", ".join(f"{s[f'top{n}_shared'] * n:.1f} of its top {n}"
                             for n in (20, 100) if f"top{n}_shared" in s)
            print(f"{m['title']:<36}{tops} are the same names as on {since}; rank "
                  f"correlation {s['rank_correlation']:.3f}")
    for group, a in report.get("ablations", {}).items():
        _print_ml_ablation(group, a)
    for m in report["models"].values():
        for group, a in (m.get("ablations") or {}).items():
            _print_ml_ablation(group, a)
    for name, m in report["models"].items():
        if m.get("importance"):
            top = ", ".join(f"{k} {v:+.3f}" if name == "ridge" else f"{k} {v:.0%}"
                            for k, v in list(m["importance"].items())[:6])
            print(f"{name} leans on: {top}")


@_research_command
def cmd_ml(settings, args) -> int:
    import shutil

    from .ml import train as ml_train
    from .research.data import Dataset

    if args.action == "status":
        report = ml_train.report(settings.data_dir)
        if report is None:
            print("no models trained yet: python scripts/ml.py train (dev machine), "
                  "or cg ml train")
            return 1
        _print_ml_report(report)
        return 0
    device = args.device
    if device == "auto":
        device = "cuda" if shutil.which("nvidia-smi") else "cpu"
    report = ml_train.train(Dataset(settings.lake), settings.data_dir, device,
                            args.min_train_months, log=log.info)
    _print_ml_report(report)
    return 0


def _run_python_module(argv: list[str]) -> int:
    """Run `python -m ...`, replacing this process where the OS supports it.

    Replacing the process means a service manager (launchd, systemd) stops and
    restarts the server itself rather than a wrapper around it.
    """
    cmd = [sys.executable, "-m", *argv]
    if os.name == "posix":
        os.execv(sys.executable, cmd)
    return subprocess.call(cmd)


def cmd_web(settings, args) -> int:
    app = Path(__file__).parent / "web" / "app.py"
    return _run_python_module(
        [
            "streamlit", "run", str(app),
            "--server.address", args.host,
            "--server.port", str(args.port),
            "--server.headless", "true",
            "--server.fileWatcherType", "none",  # deploys restart the service instead
            "--browser.gatherUsageStats", "false",
        ]
    )


def cmd_jupyter(settings, args) -> int:
    # Jupyter reads JUPYTER_TOKEN from the environment, which config.load() fills
    # from .env. Passing it as an argument would expose it in the process list.
    if not os.environ.get("JUPYTER_TOKEN"):
        log.error("JUPYTER_TOKEN is not set; add it to .env before starting JupyterLab")
        return 1
    settings.notebook_dir.mkdir(parents=True, exist_ok=True)
    argv = [
        "jupyterlab",
        "--ip", args.host,
        "--port", str(args.port),
        "--no-browser",
        f"--ServerApp.root_dir={settings.notebook_dir}",
    ]
    if hasattr(os, "geteuid") and os.geteuid() == 0:  # inside the container
        argv.append("--allow-root")
    return _run_python_module(argv)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cg", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="show what is in the lake").set_defaults(fn=cmd_status)

    p = sub.add_parser("update", help="reload tables the vendor has republished, then validate")
    p.add_argument("--force", action="store_true", help="reload every table regardless")
    p.set_defaults(fn=cmd_update)

    p = sub.add_parser("backfill", help="reload every table from scratch (use after a tier change)")
    p.set_defaults(fn=cmd_update, force=True)

    sub.add_parser("sample", help="load the free AAPL/SPY sample, no API key needed").set_defaults(
        fn=cmd_sample
    )
    sub.add_parser("validate", help="run data health checks").set_defaults(fn=cmd_validate)

    p = sub.add_parser("macro", help="economic and market series from FRED: the latest of each")
    p.add_argument("--update", action="store_true", help="fetch them again (needs FRED_API_KEY)")
    p.set_defaults(fn=cmd_macro)

    p = sub.add_parser("short", help="short interest from FINRA: what is held, and the "
                                     "latest figures for the symbols named")
    p.add_argument("symbols", nargs="*", help="symbols to show, e.g. AAPL GME")
    p.add_argument("--update", action="store_true",
                   help="fetch the settlement dates not yet held")
    p.set_defaults(fn=cmd_short)

    p = sub.add_parser("factors", help="the standard factor returns (size, value, momentum "
                                       "...), from Kenneth French's data library")
    p.add_argument("--update", action="store_true", help="fetch them again now")
    p.set_defaults(fn=cmd_factors)

    p = sub.add_parser("rates", help="Treasury yields: the latest curve, from the U.S. Treasury")
    p.add_argument("--update", action="store_true", help="fetch what the Treasury has published")
    p.add_argument("--days", type=int, default=1, help="also list this many recent days")
    p.set_defaults(fn=cmd_rates)

    p = sub.add_parser("schedule", help="every day at a set local time: update the lake, sync "
                                        "brokers, ask scheduled favourites")
    p.add_argument("--at", default="06:30", metavar="HH:MM")
    p.set_defaults(fn=cmd_schedule)

    p = sub.add_parser("serve-lake", help="serve the lake read-only over HTTP for workers")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8502)
    p.set_defaults(fn=cmd_serve_lake)

    p = sub.add_parser("mirror", help="copy the lake from a server running serve-lake")
    p.add_argument("url", help="for example http://haruhi.home.arpa:8502")
    p.set_defaults(fn=cmd_mirror)

    sub.add_parser("strategies", help="list strategies and their parameters").set_defaults(
        fn=cmd_strategies
    )

    p = sub.add_parser("backtest", help="backtest a strategy and save the run")
    p.add_argument("strategy", help="for example stock-factors or etf-rotation")
    p.add_argument("--start", metavar="YYYY-MM-DD", help="first signal date (default: earliest)")
    p.add_argument("--end", metavar="YYYY-MM-DD", help="last day simulated (default: latest)")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                   help="override a parameter, for example --set top_n=30 (repeatable)")
    p.set_defaults(fn=cmd_backtest)

    p = sub.add_parser("screen", help="rank the universe on the latest date: what to trade next")
    p.add_argument("strategy", help="for example stock-factors or etf-rotation")
    p.add_argument("--rows", type=int, default=30, help="rows to show (default 30)")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                   help="override a parameter (repeatable)")
    p.set_defaults(fn=cmd_screen)

    p = sub.add_parser("runs", help="list saved backtests, newest first")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(fn=cmd_runs)

    p = sub.add_parser("portfolio", help="accounts, holdings and trade lists")
    actions = p.add_subparsers(dest="action", required=True)
    actions.add_parser("accounts", help="list accounts")
    a = actions.add_parser("add-account", help="create an account")
    a.add_argument("account")
    a = actions.add_parser("sync", help="fetch holdings, cash and orders from configured brokers")
    a.add_argument("--days", type=int, help="read orders this many days back (default: since "
                                            "the last sync, or 90 days the first time)")
    actions.add_parser("webull-auth", help="approve Webull API access (waits for the app)")
    a = actions.add_parser("import-webull", help="import a Webull orders export (CSV)")
    a.add_argument("file")
    a.add_argument("--account", required=True)
    a = actions.add_parser("snapshot", help="record holdings from a CSV (symbol, quantity, cost)")
    a.add_argument("file")
    a.add_argument("--account", required=True)
    a.add_argument("--as-of", required=True, metavar="YYYY-MM-DD",
                   help="the close these holdings are as of")
    a = actions.add_parser("holdings", help="show holdings valued at the latest close")
    a.add_argument("--account", required=True)
    a = actions.add_parser("trade-list", help="orders to move an account to a strategy's targets")
    a.add_argument("strategy")
    a.add_argument("--account", required=True)
    a.add_argument("--cash", type=float, default=0.0, help="cash to invest as well (USD)")
    a.add_argument("--min-order", type=float, default=100.0,
                   help="skip resizing orders smaller than this (USD, default 100)")
    a.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    a.add_argument("--save", action="store_true", help="save the list as a plan")
    p.set_defaults(fn=cmd_portfolio)

    p = sub.add_parser("ask", help="ask a question in plain English (needs ANTHROPIC_API_KEY)")
    p.add_argument("question", nargs="*")
    p.add_argument("--continue", dest="continue_session", metavar="SESSION_ID",
                   help="carry on an earlier conversation")
    p.add_argument("--setup", action="store_true",
                   help="create or update the agent only (also happens on first use)")
    p.add_argument("--save", action="store_true", help="also save the question as a favourite")
    p.add_argument("--favorite", type=int, metavar="ID",
                   help="ask a saved favourite again, in a new conversation")
    p.add_argument("--favorites", action="store_true", help="list saved favourites")
    p.add_argument("--schedule", nargs=2, metavar=("ID", "WHEN"),
                   help="have the morning scheduler ask favourite ID: daily, a weekday such as "
                        "monday, monthly (first trading day), or off")
    p.add_argument("--run-due", action="store_true",
                   help="ask the scheduled favourites that are due now, as the scheduler does")
    p.add_argument("--history", type=int, nargs="?", const=20, metavar="N",
                   help="list the last N questions asked (default 20)")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("sweep", help="run a strategy under many settings: is the result "
                                     "robust, and is the best more than luck?")
    actions = p.add_subparsers(dest="action", required=True)
    a = actions.add_parser("run", help="run a sweep (the strategy's standard grid by default)")
    a.add_argument("strategy")
    a.add_argument("--grid", action="append", nargs="+", metavar=("NAME", "VALUE"),
                   help="a parameter and the values to try, e.g. --grid top_n 10 20 30; "
                        "repeat for more parameters. keep_rank takes 2x for twice top_n")
    a.add_argument("--start", metavar="YYYY-MM-DD")
    a.add_argument("--end", metavar="YYYY-MM-DD")
    a.add_argument("--workers", type=int, help="parallel processes (default: by core count)")
    a.add_argument("--preset", choices=("standard", "construction", "rates", "macro"),
                   default="standard",
                   help="which built-in grid: standard varies what is picked; construction "
                        "varies the veto, sector limits, sizing and volatility target; "
                        "rates varies what Treasury yields add to the ETF rotation")
    actions.add_parser("list", help="saved sweeps, and any still running")
    a = actions.add_parser("show", help="a saved sweep's summary and best variants")
    a.add_argument("id")
    a.add_argument("--rows", type=int, default=15)
    p.set_defaults(fn=cmd_sweep)

    p = sub.add_parser("filings", help="annual reports from the SEC: fetch them, measure "
                                       "how their wording changes, and test the signal")
    actions = p.add_subparsers(dest="action", required=True)
    actions.add_parser("status", help="what is held and measured")
    a = actions.add_parser("fetch", help="download the annual reports not yet held "
                                         "(resumes; needs CG_SEC_CONTACT)")
    a.add_argument("--universe", choices=("full", "pilot"), default="full",
                   help="full: every company the models could rank (about 7,000). pilot: "
                        "S&P 500 members since 2010 (about 800)")
    a.add_argument("--limit", type=int, metavar="N", help="only the first N companies")
    a.add_argument("--since", metavar="YYYY-MM-DD",
                   help="annual reports filed from this day (default: 2006 for the full "
                        "universe, the first year with risk factors; 2009 for the pilot)")
    a.add_argument("--again", action="store_true",
                   help="ask about every company, even those asked in the past five days")
    a = actions.add_parser("measure", help="compare each report with the year before")
    a.add_argument("--workers", type=int)
    a = actions.add_parser("embed", help="on the GPU worker: what is new in each report's "
                                         "risk factors, by meaning")
    a.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    a.add_argument("--device", help="cuda or cpu (default: the GPU if there is one)")
    a = actions.add_parser("index", help="on the server, with the NAS: keep every report's "
                                         "text and newly said passages on local disk, for "
                                         "phrase and themes")
    a.add_argument("--workers", type=int)
    a.add_argument("--force", action="store_true", help="rebuild even if nothing is new")
    actions.add_parser("refresh", help="everything, start to finish: fetch, embed, measure, "
                       "index, themes, names, kinship (the scheduler does this monthly)")
    a = actions.add_parser("phrase", help="how many companies' reports use a phrase, by year "
                                          "and sector, and who took it up or dropped it")
    a.add_argument("text", help='in quotes, such as "supply chain"; tariff* finds tariffs too')
    a.add_argument("--section", choices=("either", "risk", "mdna"), default="either",
                   help="risk factors, management's discussion, or either (default)")
    a.add_argument("--quarterly", action="store_true",
                   help="quarter by quarter, through management's discussion in each "
                        "quarter's report")
    a = actions.add_parser("themes", help="newly written risks grouped by meaning: which are "
                                          "spreading")
    a.add_argument("--build", action="store_true",
                   help="group the passages again first, starting from the last themes")
    a.add_argument("--afresh", action="store_true",
                   help="with --build: start from scattered passages, not the last themes")
    a.add_argument("--name", action="store_true",
                   help="have Claude title the themes not named before (needs "
                        "ANTHROPIC_API_KEY; costs money, up to CG_THEME_BUDGET_USD a run)")
    a.add_argument("--fading", action="store_true", help="the ones falling away instead")
    a.add_argument("--quarterly", action="store_true",
                   help="the risks quarterly reports added in the latest quarter, against the "
                        "same quarter of the years before")
    a.add_argument("--top", type=int, default=25, help="how many to list (default 25)")
    a = actions.add_parser("theme", help="one theme: its years, typical passages, first movers")
    a.add_argument("number", type=int)
    a = actions.add_parser("kinship", help="companies whose reports read alike, and who "
                                           "names whom")
    a.add_argument("ticker", nargs="?", help="one company; without it, the overview")
    a.add_argument("--build", action="store_true", help="work it out afresh from the index")
    a.add_argument("--top", type=int, default=25, help="rows in each list (default 25)")
    a = actions.add_parser("quarterly", help="the quarterly reports (10-Q): fetch them, and "
                                             "what is held")
    a.add_argument("--fetch", action="store_true",
                   help="download the quarterly reports not yet held (resumes; needs "
                        "CG_SEC_CONTACT and the NAS)")
    a.add_argument("--limit", type=int, metavar="N", help="with --fetch: the first N companies")
    a.add_argument("--build", action="store_true",
                   help="on the server, with the NAS: read the reports not read before, find "
                        "the risks they add, and count them by theme and quarter")
    a.add_argument("--workers", type=int)
    a = actions.add_parser("customers", help="who sells to whom: the large customers annual "
                                             "reports name, and their shares of revenue")
    a.add_argument("ticker", nargs="?", help="one company; without it, the overview")
    a.add_argument("--build", action="store_true",
                   help="on the server, with the NAS: read the reports not read before, then "
                        "find the links again")
    a.add_argument("--workers", type=int)
    a.add_argument("--top", type=int, default=25, help="rows in each list (default 25)")
    a = actions.add_parser("study", help="did the companies that changed most do worse?")
    a.add_argument("--measure", action="append", metavar="NAME",
                   help="which measure (repeatable; default: the main four)")
    a.add_argument("--min-mcap", type=float, default=300.0, metavar="USD_M",
                   help="only companies worth at least this (USD millions) when placed; "
                        "0 for all (default 300, the models' floor)")
    a.add_argument("--by-size", action="store_true",
                   help="one line per size band instead of the fifths")
    p.set_defaults(fn=cmd_filings)

    p = sub.add_parser("flags", help="red flags: what companies disclosed in the past year "
                                     "that has warned of trouble")
    p.add_argument("action", choices=("show", "study"),
                   help="show: what is in force now. study: did flagged stocks go on to lag?")
    p.add_argument("tickers", nargs="*", help="with show: also these stocks' warnings")
    p.add_argument("--by-size", action="store_true",
                   help="with study: also for companies under and over $2bn")
    p.add_argument("--model", default="xgb",
                   choices=("xgb", "ridge", "xgb_3m", "xgb_avg", "none"),
                   help="with study: the model whose ranking flagged stocks are compared "
                        "within (default xgb)")
    p.set_defaults(fn=cmd_flags)

    p = sub.add_parser("study", help="what followed when a condition was met, against the "
                                     "stocks that didn't meet it")
    p.add_argument("action", choices=("run", "measures", "refresh"),
                   help="run: study a condition. measures: what a condition can use. "
                        "refresh: rebuild the panel of measures now")
    p.add_argument("condition", nargs="?",
                   help='with run: in quotes, such as "shi_ratio > 0.2 and pct(mom_12_1) < 0.2"')
    p.add_argument("--among", metavar="CONDITION",
                   help="keep to stocks meeting this, for both sides of the comparison")
    p.add_argument("--entered", action="store_true",
                   help="count a stock only in the month it starts to meet the condition")
    p.add_argument("--horizon", type=int, default=3, choices=(1, 3, 6, 12),
                   help="months of return the headline is for (default 3)")
    p.add_argument("--since", help="first month end to use, YYYY-MM-DD")
    p.add_argument("--until", help="last month end to use, YYYY-MM-DD")
    p.add_argument("--save", metavar="NAME", help="record the result as a finding")
    p.add_argument("--note", help="with --save: why it might be so, or what prompted it")
    p.set_defaults(fn=cmd_study)

    p = sub.add_parser("findings", help="the findings recorded, and how each has done since")
    p.add_argument("action", choices=("list", "show", "drop", "looks"), nargs="?", default="list",
                   help="list: every finding. show NAME: one, on the months since. drop "
                        "NAME: retire it. looks: the conditions looked at lately")
    p.add_argument("name", nargs="?")
    p.add_argument("--limit", type=int, default=30, help="with looks: how many (default 30)")
    p.set_defaults(fn=cmd_findings)

    p = sub.add_parser("scan", help="let the machine look: one thing moving before another, "
                                    "and where an input pays, each found on half the history "
                                    "and confirmed on the other")
    p.add_argument("--run", action="store_true", help="scan afresh (a few minutes)")
    p.add_argument("--all", action="store_true", help="list the strongest tried, passed or not")
    p.add_argument("--top", type=int, default=20, help="rows in each list (default 20)")
    p.set_defaults(fn=cmd_scan)

    p = sub.add_parser("company", help="one company: who it is, how the stock has done, ten "
                                       "years of results, its valuation against its own "
                                       "history and today's market, against its peers, "
                                       "and what the signals say of it")
    p.add_argument("ticker")
    p.set_defaults(fn=cmd_company)

    p = sub.add_parser("links", help="which stocks move together, and what each responds to "
                                     "among rates, credit, oil, gold and the dollar")
    p.add_argument("action", choices=("now", "show", "driver"), nargs="?", default="now",
                   help="now: the overview. show TICKER: one stock. driver NAME: the stocks "
                        "that respond most to market, rates, credit, oil, gold or dollar")
    p.add_argument("name", nargs="?")
    p.add_argument("--top", type=int, default=12, help="rows in each list (default 12)")
    p.set_defaults(fn=cmd_links)

    p = sub.add_parser("market", help="gauges of what is changing, each against its own "
                                      "history, and what is furthest from normal")
    p.add_argument("action", choices=("now", "show", "list"), nargs="?", default="now",
                   help="now: every gauge and what is unusual. show NAME: one gauge, and what "
                        "followed readings like today's. list: the gauges and what they mean")
    p.add_argument("name", nargs="?")
    p.add_argument("--sector", help="with show: the gauge for one sector")
    p.add_argument("--top", type=int, default=15,
                   help="with now: how many unusual sector readings to print (default 15)")
    p.set_defaults(fn=cmd_market)

    p = sub.add_parser("track", help="forward tracking: each strategy's month-end picks, "
                                     "recorded at the time, and how they've done")
    actions = p.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="every track's record so far against SPY")
    actions.add_parser("record", help="record the latest month end now, as the scheduler does")
    a = actions.add_parser("show", help="one track's months and latest picks")
    a.add_argument("name")
    a = actions.add_parser("add", help="track a strategy with chosen parameters")
    a.add_argument("name")
    a.add_argument("strategy")
    a.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    a = actions.add_parser("stop", help="stop recording a track (its record stays)")
    a.add_argument("name")
    p.set_defaults(fn=cmd_track)

    p = sub.add_parser("ml", help="train and check the models behind the ml-stocks strategy")
    actions = p.add_subparsers(dest="action", required=True)
    a = actions.add_parser("train", help="train walk-forward and save the models (over an hour "
                                         "on full history, on a GPU)")
    a.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                   help="where XGBoost trains (default: the GPU if there is one)")
    a.add_argument("--min-train-months", type=int, default=24, metavar="N",
                   help="complete months a model needs before its first prediction (default 24)")
    actions.add_parser("status", help="how the trained models ranked, out of sample")
    p.set_defaults(fn=cmd_ml)

    p = sub.add_parser("web", help="start the web interface")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8501)
    p.set_defaults(fn=cmd_web)

    p = sub.add_parser("jupyter", help="start JupyterLab (needs JUPYTER_TOKEN and the research extra)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8888)
    p.set_defaults(fn=cmd_jupyter)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "httpx2"):  # one line per HTTP request otherwise
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return args.fn(config.load(), args)


if __name__ == "__main__":
    sys.exit(main())
