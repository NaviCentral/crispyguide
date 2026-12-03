"""The annual reports brought up to date, start to finish, once a month.

    fetch     new annual reports from the SEC, and those filed under a company's
              earlier SEC number (corpus.fetch, corpus.mend)
    embed     what is new in each risk section, by meaning (embed.run): only the
              reports not embedded before, so a month's are few enough for the
              server's own processor
    measure   each report against the year before (corpus.measure), into the lake
    index     every report's text and what is newly said (trends.build), when the
              corpus has changed
    themes    the newly said passages grouped by meaning (trends.build_themes)
    names     the themes titled by Claude (titles.name): only those not named before,
              so it costs little after the first month
    customers each new report's description of the business and the sentences that
              may name its large customers (customers.gather), and from those who
              sells to whom (customers.build), into the lake
    quarters  the quarterly reports: new ones fetched and read, the risks they add
              found, and counted by theme and quarter (quarterly.py)
    kinship   who reads alike and who names whom (kinship.build)

The scheduler runs it once a month, in a process of its own (`cg filings refresh`),
after the day's other work. Most of the time goes on reading small files from the
NAS: a few hours in all. A step that fails stops the run and is said in
<data dir>/filings/refresh.json; the month isn't counted as done, so the scheduler
tries again the next day, and every step picks up what the last attempt finished.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

STEPS = ("fetch", "embed", "measure", "index", "themes", "names", "customers", "quarters",
         "kinship")
TIMEOUT_HOURS = 12


def marker(data_dir: Path) -> Path:
    return data_dir / "filings" / "refresh.json"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True  # there, but not ours to signal
    return True


class _Lock:
    """<data dir>/filings/refresh.lock holds the process id of the run under way. A
    lock left by a process that has gone is taken over."""

    def __init__(self, data_dir: Path):
        self.path = data_dir / "filings" / "refresh.lock"

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    pid = int(self.path.read_text().strip() or 0)
                except (OSError, ValueError):
                    pid = 0
                if pid and pid != os.getpid() and _alive(pid):
                    raise ValueError(f"a filings refresh is already running (process {pid}); "
                                     f"if it isn't, remove {self.path}") from None
                self.path.unlink(missing_ok=True)  # left by a run that died
                continue
            with os.fdopen(fd, "w") as out:
                out.write(str(os.getpid()))
            return self
        raise ValueError(f"couldn't take the refresh lock {self.path}")

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)
        return False


def last(data_dir: Path) -> dict:
    """What the last runs did: ok_at (the last that finished), and last (the latest
    attempt: when, its steps, and the step that failed if one did)."""
    try:
        return json.loads(marker(data_dir).read_text())
    except (OSError, ValueError):
        return {}


def due(data_dir: Path, today=None) -> bool:
    """Whether a month has begun since the last run that finished."""
    record = last(data_dir)
    done = record.get("ok_month") or (record.get("ok_at") or "")[:7]
    today = str(pd.Timestamp(today or pd.Timestamp.now()).date())
    return not done or done < today[:7]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _stamp(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text()).get("stamp")
    except (OSError, ValueError):
        return None


def run(settings, say=print, sec=None, encoder=None, claude=None, today=None) -> dict:
    """Every step, in order. `sec`, `encoder` and `claude` stand in for the SEC
    client, the embedding model and the Anthropic client (for testing); `today` for
    the date. A ValueError if a step fails, after it is recorded, or if another run
    is under way."""
    with _Lock(settings.data_dir):
        return _run(settings, say, sec, encoder, claude, today)


def _run(settings, say, sec, encoder, claude, today) -> dict:
    from ..research.data import Dataset
    from . import corpus, customers, edgar, embed, kinship, quarterly, titles, trends

    data_dir = settings.data_dir
    record = last(data_dir)
    attempt = {"started_at": _now(), "steps": [], "failed": None}
    step, started = "start", time.time()

    def done(summary: str) -> None:
        nonlocal step, started
        seconds = round(time.time() - started)
        attempt["steps"].append({"step": step, "seconds": seconds, "summary": summary})
        say(f"{step}: {summary} ({seconds // 60} min {seconds % 60} s)")

    def begin(name: str) -> None:
        nonlocal step, started
        step, started = name, time.time()
        say(f"{name}...")

    try:
        root = corpus.folder(settings)  # a ValueError if the NAS isn't mounted
        data = Dataset(settings.lake)

        begin("fetch")
        # One list of each company's reports, for the annual and the quarterly fetch.
        client = sec or edgar.Edgar(settings.sec_contact or "").remembering()
        universe = corpus.full_universe(data, corpus.FULL_SINCE)
        got = corpus.fetch(root, universe, client, corpus.FULL_SINCE)
        mended = corpus.mend(root, universe, corpus.annual_dates(data, corpus.FULL_SINCE),
                             client, corpus.FULL_SINCE, today=today)
        problems = len(got["failed"]) + len(mended["failed"])
        done(f"{got['reports']:,} reports held, {mended['added']:,} of them just added from "
             f"{len(mended['found']):,} earlier SEC numbers; {problems} problems"
             + (f"; {mended['renamed']:,} given their company's ticker of today"
                if mended.get("renamed") else ""))

        begin("embed")
        encode = encoder or embed.encoder()
        table = embed.run(root, encode)
        done(f"{len(table):,} reports embedded, {len(table.attrs.get('unread', [])):,} unreadable")

        begin("measure")
        measured = corpus.measure(root, data_dir)
        done(f"{len(measured):,} reports measured, "
             f"{int(measured['error'].notna().sum()):,} unreadable")

        begin("index")
        built = trends.build(root, data_dir)
        done(("indexed afresh" if built["rebuilt"] else "nothing new to index")
             + f": {built['reports']:,} reports, {built['new']:,} newly said passages")
        stamp = trends.meta(data_dir)["stamp"]

        begin("themes")
        if built["rebuilt"] or _stamp(trends.folder(data_dir) / "themes" / "themes.json") != stamp:
            grouped = trends.build_themes(data_dir)
            done(f"{grouped['themes']} themes from {grouped['passages']:,} passages")
        else:
            done("unchanged")

        begin("names")
        named = titles.name(data_dir, client=claude)
        done(f"{named['asked']} asked of Claude for ${named['spent_usd']:.2f}, {named['kept']} "
             f"kept their names, {named['unnamed']} keep their words"
             + (f"; {named['problems'][0]}" if named["problems"] else ""))

        begin("customers")
        gathered = customers.gather(root, data_dir)
        if gathered["read"] or not customers.current(data_dir):
            found = customers.build(root, data_dir, data)
            done(f"{gathered['read']:,} reports read; {found['links']:,} customer links from "
                 f"{found['naming']:,} reports")
        else:
            done(f"nothing new to read: {gathered['reports']:,} reports held")

        begin("quarters")
        fetched = quarterly.fetch(root, universe, client, corpus.FULL_SINCE)
        read = quarterly.gather(root, data_dir)
        judged = quarterly.newly_said(root, data_dir, encode)
        if fetched["reports"] and (judged["reports"] or not quarterly.current(data_dir)):
            quarterly.build_themes(data_dir)
        done(f"{fetched['reports']:,} quarterly reports held, {read['read']:,} read now, "
             f"{judged['new']:,} risk passages added in them; {len(fetched['failed'])} problems")

        begin("kinship")
        if (built["rebuilt"] or _stamp(kinship.folder(data_dir) / "kinship.json") != stamp
                or not kinship.current(data_dir)):
            linked = kinship.build(root, data_dir, trends.companies(data))
            done(f"{linked['companies']:,} companies compared, {linked['mentions']:,} links "
                 "by name")
        else:
            done("unchanged")
    except Exception as exc:
        attempt["failed"] = {"step": step, "error": f"{type(exc).__name__}: {str(exc)[:500]}"}
        attempt["finished_at"] = _now()
        _write(data_dir, {**record, "last": attempt})
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"the filings refresh stopped at {step}: {type(exc).__name__}: "
                         f"{str(exc)[:300]}") from exc
    attempt["finished_at"] = _now()
    month = str(pd.Timestamp(today or pd.Timestamp.now()).date())[:7]
    _write(data_dir, {**record, "ok_at": attempt["finished_at"], "ok_month": month,
                      "last": attempt})
    return attempt


def _write(data_dir: Path, record: dict) -> None:
    path = marker(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1))
    os.replace(tmp, path)


def in_subprocess(settings) -> int:
    """Run it as `cg filings refresh` in a process of its own, so that the embedding
    model's memory goes when it finishes and a crash can't take the scheduler with it.
    Its output is added to <data dir>/filings/refresh.log. Returns the exit code."""
    log = settings.data_dir / "filings" / "refresh.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as out:
        out.write(f"\n===== {_now()}\n")
        out.flush()
        done = subprocess.run([sys.executable, "-m", "crispyguide.cli", "filings", "refresh"],
                              stdout=out, stderr=subprocess.STDOUT,
                              timeout=TIMEOUT_HOURS * 3600, check=False)
    return done.returncode


def describe(data_dir: Path) -> str:
    """One line on the last refresh, for `cg filings status`."""
    record = last(data_dir)
    if not record:
        return "monthly refresh: not run yet"
    line = f"monthly refresh: last finished {record.get('ok_at', 'never')[:16]}"
    failed = (record.get("last") or {}).get("failed")
    if failed:
        line += (f"; the latest attempt ({record['last']['started_at'][:16]}) stopped at "
                 f"{failed['step']}: {failed['error'][:160]}")
    return line
