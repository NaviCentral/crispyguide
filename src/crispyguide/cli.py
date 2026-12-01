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
    if not tables:
        print("empty. Run `cg sample` to try it, or `cg backfill` with an API key.")
        return 0
    for name, meta in sorted(tables.items()):
        print(
            f"{name:<14}{meta['rows']:>12,} rows {meta['size'] / 1e6:>9.1f} MB  "
            f"{meta['source']:<7}synced {meta['synced_at']}"
        )
    return 0


def cmd_update(settings, args) -> int:
    failed = ingest.refresh_all(settings, force=args.force)
    healthy = _print_checks(settings)
    return 1 if failed or not healthy else 0


def cmd_sample(settings, args) -> int:
    ingest.load_sample(settings)
    _print_checks(settings)
    return 0


def cmd_validate(settings, args) -> int:
    return 0 if _print_checks(settings) else 1


def cmd_schedule(settings, args) -> int:
    hour, minute = (int(p) for p in args.at.split(":"))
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

    p = sub.add_parser("schedule", help="run `update` every day at a set local time")
    p.add_argument("--at", default="06:30", metavar="HH:MM")
    p.set_defaults(fn=cmd_schedule)

    p = sub.add_parser("serve-lake", help="serve the lake read-only over HTTP for workers")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8502)
    p.set_defaults(fn=cmd_serve_lake)

    p = sub.add_parser("mirror", help="copy the lake from a server running serve-lake")
    p.add_argument("url", help="for example http://haruhi.home.arpa:8502")
    p.set_defaults(fn=cmd_mirror)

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
    return args.fn(config.load(), args)


if __name__ == "__main__":
    sys.exit(main())
