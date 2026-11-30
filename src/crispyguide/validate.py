"""Data health checks, run after every ingestion and shown in the web UI."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from . import store
from .store import quote

MAX_STALE_DAYS = 5  # covers a long holiday weekend


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    level: str  # "fail" blocks trust in the data; "warn" is worth a look
    detail: str


def run(lake: Path) -> list[Check]:
    tables = store.read_manifest(lake)["tables"]
    if not tables:
        return [Check("lake", False, "fail", "no tables loaded yet")]
    con = store.connect(lake)
    checks: list[Check] = []
    try:
        for name, meta in sorted(tables.items()):
            key = ", ".join(quote(c) for c in meta["primary_key"])
            dupes = con.execute(
                f"SELECT count(*) FROM "
                f"(SELECT 1 FROM {quote(name)} GROUP BY {key} HAVING count(*) > 1)"
            ).fetchone()[0]
            checks.append(
                Check(f"{name}: unique primary key", dupes == 0, "fail", f"{dupes:,} duplicated keys")
            )

        for name in ("stocks", "funds"):
            if name not in tables:
                continue
            latest, bad = con.execute(
                f"SELECT max(date), count(*) FILTER (WHERE close <= 0) FROM {quote(name)}"
            ).fetchone()
            age = (date.today() - latest).days if latest else None
            checks.append(
                Check(
                    f"{name}: fresh",
                    age is not None and age <= MAX_STALE_DAYS,
                    "fail",
                    f"latest price date {latest}" + (f", {age} days old" if age is not None else ""),
                )
            )
            checks.append(
                Check(f"{name}: positive closes", bad == 0, "fail", f"{bad:,} rows with close <= 0")
            )

        if "tickers" in tables:
            delisted = con.execute("SELECT count(*) FROM tickers WHERE isdelisted = 'Y'").fetchone()[0]
            checks.append(
                Check(
                    "tickers: delisted companies present",
                    delisted > 0,
                    "warn",
                    f"{delisted:,} delisted tickers (zero would mean survivorship bias)",
                )
            )
            if "stocks" in tables:
                orphans = con.execute(
                    "SELECT count(DISTINCT ticker) FROM stocks "
                    "WHERE ticker NOT IN (SELECT ticker FROM tickers)"
                ).fetchone()[0]
                checks.append(
                    Check(
                        "stocks: tickers have metadata",
                        orphans == 0,
                        "warn",
                        f"{orphans:,} priced tickers missing from the tickers table",
                    )
                )
    finally:
        con.close()
    return checks
