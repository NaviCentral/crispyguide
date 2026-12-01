"""Keep accounts in step with their brokers.

Each sync records every broker account's holdings and cash as that day's
snapshot, and its filled orders as trades. Snapshots are authoritative, so a
daily sync also corrects anything the trades miss (transfers, corporate
actions, dividends paid in cash).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from . import db
from .brokers import BrokerAccount, BrokerError
from .brokers import webull

log = logging.getLogger(__name__)
NEW_YORK = ZoneInfo("America/New_York")
FIRST_SYNC_DAYS = 90  # order history read on an account's first sync
OVERLAP_DAYS = 3  # later syncs re-read this far back: orders can show up late or fill further


@dataclass
class SyncResult:
    account: str
    positions: int
    cash: float | None
    trades_added: int
    trades_updated: int
    as_of: pd.Timestamp
    skipped: dict[str, int]


def snapshot_date(now: datetime | None = None) -> pd.Timestamp:
    """The close that holdings fetched at `now` reflect.

    Before 9:30 in New York, and at weekends, that is the previous weekday's
    close. During and after a session it is the current day; a later sync
    replaces the snapshot, so the next morning's sync settles it.
    """
    ny = (now or datetime.now(timezone.utc)).astimezone(NEW_YORK)
    day = pd.Timestamp(ny.date())
    if ny.weekday() >= 5 or (ny.hour, ny.minute) < (9, 30):
        day -= pd.offsets.BDay(1)
    return day


def _account_for(data_dir: Path, broker: str, account: BrokerAccount) -> int:
    """The portfolio account linked to a broker account, created on first sight.

    An unlinked account with the same name, made by hand earlier, is adopted.
    """
    linked = db.linked_account(data_dir, broker, account.external_id)
    if linked is not None:
        return linked
    existing = db.accounts(data_dir).set_index("name")["id"]
    taken = set(db.broker_links(data_dir)["account_id"])
    name = account.name
    if name in existing.index and int(existing[name]) not in taken:
        account_id = int(existing[name])
    else:
        n = 2
        while name in existing.index:
            name, n = f"{account.name} ({n})", n + 1
        account_id = db.create_account(data_dir, name, broker)
    db.link_account(data_dir, account_id, broker, account.external_id)
    return account_id


def _since(data_dir: Path, account_id: int, now: datetime, days: int | None) -> datetime:
    if days is not None:
        return now - timedelta(days=days)
    links = db.broker_links(data_dir).set_index("account_id")
    last = links["last_synced_at"].get(account_id)
    if last is None or pd.isna(last):
        return now - timedelta(days=FIRST_SYNC_DAYS)
    return pd.Timestamp(last).to_pydatetime() - timedelta(days=OVERLAP_DAYS)


def sync(connector, data_dir: Path, now: datetime | None = None,
         days: int | None = None) -> list[SyncResult]:
    """Sync every account a connector can see. `days` overrides how far back to read orders."""
    now = now or datetime.now(timezone.utc)
    as_of = snapshot_date(now)
    results = []
    for account in connector.accounts():
        account_id = _account_for(data_dir, connector.broker, account)
        positions, cash = connector.holdings(account)
        db.save_snapshot(data_dir, account_id, as_of, positions,
                         note=f"{connector.broker} sync", cash=cash)
        fills = connector.fills(account, _since(data_dir, account_id, now, days), now)
        added, updated = db.upsert_trades(data_dir, account_id, fills, f"{connector.broker}-api")
        db.mark_synced(data_dir, account_id)
        results.append(SyncResult(account.name, len(positions), cash, added, updated, as_of,
                                  dict(getattr(connector, "skipped", {}))))
    return results


def configured_brokers() -> list[str]:
    return [webull.BROKER] if webull.configured() else []


def sync_broker(data_dir: Path, broker: str, wait_seconds: int = 10,
                days: int | None = None) -> list[SyncResult]:
    """Connect to a broker and sync, recording the outcome for the web page.

    `wait_seconds` is how long to wait for the account holder to approve
    access in the broker's app if it asks; the daily sync keeps it short.
    """
    try:
        if broker != webull.BROKER:
            raise BrokerError(f"no connector for {broker!r}")
        connector = webull.WebullConnector.from_env(data_dir, wait_seconds)
        results = sync(connector, data_dir, days=days)
    except BrokerError as exc:
        db.set_broker_status(data_dir, broker, False, str(exc))
        raise
    summary = "; ".join(
        f"{r.account}: {r.positions} positions, {r.trades_added} new trades" for r in results
    ) or "no stock accounts found"
    db.set_broker_status(data_dir, broker, True, summary)
    return results


def sync_all(data_dir: Path, wait_seconds: int = 10) -> None:
    """The scheduler's daily sync: every configured broker, errors logged, never raised."""
    for broker in configured_brokers():
        try:
            for r in sync_broker(data_dir, broker, wait_seconds):
                log.info("%s synced: %d positions, %d new and %d updated trades, as of %s",
                         r.account, r.positions, r.trades_added, r.trades_updated,
                         r.as_of.date())
        except BrokerError as exc:
            log.error("%s sync failed: %s", broker, exc)
        except Exception:
            log.exception("%s sync crashed", broker)
