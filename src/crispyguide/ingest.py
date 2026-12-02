"""Ingestion: vendor bulk files -> the lake."""

from __future__ import annotations

import logging
import zipfile
from datetime import date, timedelta

from . import finra, fred, french, rates, store
from .config import Settings
from .sharadar import TEST_KEY, Sharadar, SharadarError

log = logging.getLogger(__name__)


def _client(settings: Settings) -> Sharadar:
    if not settings.api_key:
        raise SystemExit("SHARADAR_API_KEY is not set. Put it in .env, or run `cg sample`.")
    return Sharadar(settings.api_key, settings.years)


def refresh_table(settings: Settings, client: Sharadar, table: str, *, force: bool = False) -> bool:
    """Reload one table from its bulk file if the vendor has published a new one.

    Tables are always reloaded whole. Adjusted prices and fundamentals are
    restated in place, so appending new rows to old ones would leave stale history.
    """
    status = client.bulk_status(table)
    version = f"{settings.years}:{status.get('modified')}"
    current = store.read_manifest(settings.lake)["tables"].get(table, {})
    if not force and current.get("version") == version:
        log.info("%s: up to date (%s)", table, status.get("modified"))
        return False

    settings.raw.mkdir(parents=True, exist_ok=True)
    log.info("%s: downloading %s", table, status.get("sizeLabel", "bulk file"))
    archive = client.bulk_download(table, settings.raw / f"{table}.csv.zip")
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if len(members) != 1:
            raise SharadarError(f"{table}: expected one CSV in the bulk zip, found {members}")
        csv_path = settings.raw / f"{table}.csv"
        with zf.open(members[0]) as src, open(csv_path, "wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
    try:
        schema = client.schema(table)
        rows = store.csv_to_parquet(csv_path, schema, settings.lake)
    finally:
        csv_path.unlink(missing_ok=True)
    store.record_table(settings.lake, schema, rows=rows, version=version, source="bulk")
    log.info("%s: loaded %s rows", table, f"{rows:,}")
    return True


def refresh_all(settings: Settings, *, force: bool = False) -> list[str]:
    """Refresh every configured table. Returns the names of tables that failed."""
    client = _client(settings)
    failed = []
    for table in settings.tables:
        try:
            refresh_table(settings, client, table, force=force)
        except (SharadarError, OSError) as exc:
            log.error("%s: %s", table, exc)
            failed.append(table)
    # Treasury yields come from the Treasury, not the vendor: one failing doesn't
    # hold up the other.
    try:
        rates.refresh(settings)
    except (rates.RatesError, OSError) as exc:
        log.error("rates: %s", exc)
        failed.append("rates")
    try:  # the standard factor returns, from Kenneth French's data library
        french.refresh(settings)
    except (french.FrenchError, OSError) as exc:
        log.error("factor_returns: %s", exc)
        failed.append("factor_returns")
    try:  # short interest, from FINRA, twice a month
        finra.refresh(settings)
    except (finra.FinraError, OSError) as exc:
        log.error("short_interest: %s", exc)
        failed.append("short_interest")
    if settings.fred_key:  # optional: economic and market series from FRED
        try:
            fred.refresh(settings)
        except (fred.FredError, OSError) as exc:
            log.error("macro: %s", exc)
            failed.append("macro")
    return failed


def load_sample(settings: Settings) -> None:
    """Fill the lake with Sharadar's free sample (AAPL and SPY), no subscription needed."""
    client = Sharadar(TEST_KEY)
    start = (date.today() - timedelta(days=5 * 365)).isoformat()
    settings.raw.mkdir(parents=True, exist_ok=True)
    for table in settings.tables:
        csv_path = settings.raw / f"{table}.sample.csv"
        csv_path.write_text(
            client.rows_csv(table, **{"from": start, "limit": 10000}), encoding="utf-8", newline=""
        )
        try:
            schema = client.schema(table)
            rows = store.csv_to_parquet(csv_path, schema, settings.lake)
        finally:
            csv_path.unlink(missing_ok=True)
        store.record_table(settings.lake, schema, rows=rows, version="sample", source="sample")
        log.info("%s: loaded %s sample rows", table, f"{rows:,}")
