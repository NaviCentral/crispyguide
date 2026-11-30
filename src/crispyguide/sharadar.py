"""Client for the direct Sharadar API (https://api.sharadar.com/v1.0).

This is not Nasdaq Data Link: keys from sharadar.com do not work with the
`nasdaqdatalink` library, and the table names differ (stocks, not SEP).
"""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests

BASE_URL = "https://api.sharadar.com/v1.0"
# Sharadar's public key. It returns a small sample (AAPL, SPY) and no bulk files.
TEST_KEY = "test-api-key"

_PG_TO_DUCKDB = {
    "text": "VARCHAR",
    "date": "DATE",
    "bigint": "BIGINT",
    "double precision": "DOUBLE",
}
_COLUMN = re.compile(r'^\s+"?(\w+)"?\s+(text|date|bigint|double precision)\b', re.M)
_PRIMARY_KEY = re.compile(r"PRIMARY KEY \(([^)]*)\)")


class SharadarError(RuntimeError):
    pass


@dataclass(frozen=True)
class TableSchema:
    table: str
    columns: dict[str, str]  # column name -> DuckDB type, in vendor order
    primary_key: tuple[str, ...]


def parse_schema(table: str, ddl: str) -> TableSchema:
    """Parse the PostgreSQL DDL that /schema/{table} returns."""
    columns = {name: _PG_TO_DUCKDB[pg] for name, pg in _COLUMN.findall(ddl)}
    pk = _PRIMARY_KEY.search(ddl)
    if not columns or not pk:
        raise SharadarError(f"could not parse the schema for {table!r}")
    key = tuple(c.strip().strip('"') for c in pk.group(1).split(","))
    return TableSchema(table, columns, key)


class Sharadar:
    def __init__(self, api_key: str, years: str = "5", timeout: float = 60):
        self.years = years
        self.timeout = timeout
        self._session = requests.Session()
        # Sent as a header so the key never appears in URLs, logs or tracebacks.
        self._auth = {"x-api-key": api_key}

    def _get(self, path: str, *, auth: bool = True, **kwargs) -> requests.Response:
        try:
            resp = self._session.get(
                f"{BASE_URL}{path}",
                headers=self._auth if auth else None,
                timeout=self.timeout,
                **kwargs,
            )
        except requests.RequestException as exc:
            raise SharadarError(f"GET {path} failed: {type(exc).__name__}") from None
        if resp.status_code >= 400:
            raise SharadarError(f"GET {path} returned {resp.status_code}: {resp.text[:300]}")
        return resp

    def schema(self, table: str) -> TableSchema:
        ddl = self._get(f"/schema/{table}", auth=False, params={"format": "postgres"}).text
        return parse_schema(table, ddl)

    def bulk_status(self, table: str) -> dict:
        """Metadata for the bulk file, including `modified`, without downloading it."""
        params = {"years": self.years, "status": "True"}
        return self._get(f"/data/{table}", params=params).json()

    def bulk_download(self, table: str, dest: Path) -> Path:
        """Download the bulk zip for a table to `dest`, replacing it atomically."""
        first = self._get(f"/data/{table}", params={"years": self.years}, allow_redirects=False)
        if first.status_code not in (301, 302, 303, 307, 308):
            raise SharadarError(
                f"expected a redirect to the bulk file for {table}, got {first.status_code}: "
                f"{first.text[:300]}"
            )
        # The redirect target is a pre-signed URL on another host. Fetch it without
        # the API key header so the key is only ever sent to Sharadar.
        part = dest.with_name(dest.name + ".part")
        try:
            with requests.get(first.headers["Location"], stream=True, timeout=self.timeout) as resp:
                resp.raise_for_status()
                with open(part, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        fh.write(chunk)
        except requests.RequestException as exc:
            part.unlink(missing_ok=True)
            raise SharadarError(f"bulk download of {table} failed: {type(exc).__name__}") from None
        if not zipfile.is_zipfile(part):
            part.unlink(missing_ok=True)
            raise SharadarError(f"bulk download of {table} is not a zip file")
        part.replace(dest)
        return dest

    def rows_csv(self, table: str, **params) -> str:
        """Row-level query, returned as CSV text. Use for small slices only."""
        return self._get(f"/data/{table}", params={"format": "csv", **params}).text
