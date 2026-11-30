"""The data lake: one Parquet file per table plus manifest.json, queried with DuckDB."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from .sharadar import TableSchema

MANIFEST = "manifest.json"


def quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _lit(path: Path) -> str:
    return "'" + path.as_posix().replace("'", "''") + "'"


def replace_file(src: Path, dst: Path) -> None:
    # On Windows the rename fails while a reader has the file open, so retry briefly.
    for attempt in range(10):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.5)


def read_manifest(lake: Path) -> dict:
    path = lake / MANIFEST
    if not path.exists():
        return {"tables": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest(lake: Path, manifest: dict) -> None:
    tmp = lake / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    replace_file(tmp, lake / MANIFEST)


def csv_to_parquet(csv_path: Path, schema: TableSchema, lake: Path) -> int:
    """Load a vendor CSV into lake/<table>.parquet with the vendor's types. Returns row count."""
    lake.mkdir(parents=True, exist_ok=True)
    with open(csv_path, encoding="utf-8", newline="") as fh:
        header = [c.strip().strip('"') for c in fh.readline().rstrip("\r\n").split(",")]
    # Columns the schema does not know about are kept as text rather than guessed.
    known = {c: schema.columns.get(c, "VARCHAR") for c in header}
    # Integers are read as DOUBLE first because a bulk file may write them as 1.0 or 1e9.
    read_types = {c: "DOUBLE" if t == "BIGINT" else t for c, t in known.items()}
    select = ", ".join(
        f"CAST({quote(c)} AS BIGINT) AS {quote(c)}" if t == "BIGINT" else quote(c)
        for c, t in known.items()
    )
    columns = ", ".join(f"'{c}': '{t}'" for c, t in read_types.items())
    order = ", ".join(quote(c) for c in schema.primary_key if c in known)
    out = lake / f"{schema.table}.parquet"
    tmp = lake / f"{schema.table}.parquet.tmp"
    con = duckdb.connect()
    try:
        con.execute(
            f"COPY (SELECT {select} FROM read_csv({_lit(csv_path)}, header=true, "
            f"columns={{{columns}}}, nullstr='') "
            + (f"ORDER BY {order}" if order else "")
            + f") TO {_lit(tmp)} (FORMAT parquet, COMPRESSION zstd)"
        )
        rows = con.execute(f"SELECT count(*) FROM read_parquet({_lit(tmp)})").fetchone()[0]
    finally:
        con.close()
    replace_file(tmp, out)
    return rows


def record_table(lake: Path, schema: TableSchema, *, rows: int, version: str, source: str) -> None:
    manifest = read_manifest(lake)
    manifest["tables"][schema.table] = {
        "file": f"{schema.table}.parquet",
        "size": (lake / f"{schema.table}.parquet").stat().st_size,
        "rows": rows,
        "version": version,
        "source": source,
        "primary_key": list(schema.primary_key),
        "synced_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_manifest(lake, manifest)


def connect(lake: Path, *, sandbox: bool = False) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with one view per table in the lake.

    With sandbox=True the connection can read files inside the lake and nothing
    else, which is what the web SQL console and natural language queries use.
    """
    con = duckdb.connect()
    for name, meta in sorted(read_manifest(lake)["tables"].items()):
        path = lake / meta["file"]
        if path.exists():
            con.execute(f"CREATE VIEW {quote(name)} AS SELECT * FROM read_parquet({_lit(path)})")
    if sandbox:
        con.execute(f"SET allowed_directories = [{_lit(lake)}]")
        con.execute("SET enable_external_access = false")
        con.execute("SET lock_configuration = true")
    return con
