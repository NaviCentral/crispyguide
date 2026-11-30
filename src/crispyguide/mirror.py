"""Copy the lake from the server to a worker over HTTP.

The server runs `cg serve-lake`; a worker runs `cg mirror http://server:8502`.
A local copy keeps model training fast and lets the worker run with the server off.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import requests

from . import store

log = logging.getLogger(__name__)
_SAFE_NAME = re.compile(r"^[a-z0-9_]+\.parquet$")


def mirror(url: str, lake: Path) -> list[str]:
    """Download tables that differ from the server's manifest. Returns the tables updated."""
    url = url.rstrip("/")
    lake.mkdir(parents=True, exist_ok=True)
    remote = requests.get(f"{url}/{store.MANIFEST}", timeout=30)
    remote.raise_for_status()
    remote_tables = remote.json()["tables"]
    local = store.read_manifest(lake)
    updated = []
    for name, meta in sorted(remote_tables.items()):
        filename = meta["file"]
        if not _SAFE_NAME.match(filename):
            raise ValueError(f"refusing unexpected file name from server: {filename!r}")
        have = local["tables"].get(name, {})
        if (
            have.get("version") == meta["version"]
            and have.get("size") == meta["size"]
            and (lake / filename).exists()
        ):
            continue
        log.info("%s: downloading %.1f MB", name, meta["size"] / 1e6)
        tmp = lake / (filename + ".tmp")
        with requests.get(f"{url}/{filename}", stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with open(tmp, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)
        if tmp.stat().st_size != meta["size"]:
            tmp.unlink()
            raise OSError(f"{name}: size mismatch, the server may be mid-update; run mirror again")
        store.replace_file(tmp, lake / filename)
        local["tables"][name] = meta
        store.write_manifest(lake, local)
        updated.append(name)
    return updated
