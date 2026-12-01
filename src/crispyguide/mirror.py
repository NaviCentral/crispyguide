"""Copy the lake from the server to a worker over HTTP.

The server runs `cg serve-lake`; a worker runs `cg mirror http://server:8502`.
A local copy keeps model training fast and lets the worker run with the server off.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import requests

from . import store

log = logging.getLogger(__name__)
_SAFE_NAME = re.compile(r"^[a-z0-9_]+\.parquet$")
WAIT_SECONDS = 90  # a just-restarted lake server can take half a minute to answer


def _manifest(url: str, wait: float = WAIT_SECONDS, sleep=time.sleep) -> dict:
    """The server's manifest, waiting a little for a server that is still starting."""
    waited = 0.0
    while True:
        try:
            resp = requests.get(f"{url}/{store.MANIFEST}", timeout=10)
            resp.raise_for_status()
            return resp.json()
        except requests.ConnectionError:
            if waited >= wait:
                raise
            log.info("lake server at %s isn't answering yet; trying again in 10 s", url)
            sleep(10)
            waited += 10


def mirror(url: str, lake: Path) -> list[str]:
    """Download tables that differ from the server's manifest. Returns the tables updated."""
    url = url.rstrip("/")
    lake.mkdir(parents=True, exist_ok=True)
    remote_tables = _manifest(url)["tables"]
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
