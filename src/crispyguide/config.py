"""Settings, read from the environment (and a .env file in the working directory)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_TABLES = (
    "descriptions",
    "tickers",
    "stocks",
    "funds",
    "actions",
    "sp500",
    "fundamentals",
    "daily",
    "metrics",
    "events",
)


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    years: str
    data_dir: Path
    notebook_dir: Path
    tables: tuple[str, ...]

    @property
    def lake(self) -> Path:
        """Parquet files plus manifest.json. This is the directory workers mirror."""
        return self.data_dir / "lake"

    @property
    def raw(self) -> Path:
        """Vendor bulk files as downloaded, kept so the lake can be rebuilt."""
        return self.data_dir / "raw"


def load() -> Settings:
    load_dotenv()
    years = os.environ.get("SHARADAR_YEARS", "5").strip().lower()
    if years not in {"5", "10", "full"}:
        # Don't echo long values: a key pasted onto the wrong line of .env would
        # otherwise be written to the service logs on every restart.
        shown = repr(years) if len(years) <= 8 else f"a {len(years)}-character value"
        raise SystemExit(f"SHARADAR_YEARS must be 5, 10 or full, not {shown}")
    tables = os.environ.get("CG_TABLES", "").strip()
    return Settings(
        api_key=os.environ.get("SHARADAR_API_KEY", "").strip() or None,
        years=years,
        data_dir=Path(os.environ.get("CG_DATA_DIR", "./data")).expanduser().resolve(),
        notebook_dir=Path(os.environ.get("CG_NOTEBOOK_DIR", "./notebooks")).expanduser().resolve(),
        tables=tuple(t.strip() for t in tables.split(",") if t.strip()) or DEFAULT_TABLES,
    )
