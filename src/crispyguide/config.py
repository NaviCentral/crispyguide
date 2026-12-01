"""Settings, read from the environment (and a .env file in the working directory)."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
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
    "insiders",
)


@dataclass(frozen=True)
class Settings:
    api_key: str | None = field(repr=False)  # keys never show when settings are printed
    years: str
    data_dir: Path
    notebook_dir: Path
    tables: tuple[str, ...]
    nas_dir: Path = Path.home() / "nas"
    filings_dir: Path | None = None  # default: filings/ on the NAS
    # Who we tell the SEC we are when fetching filings: a name and an email address.
    sec_contact: str | None = None
    # For economic and market series from FRED (fred.py); without it that source is skipped.
    fred_key: str | None = field(default=None, repr=False)

    def nas(self) -> Path | None:
        """The NAS share, for bulk data too big for this machine's own disk (text
        corpora, vendor archives), or None when it isn't mounted. The lake and the
        small databases stay on local disk. Mounted by deploy/macos/setup-nas.sh on
        the server and deploy/wsl/setup-nas.sh on a worker."""
        return self.nas_dir if os.path.ismount(self.nas_dir) else None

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
        nas_dir=Path(os.environ.get("CG_NAS_DIR") or "~/nas").expanduser(),
        filings_dir=(Path(os.environ["CG_FILINGS_DIR"]).expanduser()
                     if os.environ.get("CG_FILINGS_DIR") else None),
        sec_contact=os.environ.get("CG_SEC_CONTACT", "").strip() or None,
        fred_key=os.environ.get("FRED_API_KEY", "").strip() or None,
    )


def nas_status(settings: Settings) -> tuple[bool, str]:
    """Whether this process can use the NAS share, and a line saying so."""
    folder = settings.nas_dir
    if not os.path.ismount(folder):
        return False, f"not mounted at {folder}"
    try:
        os.listdir(folder)
        usage = shutil.disk_usage(folder)
    except OSError as exc:
        return False, f"mounted at {folder}, but this process can't read it ({exc.strerror})"
    return True, (f"mounted at {folder}, {usage.free / 1e12:.2f} TB free of "
                  f"{usage.total / 1e12:.2f} TB")
