"""What companies say each quarter: their quarterly reports (10-Q).

The annual reports show what is changing once a year, and most arrive by March. A
quarterly report carries management's discussion of the quarter, and a section of
risk factors that usually says nothing has changed materially; where it says more,
a risk was added in the middle of the year.

    fetch    every 10-Q since 2006 of the companies the models could rank, into a
             corpus of its own on the NAS (<filings dir>/quarterly/), the same way
             the annual reports are fetched, those filed under an earlier SEC
             number included
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import corpus
from .edgar import QUARTERLY, Edgar


def folder(root: Path) -> Path:
    """The quarterly corpus, beside the annual one."""
    return root / "quarterly"


def fetch(root: Path, universe: pd.DataFrame, edgar: Edgar, since: str = corpus.FULL_SINCE,
          limit: int | None = None, progress=None) -> dict:
    """Download every quarterly report not held yet, for the companies in `universe`
    and under the earlier SEC numbers the annual corpus found for them (earlier.json).
    Resumes as the annual fetch does; each report gets its company's ticker of today."""
    held = folder(root)
    got = corpus.fetch(held, universe, edgar, since, limit=limit, progress=progress,
                       forms=QUARTERLY)
    earlier = corpus.earlier_found(root)
    more = (corpus.fetch_earlier(held, earlier, edgar, since, forms=QUARTERLY)
            if len(earlier) and limit is None else {"added": 0, "failed": []})
    renamed = corpus.retick(held, universe) if (held / "index.parquet").exists() else 0
    return {"reports": len(corpus.index(held)), "added": more["added"], "renamed": renamed,
            "failed": got["failed"] + more["failed"]}
