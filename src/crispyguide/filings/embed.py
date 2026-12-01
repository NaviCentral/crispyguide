"""What is new in each report's risk factors, by meaning rather than by wording.

Word counts can't tell a reworded paragraph from a new one. Here each risk-factors
section is cut into passages, a sentence-embedding model turns each passage into a
vector, and every passage is matched to the most similar passage in the previous
year's report:

- risk_semantic: the average of those best matches (1 = everything was said before);
- risk_new_share: the share of this year's text with no close match last year
  (new risks), weighted by length;
- risk_dropped_share: the share of last year's text with no close match this year.

This is the GPU's job, so it runs on the worker: `cg filings embed`. It reads the
reports from the NAS and writes <filings dir>/semantic.parquet there, which
`cg filings measure` on the server folds into its table. Each report's passage
vectors are kept on the NAS too, so a rerun only embeds what is new.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import changes as measures
from . import corpus, text

MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small, fast, 384 numbers a passage
CLOSE = 0.7  # cosine similarity at or above which a passage "was said before"
MAX_PASSAGES = 600  # per report: a guard against a parse that swallowed the whole filing
COLUMNS = ["cik", "accession", "passages", "risk_semantic", "risk_new_share",
           "risk_dropped_share"]


def encoder(model: str = MODEL, device: str | None = None, batch: int = 256):
    """A function from passages to unit-length vectors, using sentence-transformers."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ValueError("sentence-transformers isn't installed; install crispyguide with the "
                         "filings extra on the GPU worker") from None
    loaded = SentenceTransformer(model, device=device)

    def encode(passages: list[str]) -> np.ndarray:
        return np.asarray(loaded.encode(passages, batch_size=batch, normalize_embeddings=True,
                                        show_progress_bar=False), dtype=np.float32)

    return encode


def _vectors(root: Path, cik: int, accession: str, encode) -> tuple[np.ndarray, np.ndarray]:
    """A report's risk-factor passages as vectors, and each passage's length in words."""
    cached = root / "vectors" / f"{int(cik):010d}" / f"{accession}.npz"
    if cached.exists():
        with np.load(cached) as saved:
            return saved["vectors"].astype(np.float32), saved["lengths"]
    passages = text.passages(corpus.parts(root, cik, accession)["risk"])[:MAX_PASSAGES]
    lengths = np.array([len(p.split()) for p in passages], dtype=np.int32)
    vectors = encode(passages) if passages else np.zeros((0, 1), dtype=np.float32)
    cached.parent.mkdir(parents=True, exist_ok=True)
    tmp = cached.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, vectors=vectors.astype(np.float16), lengths=lengths)
    os.replace(tmp, cached)
    return vectors, lengths


def compare(now, before) -> dict[str, float]:
    """The three measures for one report against the previous one; each argument is
    (vectors, lengths)."""
    (a, a_len), (b, b_len) = now, before
    if not len(a) or not len(b):
        return {"risk_semantic": np.nan, "risk_new_share": np.nan, "risk_dropped_share": np.nan}
    close = a.astype(np.float32) @ b.astype(np.float32).T
    best_now, best_before = close.max(axis=1), close.max(axis=0)
    return {
        "risk_semantic": float(np.average(best_now, weights=a_len)),
        "risk_new_share": float(a_len[best_now < CLOSE].sum() / a_len.sum()),
        "risk_dropped_share": float(b_len[best_before < CLOSE].sum() / b_len.sum()),
    }


def run(root: Path, encode, progress=None) -> pd.DataFrame:
    """Measure every report held against the same company's previous one, and save
    <filings dir>/semantic.parquet."""
    held = corpus.index(root).sort_values(["cik", "period", "filed"])
    rows, done = [], 0
    groups = list(held.groupby("cik"))
    for _, group in groups:
        before, before_period = None, None
        for r in group.itertuples():
            try:
                now = _vectors(root, r.cik, r.accession, encode)
            except Exception:  # an unreadable report: it has no measure, nor has the next
                before = None
                continue
            period = pd.Timestamp(r.period or r.filed)
            row = {"cik": r.cik, "accession": r.accession, "passages": len(now[0])}
            if before is not None and \
                    measures.MIN_GAP_DAYS <= (period - before_period).days <= measures.MAX_GAP_DAYS:
                row.update(compare(now, before))
            rows.append(row)
            before, before_period = now, period
        done += 1
        if progress and (done % 25 == 0 or done == len(groups)):
            progress(done, len(groups))
    table = pd.DataFrame(rows, columns=COLUMNS)
    tmp = root / "semantic.parquet.tmp"
    table.to_parquet(tmp, index=False)
    os.replace(tmp, root / "semantic.parquet")
    return table
