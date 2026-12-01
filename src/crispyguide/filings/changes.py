"""How much each annual report's wording changed from the previous year's.

Two measures from the research this follows ("Lazy Prices"), each from 0 (nothing
in common) to 1 (identical), for the whole report and for its risk-factors and
management-discussion sections:

- cosine: the similarity of the two reports' word counts;
- jaccard: the share of distinct words the two reports have in common.

A company that copies last year's report scores near 1. One that rewrites its risk
factors scores lower, and that is the signal: the finding is that such companies
go on to do worse.
"""

from __future__ import annotations

import math
from collections import Counter

MIN_GAP_DAYS, MAX_GAP_DAYS = 250, 500  # "the previous year's report", give or take


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return math.nan
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    dot = sum(count * large[word] for word, count in small.items() if word in large)
    norm = math.sqrt(sum(c * c for c in a.values())) * math.sqrt(sum(c * c for c in b.values()))
    return dot / norm if norm else math.nan


def jaccard(a: Counter, b: Counter) -> float:
    if not a or not b:
        return math.nan
    return len(a.keys() & b.keys()) / len(a.keys() | b.keys())


def compare(now: dict[str, Counter], before: dict[str, Counter]) -> dict[str, float]:
    """Similarity measures between two reports, each given as the word counts of its
    parts: "all", "risk" and "mdna"."""
    out = {}
    for part, label in (("all", "sim"), ("risk", "risk"), ("mdna", "mdna")):
        out[f"{label}_cosine"] = cosine(now[part], before[part])
        out[f"{label}_jaccard"] = jaccard(now[part], before[part])
    total_now, total_before = sum(now["all"].values()), sum(before["all"].values())
    out["length_change"] = total_now / total_before - 1 if total_before else math.nan
    risk_now, risk_before = sum(now["risk"].values()), sum(before["risk"].values())
    out["risk_length_change"] = risk_now / risk_before - 1 if risk_before else math.nan
    return out


MEASURES = ("sim_cosine", "sim_jaccard", "risk_cosine", "risk_jaccard", "mdna_cosine",
            "mdna_jaccard", "length_change", "risk_length_change")
# From the embedding model on the GPU worker (embed.py), when that has been run.
SEMANTIC = ("risk_semantic", "risk_new_share", "risk_dropped_share")
# Measures where a higher value means the report changed more, not less.
HIGHER_IS_CHANGE = frozenset({"risk_new_share", "risk_dropped_share"})
