"""A filing's HTML as plain text, the two sections worth comparing year to year, and
the description of the business.

Reports are large (an annual report with inline XBRL runs to several megabytes of
HTML), so the tags are stripped with regular expressions rather than a parser:
fast, and good enough for comparing wording.
"""

from __future__ import annotations

import html
import re
from collections import Counter

# Hidden XBRL facts, scripts and styles are not the report's prose.
_HIDDEN = re.compile(rb"<(ix:header|script|style|head)\b.*?</\1\s*>", re.I | re.S)
_BREAK = re.compile(rb"</?(p|div|br|tr|li|table|h[1-6]|td|hr)\b[^>]*>", re.I)
_TAG = re.compile(rb"<[^>]*>")
_SPACES = re.compile(r"[ \t\r\f\v\xa0]+")
_LINES = re.compile(r"\s*\n\s*")
# "Item 1A." at the start of a line, with whatever punctuation follows the number.
_ITEM = re.compile(r"(?im)^\s*item\s+(1a|1b|1|2|7a|7|8)\b\s*[.:–—-]?")
_WORD = re.compile(r"[a-z]{2,}")
MIN_SECTION = 1500  # characters: shorter is a table-of-contents line, not the section
SECTIONS = {
    "risk": ("1a", ("1b", "2")),  # Risk Factors, up to Unresolved Staff Comments or Properties
    "mdna": ("7", ("7a", "8")),  # Management's Discussion, up to Market Risk or Financials
}
BUSINESS = ("1", ("1a", "1b", "2"))  # Business, up to Risk Factors (before 2005, Properties)
# A quarterly report numbers its items afresh in each part. Part I: 1 Financial
# Statements, 2 Management's Discussion, 3 Market Risk, 4 Controls. Part II: 1 Legal
# Proceedings, 1A Risk Factors, then 2 to 6. Its own Item 2 is longer than Part II's.
_QUARTER_ITEM = re.compile(r"(?im)^\s*item\s+(1a|1|2|3|4|5|6)\b\s*[.:–—-]?")
QUARTERLY = {
    "mdna": ("2", ("3", "4")),  # Management's Discussion, up to Market Risk or Controls
    "risk": ("1a", ("2", "3", "4", "5", "6")),  # Risk Factors, up to the next item
}


def to_text(document: bytes) -> str:
    """The prose of an HTML (or plain text) filing, one block per line."""
    body = _HIDDEN.sub(b" ", document)
    body = _BREAK.sub(b"\n", body)
    body = _TAG.sub(b" ", body)
    text = html.unescape(body.decode("utf-8", errors="replace"))
    return _LINES.sub("\n", _SPACES.sub(" ", text)).strip()


def sections(text: str) -> dict[str, str]:
    """The risk-factors and management-discussion sections, or "" where one can't be
    found. A report names each item twice, in its table of contents and at the
    section itself, so the longest stretch from an item's heading to the next
    item's is the section."""
    marks = _marks(text)
    return {name: _longest(text, marks, item, enders)
            for name, (item, enders) in SECTIONS.items()}


def quarterly_sections(text: str) -> dict[str, str]:
    """A quarterly report's discussion and risk factors, found as sections() finds an
    annual report's. Most quarterly reports say their risk factors haven't changed
    materially, in a line or two: that is shorter than a section and comes out as ""."""
    marks = [(m.start(), m.group(1).lower()) for m in _QUARTER_ITEM.finditer(text)]
    # Part II's Item 2 in the table of contents is followed, much later, by Part I's
    # Item 3: a stretch with another heading of its own number in it isn't a section.
    mdna = _longest(text, marks, *QUARTERLY["mdna"], alone=True)
    # Part II comes after Part I: risk factors before the discussion are the table of
    # contents running on into the financial statements.
    after = text.find(mdna) + len(mdna) if mdna else len(text)
    risk = _longest(text, [m for m in marks if m[0] >= after], *QUARTERLY["risk"], alone=True)
    return {"mdna": mdna, "risk": risk}


def business(text: str) -> str:
    """The description of the business (Item 1), found as sections() finds the others:
    "" where it can't be."""
    return _longest(text, _marks(text), *BUSINESS)


def _marks(text: str) -> list[tuple[int, str]]:
    return [(m.start(), m.group(1).lower()) for m in _ITEM.finditer(text)]


def _longest(text: str, marks: list[tuple[int, str]], item: str, enders,
             alone: bool = False) -> str:
    best = ""
    for k, (start, label) in enumerate(marks):
        if label != item:
            continue
        end = next((pos for pos, later in marks[k + 1:] if later in enders), None)
        if alone and end is not None and any(
                later == item for pos, later in marks[k + 1:] if pos < end):
            continue
        if end is not None and end - start > len(best):
            best = text[start:end]
    return best if len(best) >= MIN_SECTION else ""


def passages(section: str, min_words: int = 40, max_words: int = 200) -> list[str]:
    """A section cut into passages of about a paragraph: short blocks (headings, list
    items) join what follows, and long ones are split."""
    out, current = [], []
    for block in section.split("\n"):
        current.extend(block.split())
        while len(current) >= max_words:
            out.append(" ".join(current[:max_words]))
            current = current[max_words:]
        if len(current) >= min_words:
            out.append(" ".join(current))
            current = []
    if current:
        if out and len(current) < min_words:
            out[-1] += " " + " ".join(current)
        else:
            out.append(" ".join(current))
    return out


def words(text: str) -> Counter:
    """How often each word appears (lower case, letters only, two or more)."""
    return Counter(_WORD.findall(text.lower()))
