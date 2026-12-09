"""Source-specific boilerplate removal and a simple OCR quality score."""

from __future__ import annotations

import re
from collections import Counter

# Whole lines to drop, per source. Matched against stripped lines.
BOILERPLATE: dict[str, list[re.Pattern[str]]] = {
    "federal_register": [
        re.compile(p, re.I)
        for p in (
            r"^\[Federal Register Volume .*\]$",
            r"^\[(Notices|Rules and Regulations|Proposed Rules|Presidential Documents|Unknown Section)\]$",
            r"^\[Pages? [\d\-\s]+\]$",
            r"^\[\[Page \d+\]\]$",
            r"^From the Federal Register Online via the Government (Publishing|Printing) Office.*$",
            r"^\[www\.gpo\.gov\]$",
            r"^\[FR Doc\..*\]$",
            r"^\[FR Doc .*$",
            r"^BILLING CODE [\w\-]+$",
            r"^-{5,}$",
        )
    ],
    "cronkite_news": [
        re.compile(p, re.I)
        for p in (
            r"^Cronkite News offers an audio version of this story.*$",
            r"^Republish this story.*$",
        )
    ],
    "az_luminaria": [
        re.compile(p, re.I)
        for p in (
            r"^Lee en español\.?$",
            r"^Read in English\.?$",
            r"^Republish this story.*$",
        )
    ],
}

# Common 1-2 letter English words, which count as real words in the quality score.
_SHORT_WORDS = set(
    "a i am an as at be by do go he if in is it me my no of oh on or ox so to up us we"
    " ft mi ac az ca nm nv co tx ut us".split()
)
_ALPHA = re.compile(r"^[A-Za-z]+$")
_VOWEL = re.compile(r"[aeiouyAEIOUY]")


def strip_boilerplate(text: str, source: str) -> str:
    patterns = BOILERPLATE.get(source)
    if not patterns or not text:
        return text
    lines = [ln for ln in text.splitlines() if not any(p.match(ln.strip()) for p in patterns)]
    return "\n".join(lines).strip()


def quality(text: str) -> float:
    """Share of alphabetic tokens that look like words: 3+ letters with a vowel, or a
    common short word. Clean English scores ~0.95; scrambled OCR such as
    'T MATER B RIAL BIOL FIS L SO OGI' scores ~0.6. Text with no alphabetic tokens
    (tables of numbers) scores 0.
    """
    tokens = [t.strip(".,;:!?()[]{}\"'“”‘’-–—/") for t in text.split()]
    alpha = [t for t in tokens if t and _ALPHA.match(t)]
    if not alpha:
        return 0.0
    good = sum(1 for t in alpha if (len(t) >= 3 and _VOWEL.search(t)) or t.lower() in _SHORT_WORDS)
    return good / len(alpha)


def numeric_share(text: str) -> float:
    """Share of tokens that contain a digit. Prose stays under ~0.15; data tables
    (well logs, emission tables, milepost lists) run 0.4 and up."""
    tokens = text.split()
    if not tokens:
        return 0.0
    return sum(1 for t in tokens if any(c.isdigit() for c in t)) / len(tokens)


_MONTH_YEAR = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan\.|Feb\.|Mar\.|Apr\.|Aug\.|Sept?\.|Oct\.|Nov\.|Dec\.)\s+(?:\d{1,2},\s+)?(19[6-9]\d|20[0-4]\d)\b"
)


def infer_year(text: str, max_year: int, min_count: int = 2) -> int | None:
    """Publication year for documents without a date field (NEPATEC).

    Report pages carry the issue date in running headers or footers ('Draft Solar
    PEIS 8.1-162 December 2010'), so the most frequent 'Month YYYY' is usually the
    document's date. Cited older dates are rarer than the header. The most common
    year must appear at least `min_count` times; ties go to the later year.
    Years after `max_year` (e.g. future milestones) are ignored.
    """
    years = Counter(int(y) for y in _MONTH_YEAR.findall(text) if int(y) <= max_year)
    if not years:
        return None
    year, n = max(years.items(), key=lambda kv: (kv[1], kv[0]))
    return year if n >= min_count else None
