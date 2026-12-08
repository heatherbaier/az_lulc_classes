"""Source-specific boilerplate removal and a simple OCR quality score."""

from __future__ import annotations

import re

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
