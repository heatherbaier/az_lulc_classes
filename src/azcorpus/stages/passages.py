"""Split documents into passages and keep land-relevant ones (methods.md A.5).

Splitting: paragraphs (blank lines) within pages (form feeds, as NEPATEC text
has); short paragraphs are merged up to ~TARGET words, long ones are split at
sentence ends, and text without punctuation (some OCR) is cut into fixed windows.
Passages never cross page breaks, so each keeps its page number.

Filtering uses the seed lexicon (azcorpus.lexicon): a passage is kept if it has
enough words, reads as text (quality score), and matches one scheme or regional
term or enough generic land terms. The match is recorded but is not a class
assignment. A deterministic sample of rejected passages is kept for auditing.

Passage ids are '<doc_id>#p<n>' so a public release can list passages from
licensed sources without including their text.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from azcorpus.lexicon import Lexicon
from azcorpus.stages.clean import quality

TARGET = 200  # words
MAX = 300
_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")


@dataclass
class Chunk:
    text: str
    page: int | None
    n_words: int


def _pack(pieces: list[str], page: int | None) -> Iterator[Chunk]:
    """Greedily merge pieces into chunks of about TARGET words (at most MAX)."""
    buf: list[str] = []
    count = 0
    for piece in pieces:
        n = len(piece.split())
        if buf and count + n > MAX:
            yield Chunk(" ".join(buf), page, count)
            buf, count = [], 0
        buf.append(piece)
        count += n
        if count >= TARGET:
            yield Chunk(" ".join(buf), page, count)
            buf, count = [], 0
    if buf:
        yield Chunk(" ".join(buf), page, count)


def _split_long(paragraph: str) -> list[str]:
    pieces = []
    for sentence in _SENTENCE.split(paragraph):
        words = sentence.split()
        if len(words) <= MAX:
            pieces.append(sentence)
        else:  # no usable punctuation: fixed windows
            pieces += [" ".join(words[i : i + TARGET]) for i in range(0, len(words), TARGET)]
    return pieces


def split(text: str) -> list[Chunk]:
    pages = text.split("\f")
    paged = len(pages) > 1
    chunks: list[Chunk] = []
    for number, page_text in enumerate(pages, 1):
        pieces: list[str] = []
        for para in _PARAGRAPH.split(page_text):
            para = " ".join(para.split())
            if not para:
                continue
            pieces += _split_long(para) if len(para.split()) > MAX else [para]
        chunks += _pack(pieces, number if paged else None)
    return chunks


def _sampled(passage_id: str, rate: float) -> bool:
    digest = int(hashlib.md5(passage_id.encode()).hexdigest()[:8], 16)
    return digest / 0xFFFFFFFF < rate


def passages_for(
    doc: dict[str, Any], lexicon: Lexicon, reject_sample_rate: float = 0.02
) -> Iterator[tuple[bool, list[str], dict[str, Any] | None]]:
    """Yield (kept, reject_reasons, row) for every passage of a document.

    `row` is None for rejected passages outside the audit sample.
    """
    rules = lexicon.filter
    for n, chunk in enumerate(split(doc.get("text") or ""), 1):
        passage_id = f"{doc['doc_id']}#p{n}"
        q = quality(chunk.text)
        match = lexicon.match(chunk.text)
        reasons = []
        if chunk.n_words < rules["min_words"]:
            reasons.append("short")
        if q < rules["min_quality"]:
            reasons.append("low_quality")
        if not lexicon.is_relevant(match):
            reasons.append("no_land_terms")
        kept = not reasons
        if not kept and not _sampled(passage_id, reject_sample_rate):
            yield False, reasons, None
            continue
        yield kept, reasons, {
            "passage_id": passage_id,
            "doc_id": doc["doc_id"],
            "source": doc["source"],
            "source_type": doc["source_type"],
            "year": doc.get("year"),
            "date": doc.get("date"),
            "jurisdiction": doc.get("jurisdiction") or [],
            "page": chunk.page,
            "n_words": chunk.n_words,
            "quality": round(q, 3),
            "specific_terms": sorted(match.specific),
            "generic_terms": sorted(match.generic),
            "term_groups": sorted(match.groups),
            "releasable": bool(doc.get("releasable")),
            "reject_reasons": reasons,
            "text": chunk.text,
        }
