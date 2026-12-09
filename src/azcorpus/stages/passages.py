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
from azcorpus.stages import geo
from azcorpus.stages.clean import numeric_share, quality
from azcorpus.text import language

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


_ENDS_SENTENCE = re.compile(r"[.!?:;\"”')\]]$")


def split(text: str) -> list[Chunk]:
    """Chunks within pages. A page's last chunk that stops mid-sentence and is
    shorter than TARGET is carried onto the next page (keeping its start page),
    so sentences cut by a page break are not dropped as too short."""
    pages = text.split("\f")
    paged = len(pages) > 1
    chunks: list[Chunk] = []
    carry: Chunk | None = None
    for number, page_text in enumerate(pages, 1):
        pieces: list[str] = []
        for para in _PARAGRAPH.split(page_text):
            para = " ".join(para.split())
            if not para:
                continue
            pieces += _split_long(para) if len(para.split()) > MAX else [para]
        page_chunks = list(_pack(pieces, number if paged else None))
        if carry is not None:
            if page_chunks and carry.n_words + page_chunks[0].n_words <= MAX:
                first = page_chunks[0]
                page_chunks[0] = Chunk(f"{carry.text} {first.text}", carry.page, carry.n_words + first.n_words)
            else:
                chunks.append(carry)
            carry = None
        if (paged and number < len(pages) and page_chunks and page_chunks[-1].n_words < TARGET
                and not _ENDS_SENTENCE.search(page_chunks[-1].text)):
            carry = page_chunks.pop()
        chunks += page_chunks
    if carry is not None:
        chunks.append(carry)
    return chunks


def _sampled(passage_id: str, rate: float) -> bool:
    digest = int(hashlib.md5(passage_id.encode()).hexdigest()[:8], 16)
    return digest / 0xFFFFFFFF < rate


def passages_for(
    doc: dict[str, Any], lexicon: Lexicon, reject_sample_rate: float = 0.02
) -> Iterator[tuple[bool, list[str], dict[str, Any] | None]]:
    """Yield (kept, reject_reasons, row) for every passage of a document.

    `row` is None for rejected passages outside the audit sample. Place tags
    (stages/geo.py) are recorded but do not reject passages: `in_region` is a
    column for Part B to filter on. The document's place counts are added to
    `doc["_places"]` as a side effect.
    """
    rules = lexicon.filter
    chunks = split(doc.get("text") or "")
    chunk_places = [geo.places(c.text) for c in chunks]
    doc_places = geo.Places()
    for p in chunk_places:
        doc_places += p
    doc["_places"] = doc_places
    share = doc_places.region_share
    for n, (chunk, where) in enumerate(zip(chunks, chunk_places), 1):
        passage_id = f"{doc['doc_id']}#p{n}"
        q = quality(chunk.text)
        match = lexicon.match(chunk.text)
        reasons = []
        if language(chunk.text) != "en":  # the lexicon and quality score are English-only
            reasons.append("not_english")
        if chunk.n_words < rules["min_words"]:
            reasons.append("short")
        if q < rules["min_quality"] and "not_english" not in reasons:
            reasons.append("low_quality")
        if numeric_share(chunk.text) > rules["max_numeric"]:
            reasons.append("table")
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
            "places": where.label,
            "doc_region_share": None if share is None else round(share, 3),
            "in_region": geo.in_region(where, share, local=doc["source"] in geo.LOCAL_SOURCES),
            "year_inferred": bool(doc.get("_extra", {}).get("year_inferred")),
            "text": chunk.text,
        }
