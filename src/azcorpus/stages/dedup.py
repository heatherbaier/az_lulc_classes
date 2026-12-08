"""Near-duplicate removal across all sources (methods.md A.3).

Exact duplicates (same normalized text) are grouped by hash. Near duplicates
(syndicated stories, draft vs final EAs, repeated notices) are found with MinHash
LSH on word 5-gram shingles, then confirmed by estimated Jaccard similarity.

Each cluster keeps one canonical document, chosen in this order: releasable text,
full text over abstracts/snippets/descriptions, longer text, earliest date. The
other members are recorded, not discarded, so Part B can still count how often a
story or notice was repeated.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from typing import Any

from datasketch import MinHash, MinHashLSH

log = logging.getLogger(__name__)

SHINGLE = 5
MAX_WORDS = 3000  # shingle the first N words: enough to catch reprints, bounded cost
MIN_WORDS = 50  # shorter texts only take part in exact matching
NUM_PERM = 128
_WORD = re.compile(r"[a-z0-9]+")
_PARTIAL_TEXT_FLAGS = ("text_is_abstract", "text_is_snippet", "text_is_description")


@dataclass
class Cluster:
    canonical: str
    members: list[str]
    method: str  # "exact" or "minhash"


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _minhash(words: list[str]) -> MinHash:
    words = words[:MAX_WORDS]
    shingles = {" ".join(words[i : i + SHINGLE]) for i in range(len(words) - SHINGLE + 1)}
    mh = MinHash(num_perm=NUM_PERM)
    mh.update_batch([s.encode() for s in shingles])
    return mh


def canonical_key(doc: dict[str, Any]) -> tuple:
    """Sort key: the smallest is kept as the canonical copy."""
    extra = doc.get("_extra") or {}
    partial = any(extra.get(flag) for flag in _PARTIAL_TEXT_FLAGS)
    date = doc.get("date") or (f"{doc['year']}" if doc.get("year") else "9999")
    return (not doc.get("releasable"), partial, -len(doc.get("text") or ""), str(date), doc["doc_id"])


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def find_clusters(docs: list[dict[str, Any]], threshold: float = 0.85) -> list[Cluster]:
    """Return clusters with 2+ members. `docs` need doc_id and text."""
    uf = _UnionFind()
    method: dict[str, str] = {}

    # 1. Exact duplicates by normalized-text hash.
    by_hash: dict[str, str] = {}
    words_by_id: dict[str, list[str]] = {}
    for doc in docs:
        words = _words(doc.get("text") or "")
        if not words:
            continue
        words_by_id[doc["doc_id"]] = words
        digest = hashlib.sha1(" ".join(words).encode()).hexdigest()
        if digest in by_hash:
            uf.union(by_hash[digest], doc["doc_id"])
            method[doc["doc_id"]] = "exact"
        else:
            by_hash[digest] = doc["doc_id"]

    # 2. Near duplicates with MinHash LSH (one representative per exact group).
    lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
    hashes: dict[str, MinHash] = {}
    for n, doc_id in enumerate(by_hash.values(), 1):
        words = words_by_id[doc_id]
        if len(words) < MIN_WORDS:
            continue
        mh = _minhash(words)
        for other in lsh.query(mh):
            if hashes[other].jaccard(mh) >= threshold:
                uf.union(other, doc_id)
                method.setdefault(doc_id, "minhash")
        lsh.insert(doc_id, mh)
        hashes[doc_id] = mh
        if n % 10_000 == 0:
            log.info("dedup: %d documents hashed", n)

    groups: dict[str, list[str]] = {}
    for doc_id in words_by_id:
        groups.setdefault(uf.find(doc_id), []).append(doc_id)

    by_id = {d["doc_id"]: d for d in docs}
    clusters = []
    for members in groups.values():
        if len(members) < 2:
            continue
        canonical = min(members, key=lambda i: canonical_key(by_id[i]))
        kind = "minhash" if any(method.get(m) == "minhash" for m in members) else "exact"
        clusters.append(Cluster(canonical, sorted(members), kind))
    return clusters
