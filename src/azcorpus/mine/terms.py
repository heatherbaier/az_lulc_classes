"""Candidate term extraction (methods.md B.2) and passage embeddings (B.3, first half).

Every extractor writes the same long table, one row per (passage, term):
  passage_id, term (normalized, see azcorpus.mine.normalize_term), surface (as
  written, first occurrence), label (GLiNER only), score (method-specific, or null)

  background  the same noun chunks from passages the corpus build rejected as not
              about land (its audit sample); the inventory's land-association score.
  nouns       spaCy noun chunks, leading determiners/numbers dropped. Broad recall:
              every noun phrase, land-related or not; the inventory and later
              steps sort them out.
  phrases     gensim Phrases (normalized PMI): multi-word expressions that occur
              together more than chance ("active management area", "right of way").
  embed       sentence-transformer embeddings of each passage (float16, workset order).
  keyphrases  KeyBERT-style: a passage's own noun chunks scored by cosine similarity
              to the passage embedding, top_n picked with maximal marginal relevance.
              Using noun chunks as candidates avoids KeyBERT's default n-grams,
              which cross phrase boundaries ("solar farms groundwater").
  gliner      zero-shot tagging with land-type labels (sources/mining.yaml); finds
              land types the seed lexicon does not list.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections import Counter
from collections.abc import Iterator
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from azcorpus.mine import normalize_term, require, run_dir, write_manifest

log = logging.getLogger(__name__)

TERM_SCHEMA = pa.schema(
    [
        ("passage_id", pa.string()),
        ("term", pa.string()),
        ("surface", pa.string()),
        ("label", pa.string()),
        ("score", pa.float32()),
    ]
)
READ_BATCH = 20_000


class TermWriter:
    def __init__(self, workset: str, method: str) -> None:
        self.path = run_dir(workset) / f"terms_{method}.parquet"
        self.writer = pq.ParquetWriter(self.path, TERM_SCHEMA, compression="zstd")
        self.rows: list[dict[str, Any]] = []
        self.count = 0

    def add(self, passage_id: str, term: str, surface: str, label: str | None = None,
            score: float | None = None) -> None:
        self.rows.append({"passage_id": passage_id, "term": term, "surface": surface, "label": label, "score": score})
        if len(self.rows) >= 50_000:
            self.flush()

    def flush(self) -> None:
        if self.rows:
            self.writer.write_table(pa.Table.from_pylist(self.rows, schema=TERM_SCHEMA))
            self.count += len(self.rows)
            self.rows = []

    def close(self) -> int:
        self.flush()
        self.writer.close()
        return self.count


def iter_passages(workset: str, limit: int | None = None) -> Iterator[tuple[list[str], list[str]]]:
    """Yield (passage_ids, texts) in workset order, in batches."""
    path = require(workset, "workset.parquet", "workset")
    seen = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=READ_BATCH, columns=["passage_id", "text"]):
        ids, texts = batch.column("passage_id").to_pylist(), batch.column("text").to_pylist()
        if limit is not None:
            ids, texts = ids[: limit - seen], texts[: limit - seen]
        seen += len(ids)
        if ids:
            yield ids, texts
        if limit is not None and seen >= limit:
            return


# --- noun chunks -------------------------------------------------------------------

_DROP_LEADING = {"DET", "PRON", "NUM", "PUNCT", "SYM", "CCONJ", "PART", "ADP"}


def chunk_term(chunk: Any, max_words: int, keep_proper_nouns: bool) -> tuple[str, str] | None:
    """(normalized term, surface) for a spaCy noun chunk, or None to skip it."""
    tokens = list(chunk)
    while tokens and (tokens[0].pos_ in _DROP_LEADING or tokens[0].is_stop):
        tokens = tokens[1:]
    if not tokens or not any(t.is_alpha for t in tokens):
        return None
    if all(t.pos_ == "PRON" or t.is_stop for t in tokens):
        return None
    if not keep_proper_nouns and all(t.pos_ == "PROPN" for t in tokens):
        return None
    if len(tokens) > max_words:
        return None
    surface = chunk.doc[tokens[0].i : tokens[-1].i + 1].text
    term = normalize_term(surface)
    if len(term) < 3 or not any(c.isalpha() for c in term):
        return None
    return term, surface


def _load_spacy(cfg: dict[str, Any]) -> tuple[Any, int]:
    import spacy

    nlp = spacy.load(cfg.get("spacy_model", "en_core_web_sm"), disable=["ner", "lemmatizer"])
    return nlp, cfg.get("n_process") or int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))


def _extract_chunks(nlp: Any, n_process: int, cfg: dict[str, Any], batches: Any, writer: "TermWriter",
                    label: str) -> int:
    started, n = time.time(), 0
    for ids, texts in batches:
        docs = nlp.pipe(texts, batch_size=cfg.get("batch_size", 256), n_process=n_process)
        for pid, doc in zip(ids, docs):
            seen: set[str] = set()
            for chunk in doc.noun_chunks:
                hit = chunk_term(chunk, cfg.get("max_words", 5), cfg.get("keep_proper_nouns", False))
                if hit and hit[0] not in seen:
                    seen.add(hit[0])
                    writer.add(pid, hit[0], hit[1])
        n += len(ids)
        log.info("%s: %d passages (%.0f/s)", label, n, n / (time.time() - started))
    return n


def nouns(workset: str, config: dict[str, Any], limit: int | None = None) -> dict[str, Any]:
    cfg = config.get("noun_chunks") or {}
    nlp, n_process = _load_spacy(cfg)
    writer = TermWriter(workset, "noun_chunks")
    started = time.time()
    n = _extract_chunks(nlp, n_process, cfg, iter_passages(workset, limit), writer, "noun chunks")
    rows = writer.close()
    info = {"settings": cfg, "n_process": n_process, "passages": n, "rows": rows,
            "seconds": round(time.time() - started)}
    write_manifest(workset, "nouns", info)
    return info


def background(workset: str, config: dict[str, Any], limit: int | None = None) -> dict[str, Any]:
    """Noun chunks from passages the corpus build rejected as not about land
    (its audit sample, `passages_rejected_sample.parquet`, rejected only for
    no_land_terms, in region). The inventory compares term rates in the workset against
    these to score how strongly a term is tied to land text: report vocabulary
    ("section", "comment", "table") is common in both and scores low."""
    import json

    from azcorpus.store import data_dir

    corpus = json.loads(require(workset, "workset.manifest.json", "workset").read_text())["corpus_version"]
    path = data_dir() / "corpus" / corpus / "passages_rejected_sample.parquet"
    table = pq.read_table(path, columns=["passage_id", "reject_reasons", "in_region", "text"]).to_pylist()
    # Same region as the workset, so place names do not look "land-associated" merely
    # because the workset is regional.
    rows = [r for r in table if r["reject_reasons"] == ["no_land_terms"] and r["in_region"]][:limit]
    cfg = config.get("noun_chunks") or {}
    nlp, n_process = _load_spacy(cfg)
    writer = TermWriter(workset, "background")
    started = time.time()
    chunks = [rows[i : i + READ_BATCH] for i in range(0, len(rows), READ_BATCH)]
    batches = (([r["passage_id"] for r in c], [r["text"] for r in c]) for c in chunks)
    n = _extract_chunks(nlp, n_process, cfg, batches, writer, "background")
    info = {"corpus_version": corpus, "passages": n, "rows": writer.close(),
            "seconds": round(time.time() - started)}
    write_manifest(workset, "background", info)
    return info


# --- phrases -----------------------------------------------------------------------

_WORD = re.compile(r"[^\W_]+")
_URL = re.compile(r"https?://\S+|www\.\S+|\S+\.(?:org|com|gov|edu)\S*")


def _tokens(text: str) -> list[str]:
    """Lower-case word tokens, keeping accented letters ('español', 'ciénega'), with
    URLs removed."""
    return _WORD.findall(_URL.sub(" ", text).lower())


_PHRASE_DROP = {"said", "says", "say", "told", "according", "s", "t"}


def content_phrase(phrase: str) -> bool:
    """Keep collocations that start and end with content words: 'right_of_way' and
    'active_management_area' pass; 'he_said', 'more_than', 'has_been', 'it_s' don't."""
    from gensim.parsing.preprocessing import STOPWORDS

    words = phrase.split("_")
    if len(words) < 2 or any(w in _PHRASE_DROP for w in words):
        return False
    if any(any(c.isdigit() for c in w) for w in words):  # document ids, CFR citations
        return False
    edges = (words[0], words[-1])
    return all(len(w) > 1 and w not in STOPWORDS and not w.isdigit() for w in edges)


class _Sentences:
    """Re-iterable token stream over the workset, for gensim (which reads it twice)."""

    def __init__(self, workset: str, limit: int | None, transform: Any = None) -> None:
        self.workset, self.limit, self.transform = workset, limit, transform

    def __iter__(self) -> Iterator[list[str]]:
        for _, texts in iter_passages(self.workset, self.limit):
            for text in texts:
                toks = _tokens(text)
                yield self.transform[toks] if self.transform is not None else toks


def phrases(workset: str, config: dict[str, Any], limit: int | None = None) -> dict[str, Any]:
    from gensim.models.phrases import ENGLISH_CONNECTOR_WORDS, Phrases

    cfg = config.get("phrases") or {}
    kw = {"min_count": cfg.get("min_count", 20), "threshold": cfg.get("threshold", 0.5),
          "scoring": "npmi", "connector_words": ENGLISH_CONNECTOR_WORDS, "delimiter": "_"}
    started = time.time()
    bigram = Phrases(_Sentences(workset, limit), **kw).freeze()
    trigram = Phrases(_Sentences(workset, limit, transform=bigram), **kw).freeze()

    scores = {p: sc for p, sc in {**bigram.phrasegrams, **trigram.phrasegrams}.items() if content_phrase(p)}
    writer = TermWriter(workset, "phrases")
    counts: Counter = Counter()
    n = 0
    for ids, texts in iter_passages(workset, limit):
        for pid, text in zip(ids, texts):
            found = {t for t in trigram[bigram[_tokens(text)]] if t in scores}
            for t in found:
                term = normalize_term(t)
                counts[term] += 1
                writer.add(pid, term, t.replace("_", " "), score=scores.get(t))
        n += len(ids)
    rows = writer.close()

    table = pa.table({
        "term": list(counts),
        "passages": [counts[t] for t in counts],
        "npmi": [scores.get(t.replace(" ", "_")) for t in counts],
    })
    pq.write_table(table, run_dir(workset) / "phrases.parquet")
    info = {"settings": cfg, "passages": n, "phrases": len(counts), "rows": rows,
            "seconds": round(time.time() - started)}
    write_manifest(workset, "phrases", info)
    return info


# --- embeddings --------------------------------------------------------------------

def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def embed(workset: str, config: dict[str, Any], limit: int | None = None) -> dict[str, Any]:
    from sentence_transformers import SentenceTransformer

    cfg = config.get("embed") or {}
    device = _device()
    model = SentenceTransformer(cfg.get("model", "sentence-transformers/all-mpnet-base-v2"), device=device)
    started = time.time()
    chunks, ids_all = [], []
    for ids, texts in iter_passages(workset, limit):
        vecs = model.encode(texts, batch_size=cfg.get("batch_size", 128), normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False)
        chunks.append(vecs.astype(np.float16))
        ids_all += ids
        log.info("embed: %d passages on %s", len(ids_all), device)
    matrix = np.concatenate(chunks) if chunks else np.zeros((0, 0), dtype=np.float16)
    out = run_dir(workset)
    np.save(out / "embeddings.npy", matrix)
    pq.write_table(pa.table({"passage_id": ids_all}), out / "embeddings_ids.parquet")
    info = {"settings": cfg, "device": device, "passages": len(ids_all), "dim": int(matrix.shape[1]) if chunks else 0,
            "seconds": round(time.time() - started)}
    write_manifest(workset, "embed", info)
    return info


# --- keyphrases --------------------------------------------------------------------

def mmr(doc_vec: np.ndarray, cand_vecs: np.ndarray, top_n: int, diversity: float) -> list[int]:
    """Maximal marginal relevance: indices of top_n candidates that are similar to
    the passage but not to each other. Vectors are unit-normalized."""
    if len(cand_vecs) == 0:
        return []
    relevance = cand_vecs @ doc_vec
    chosen = [int(np.argmax(relevance))]
    rest = [i for i in range(len(cand_vecs)) if i != chosen[0]]
    while rest and len(chosen) < top_n:
        redundancy = (cand_vecs[rest] @ cand_vecs[chosen].T).max(axis=1)
        score = (1 - diversity) * relevance[rest] - diversity * redundancy
        best = rest[int(np.argmax(score))]
        chosen.append(best)
        rest.remove(best)
    return chosen


def keyphrases(workset: str, config: dict[str, Any], limit: int | None = None) -> dict[str, Any]:
    from sentence_transformers import SentenceTransformer

    cfg = config.get("keyphrases") or {}
    top_n, diversity, min_df = cfg.get("top_n", 5), cfg.get("diversity", 0.5), cfg.get("min_df", 3)
    out = run_dir(workset)
    embed_info_path = out / "embed.manifest.json"
    require(workset, "embeddings.npy", "embed")
    require(workset, "terms_noun_chunks.parquet", "nouns")
    import json

    model_name = json.loads(embed_info_path.read_text())["settings"].get("model")
    started = time.time()

    # Candidates: each passage's noun chunks, kept if frequent enough corpus-wide.
    nc = pq.read_table(out / "terms_noun_chunks.parquet", columns=["passage_id", "term", "surface"])
    df = Counter(nc.column("term").to_pylist())
    vocab = sorted(t for t, c in df.items() if c >= min_df)
    index = {t: i for i, t in enumerate(vocab)}
    by_passage: dict[str, list[int]] = {}
    surface: dict[int, str] = {}
    for pid, term, surf in zip(nc.column("passage_id").to_pylist(), nc.column("term").to_pylist(),
                               nc.column("surface").to_pylist()):
        i = index.get(term)
        if i is not None:
            by_passage.setdefault(pid, []).append(i)
            surface.setdefault(i, surf)
    del nc

    device = _device()
    model = SentenceTransformer(model_name, device=device)
    term_vecs = model.encode(vocab, batch_size=cfg.get("batch_size", 512), normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    log.info("keyphrases: embedded %d candidate terms on %s", len(vocab), device)

    doc_vecs = np.load(out / "embeddings.npy", mmap_mode="r")
    ids = pq.read_table(out / "embeddings_ids.parquet").column("passage_id").to_pylist()
    writer = TermWriter(workset, "keyphrases")
    n = 0
    for row, pid in enumerate(ids[:limit] if limit else ids):
        cands = by_passage.get(pid)
        if not cands:
            continue
        doc = np.asarray(doc_vecs[row], dtype=np.float32)
        cand_vecs = term_vecs[cands]
        for j in mmr(doc, cand_vecs, top_n, diversity):
            i = cands[j]
            writer.add(pid, vocab[i], surface[i], score=float(cand_vecs[j] @ doc))
        n += 1
    rows = writer.close()
    info = {"settings": cfg, "embedding_model": model_name, "device": device, "candidates": len(vocab),
            "passages": n, "rows": rows, "seconds": round(time.time() - started)}
    write_manifest(workset, "keyphrases", info)
    return info


# --- GLiNER ------------------------------------------------------------------------

def gliner(workset: str, config: dict[str, Any], limit: int | None = None) -> dict[str, Any]:
    from gliner import GLiNER

    cfg = config.get("gliner") or {}
    labels = cfg.get("labels") or ["land use", "land cover"]
    device = _device()
    model = GLiNER.from_pretrained(cfg.get("model", "urchade/gliner_medium-v2.1")).to(device)
    writer = TermWriter(workset, "gliner")
    started, n = time.time(), 0
    label_counts: Counter = Counter()
    for ids, texts in iter_passages(workset, limit):
        results = model.inference(texts, labels, threshold=cfg.get("threshold", 0.4),
                                  batch_size=cfg.get("batch_size", 16))
        for pid, ents in zip(ids, results):
            seen: set[tuple[str, str]] = set()
            for e in ents:
                term = normalize_term(e["text"])
                if len(term) < 3 or (term, e["label"]) in seen:
                    continue
                seen.add((term, e["label"]))
                label_counts[e["label"]] += 1
                writer.add(pid, term, e["text"], label=e["label"], score=float(e["score"]))
        n += len(ids)
        log.info("gliner: %d passages on %s (%.1f/s)", n, device, n / (time.time() - started))
    rows = writer.close()
    info = {"settings": cfg, "device": device, "passages": n, "rows": rows, "by_label": dict(label_counts),
            "seconds": round(time.time() - started)}
    write_manifest(workset, "gliner", info)
    return info
