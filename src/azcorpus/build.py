"""`azcorpus build`: raw connector output -> a versioned corpus.

Writes <data_dir>/corpus/<version>/:
  documents.parquet          canonical documents (one per duplicate cluster), with text
  duplicates.parquet         every non-canonical copy -> its canonical doc_id (no text)
  passages.parquet           kept passages, with matched seed terms
  passages_rejected_sample.parquet   audit sample of rejected passages, with reasons
  manifest.json              parameters, lexicon hash, git commit, counts per source/stage
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from azcorpus import __version__
from azcorpus.lexicon import Lexicon
from azcorpus.stages import dedup, extract
from azcorpus.stages.clean import fix_letter_spacing, infer_year, strip_boilerplate
from azcorpus.stages.passages import passages_for
from azcorpus.store import ARROW_SCHEMA, data_dir, read_raw

log = logging.getLogger(__name__)

DOCUMENT_SCHEMA = ARROW_SCHEMA.append(pa.field("cluster_size", pa.int32())).append(
    pa.field("dedup_method", pa.string())
)
DUPLICATE_SCHEMA = pa.schema(
    [
        ("doc_id", pa.string()),
        ("canonical_id", pa.string()),
        ("source", pa.string()),
        ("date", pa.date32()),
        ("year", pa.int32()),
        ("title", pa.string()),
        ("dedup_method", pa.string()),
    ]
)
PASSAGE_SCHEMA = pa.schema(
    [
        ("passage_id", pa.string()),
        ("doc_id", pa.string()),
        ("source", pa.string()),
        ("source_type", pa.string()),
        ("year", pa.int32()),
        ("date", pa.date32()),
        ("jurisdiction", pa.list_(pa.string())),
        ("page", pa.int32()),
        ("n_words", pa.int32()),
        ("quality", pa.float32()),
        ("specific_terms", pa.list_(pa.string())),
        ("generic_terms", pa.list_(pa.string())),
        ("term_groups", pa.list_(pa.string())),
        ("releasable", pa.bool_()),
        ("reject_reasons", pa.list_(pa.string())),
        ("places", pa.string()),
        ("doc_region_share", pa.float32()),
        ("in_region", pa.bool_()),
        ("year_inferred", pa.bool_()),
        ("text", pa.large_string()),
    ]
)


# Earliest plausible year when inferring dates from text (NEPA dates from 1970, so
# earlier "Month YYYY" strings in NEPATEC are citations).
MIN_YEAR = {"nepatec": 1970}


class _BatchWriter:
    def __init__(self, path: Path, schema: pa.Schema, batch_size: int = 5000) -> None:
        self.path, self.schema, self.batch_size = path, schema, batch_size
        self.rows: list[dict[str, Any]] = []
        self.writer: pq.ParquetWriter | None = None
        self.count = 0

    def add(self, row: dict[str, Any]) -> None:
        self.rows.append(row)
        if len(self.rows) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.path, self.schema, compression="zstd")
        self.writer.write_table(pa.Table.from_pylist(self.rows, schema=self.schema))
        self.count += len(self.rows)
        self.rows = []

    def close(self) -> None:
        self.flush()
        if self.writer is None:  # still write an empty file with the right columns
            pq.write_table(self.schema.empty_table(), self.path)
        else:
            self.writer.close()


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True,
            cwd=Path(__file__).resolve().parent,
        )
        return out.stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def load_documents(sources: list[str] | None = None) -> list[dict[str, Any]]:
    """All raw documents, keeping the most recently fetched copy of each doc_id."""
    table = read_raw()
    rows = table.to_pylist()
    if sources:
        rows = [r for r in rows if r["source"] in sources]
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        prev = latest.get(row["doc_id"])
        if prev is None or row["fetched_at"] > prev["fetched_at"]:
            latest[row["doc_id"]] = row
    for row in latest.values():
        row["_extra"] = json.loads(row["extra"]) if row.get("extra") else {}
    return list(latest.values())


def build(
    version: str,
    sources: list[str] | None = None,
    overwrite: bool = False,
    lexicon_path: str | None = None,
    dedup_threshold: float = 0.85,
    reject_sample_rate: float = 0.02,
) -> dict[str, Any]:
    out = data_dir() / "corpus" / version
    if out.exists():
        if not overwrite:
            raise SystemExit(f"{out} exists; pass --overwrite or choose a new version")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    lexicon = Lexicon.load(lexicon_path)
    counts: dict[str, Counter] = defaultdict(Counter)
    started = dt.datetime.now(dt.timezone.utc)

    # 1. Collect
    docs = load_documents(sources)
    for d in docs:
        counts[d["source"]]["documents_raw_unique"] += 1
    log.info("Loaded %d unique raw documents", len(docs))

    # 2. Clean + extract
    can_extract = extract.available()
    usable = []
    for d in docs:
        needs_file_text = d.get("file_path") and (not d.get("text") or d["_extra"].get("text_is_description"))
        if needs_file_text:
            text = extract.extract(d) if can_extract else None
            if text:
                d["text"] = text
                d["_extra"]["text_is_description"] = False
                counts[d["source"]]["extracted"] += 1
            else:
                counts[d["source"]]["needs_extraction"] += 1
        d["text"] = strip_boilerplate(d.get("text") or "", d["source"])
        d["text"], fixed, unfixable = fix_letter_spacing(d["text"])
        counts[d["source"]]["letter_spaced_lines_fixed"] += fixed
        counts[d["source"]]["letter_spaced_lines_unfixable"] += unfixable
        if not d.get("year"):  # NEPATEC has no date field; read it from page headers
            year = infer_year(d["text"], max_year=started.year, min_year=MIN_YEAR.get(d["source"], 1960))
            if year:
                d["year"] = year
                d["_extra"]["year_inferred"] = True
                counts[d["source"]]["year_inferred"] += 1
        if d["text"].strip():
            usable.append(d)
        else:
            counts[d["source"]]["dropped_no_text"] += 1

    # 3. Dedup
    clusters = dedup.find_clusters(usable, threshold=dedup_threshold)
    by_id = {d["doc_id"]: d for d in usable}
    duplicate_of: dict[str, tuple[str, str]] = {}
    cluster_info: dict[str, tuple[int, str]] = {}
    for c in clusters:
        cluster_info[c.canonical] = (len(c.members), c.method)
        for m in c.members:
            if m != c.canonical:
                duplicate_of[m] = (c.canonical, c.method)

    docs_out = _BatchWriter(out / "documents.parquet", DOCUMENT_SCHEMA, batch_size=500)
    dups_out = _BatchWriter(out / "duplicates.parquet", DUPLICATE_SCHEMA)
    canonical = []
    for d in usable:
        if d["doc_id"] in duplicate_of:
            canon, method = duplicate_of[d["doc_id"]]
            counts[d["source"]]["duplicates"] += 1
            dups_out.add({
                "doc_id": d["doc_id"], "canonical_id": canon, "source": d["source"], "date": d.get("date"),
                "year": d.get("year"), "title": d.get("title"), "dedup_method": method,
            })
            continue
        size, method = cluster_info.get(d["doc_id"], (1, None))
        d["extra"] = json.dumps(d["_extra"], default=str) if d["_extra"] else None
        docs_out.add({**{k: d.get(k) for k in ARROW_SCHEMA.names}, "cluster_size": size, "dedup_method": method})
        counts[d["source"]]["documents_canonical"] += 1
        canonical.append(d)
    docs_out.close()
    dups_out.close()
    log.info("%d canonical documents, %d duplicates in %d clusters", len(canonical), len(duplicate_of), len(clusters))

    # 4. Passages
    kept_out = _BatchWriter(out / "passages.parquet", PASSAGE_SCHEMA)
    rejected_out = _BatchWriter(out / "passages_rejected_sample.parquet", PASSAGE_SCHEMA)
    term_counts: Counter = Counter()
    for n, d in enumerate(canonical, 1):
        for kept, reasons, row in passages_for(d, lexicon, reject_sample_rate):
            c = counts[d["source"]]
            c["passages_total"] += 1
            if kept:
                c["passages_kept"] += 1
                c["passages_kept_in_region"] += row["in_region"]
                term_counts.update(row["specific_terms"])
                kept_out.add(row)
            else:
                for r in reasons:
                    c[f"passages_rejected_{r}"] += 1
                if row is not None:
                    rejected_out.add(row)
        c = counts[d["source"]]
        share = d["_places"].region_share
        scope = "no_places" if share is None else "region" if share >= 0.5 else "mostly_elsewhere"
        c[f"documents_{scope}"] += 1
        if n % 1000 == 0:
            log.info("passages: %d / %d documents", n, len(canonical))
    kept_out.close()
    rejected_out.close()

    manifest = {
        "version": version,
        "built_at": started.isoformat(),
        "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "azcorpus_version": __version__,
        "git_commit": _git_commit(),
        "sources": sorted(counts),
        "params": {
            "dedup_threshold": dedup_threshold,
            "reject_sample_rate": reject_sample_rate,
            "lexicon": lexicon.source,
            "lexicon_digest": lexicon.digest,
            "filter": lexicon.filter,
            "pdf_extraction": "docling" if can_extract else "unavailable",
        },
        "counts": {src: dict(c) for src, c in sorted(counts.items())},
        "totals": dict(sum(counts.values(), Counter())),
        "top_specific_terms": term_counts.most_common(50),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return manifest
