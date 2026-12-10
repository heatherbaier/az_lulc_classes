"""Choose the passages Part B mines, and weight them (methods.md B, step 0).

From a built corpus version:
  1. keep in-region passages (`in_region`, stages/geo.py), unless disabled;
  2. cap passages per group: a NEPATEC project (one EIS has many volumes), or a
     document for other sources. Selection is by a stable hash of the passage id,
     so the same passages are chosen on every run and in every later step;
  3. attach weights, so later counts can be reported either way:
       group_weight        group size / passages kept from it (undoes the cap)
       source_type_weight  makes each source type count equally in totals

Nothing in the corpus is changed or deleted.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter, defaultdict
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from azcorpus.mine import run_dir, write_manifest
from azcorpus.store import data_dir

log = logging.getLogger(__name__)

COLUMNS = [
    "passage_id", "doc_id", "source", "source_type", "year", "page", "places", "in_region",
    "specific_terms", "generic_terms", "text",
]
SCHEMA = pa.schema(
    [
        ("passage_id", pa.string()),
        ("doc_id", pa.string()),
        ("group_id", pa.string()),
        ("source", pa.string()),
        ("source_type", pa.string()),
        ("year", pa.int32()),
        ("decade", pa.int32()),
        ("page", pa.int32()),
        ("places", pa.string()),
        ("specific_terms", pa.list_(pa.string())),
        ("generic_terms", pa.list_(pa.string())),
        ("group_weight", pa.float32()),
        ("source_type_weight", pa.float32()),
        ("text", pa.large_string()),
    ]
)


def _rank(passage_id: str) -> str:
    return hashlib.md5(passage_id.encode()).hexdigest()


def _groups(corpus_dir) -> dict[str, str]:
    """doc_id -> group id: NEPATEC project id where known, else the doc_id."""
    docs = pq.read_table(corpus_dir / "documents.parquet", columns=["doc_id", "source", "extra"]).to_pylist()
    groups = {}
    for d in docs:
        extra = json.loads(d["extra"]) if d.get("extra") else {}
        project = extra.get("project_id") if d["source"] == "nepatec" else None
        groups[d["doc_id"]] = f"nepatec-project:{project}" if project else d["doc_id"]
    return groups


def make_workset(
    corpus_version: str, name: str | None, config: dict[str, Any], overwrite: bool = False
) -> dict[str, Any]:
    settings = config.get("workset") or {}
    cap = settings.get("cap_per_group")
    in_region_only = settings.get("in_region_only", True)
    name = name or f"{corpus_version}"

    corpus_dir = data_dir() / "corpus" / corpus_version
    passages_path = corpus_dir / "passages.parquet"
    if not passages_path.exists():
        raise SystemExit(f"No corpus at {corpus_dir}; run `azcorpus build {corpus_version}` first")
    if "in_region" not in pq.read_schema(passages_path).names:
        raise SystemExit(f"{corpus_version} predates place tagging; rebuild it with the current code")
    out_dir = run_dir(name)
    out = out_dir / "workset.parquet"
    if out.exists() and not overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite or choose another --name")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pass 1: ids only, to choose passages without holding all text in memory.
    meta = pq.read_table(passages_path, columns=["passage_id", "doc_id", "source", "source_type", "in_region"])
    groups = _groups(corpus_dir)
    members: dict[str, list[tuple[str, str]]] = defaultdict(list)
    counts: dict[str, Counter] = defaultdict(Counter)
    for pid, doc, source, region in zip(
        meta.column("passage_id").to_pylist(), meta.column("doc_id").to_pylist(),
        meta.column("source").to_pylist(), meta.column("in_region").to_pylist(),
    ):
        counts[source]["passages_corpus"] += 1
        if in_region_only and not region:
            continue
        counts[source]["passages_in_scope"] += 1
        members[groups.get(doc, doc)].append((_rank(pid), pid))

    chosen: dict[str, tuple[str, float]] = {}
    for group, items in members.items():
        items.sort()
        keep = items[:cap] if cap else items
        weight = len(items) / len(keep)
        for _, pid in keep:
            chosen[pid] = (group, weight)
    del members

    # Source-type weights: each type contributes equally to weighted totals.
    type_of = dict(zip(meta.column("passage_id").to_pylist(), meta.column("source_type").to_pylist()))
    per_type = Counter(type_of[p] for p in chosen)
    type_weight = {t: len(chosen) / (len(per_type) * n) for t, n in per_type.items()}
    del meta, type_of

    # Pass 2: stream the corpus and write the chosen passages.
    writer = pq.ParquetWriter(out, SCHEMA, compression="zstd")
    n_written = 0
    groups_kept: dict[str, set] = defaultdict(set)
    for batch in pq.ParquetFile(passages_path).iter_batches(batch_size=20_000, columns=COLUMNS):
        rows = []
        for r in batch.to_pylist():
            hit = chosen.get(r["passage_id"])
            if hit is None:
                continue
            group, weight = hit
            counts[r["source"]]["passages_workset"] += 1
            groups_kept[r["source"]].add(group)
            rows.append({
                **{k: r[k] for k in COLUMNS if k != "in_region"},
                "group_id": group,
                "decade": (r["year"] // 10) * 10 if r["year"] else None,
                "group_weight": weight,
                "source_type_weight": type_weight[r["source_type"]],
            })
        if rows:
            writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
            n_written += len(rows)
    writer.close()
    for source, g in groups_kept.items():
        counts[source]["groups"] = len(g)

    info = {
        "corpus_version": corpus_version,
        "settings": settings,
        "passages": n_written,
        "source_type_weights": type_weight,
        "counts": {s: dict(c) for s, c in sorted(counts.items())},
    }
    write_manifest(name, "workset", info)
    log.info("Workset %s: %d passages from %s", name, n_written, corpus_version)
    return info


def read_workset(name: str, columns: list[str] | None = None) -> pa.Table:
    from azcorpus.mine import require

    return pq.read_table(require(name, "workset.parquet", "workset"), columns=columns)
