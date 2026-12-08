"""Write connector output to Parquet, plus a JSON manifest per run.

Layout: <data_dir>/raw/<source>/<run_id>.parquet and <run_id>.manifest.json
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from azcorpus import __version__
from azcorpus.schema import Document

ARROW_SCHEMA = pa.schema(
    [
        ("doc_id", pa.string()),
        ("source", pa.string()),
        ("native_id", pa.string()),
        ("source_type", pa.string()),
        ("title", pa.string()),
        ("url", pa.string()),
        ("date", pa.date32()),
        ("year", pa.int32()),
        ("publisher", pa.string()),
        ("authors", pa.list_(pa.string())),
        ("jurisdiction", pa.list_(pa.string())),
        ("language", pa.string()),
        ("text", pa.large_string()),
        ("file_path", pa.string()),
        ("license", pa.string()),
        ("releasable", pa.bool_()),
        ("query", pa.string()),
        ("fetched_at", pa.timestamp("us", tz="UTC")),
        ("extra", pa.string()),  # JSON-encoded
    ]
)


def data_dir() -> Path:
    return Path(os.environ.get("AZCORPUS_DATA", "data"))


def make_run_id(label: str | None = None) -> str:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if not label:
        return stamp
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:40]
    return f"{stamp}_{slug}"


def _row(doc: Document) -> dict[str, Any]:
    row = doc.model_dump()
    row["source_type"] = doc.source_type.value
    row["extra"] = json.dumps(doc.extra, default=str) if doc.extra else None
    return row


class RunWriter:
    """Streams documents to one Parquet file in batches, skipping repeated doc_ids."""

    def __init__(self, source: str, run_id: str, params: dict[str, Any], batch_size: int = 500):
        self.dir = data_dir() / "raw" / source
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{run_id}.parquet"
        self.manifest_path = self.dir / f"{run_id}.manifest.json"
        self.source, self.run_id, self.params = source, run_id, params
        self.batch_size = batch_size
        self._batch: list[dict[str, Any]] = []
        self._seen: set[str] = set()
        self._writer: pq.ParquetWriter | None = None
        self.n_written = 0
        self.n_duplicates = 0
        self.started_at = dt.datetime.now(dt.timezone.utc)

    @property
    def n_accepted(self) -> int:
        """Documents accepted so far, including the batch not yet flushed."""
        return self.n_written + len(self._batch)

    def write(self, docs: Iterable[Document]) -> None:
        for doc in docs:
            if doc.doc_id in self._seen:
                self.n_duplicates += 1
                continue
            self._seen.add(doc.doc_id)
            self._batch.append(_row(doc))
            if len(self._batch) >= self.batch_size:
                self._flush()

    def _flush(self) -> None:
        if not self._batch:
            return
        table = pa.Table.from_pylist(self._batch, schema=ARROW_SCHEMA)
        if self._writer is None:
            self._writer = pq.ParquetWriter(self.path, ARROW_SCHEMA, compression="zstd")
        self._writer.write_table(table)
        self.n_written += len(self._batch)
        self._batch = []

    def close(self, status: str = "complete", error: str | None = None) -> dict[str, Any]:
        self._flush()
        if self._writer is not None:
            self._writer.close()
        manifest = {
            "source": self.source,
            "run_id": self.run_id,
            "status": status,
            "error": error,
            "params": self.params,
            "n_documents": self.n_written,
            "n_duplicates_skipped": self.n_duplicates,
            "started_at": self.started_at.isoformat(),
            "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "azcorpus_version": __version__,
            "file": self.path.name if self.n_written else None,
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
        return manifest

    def __enter__(self) -> RunWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc is None:
            self.close()
        else:
            # Keep what was fetched before the failure; the manifest records the error.
            self.close(status="failed", error=f"{exc_type.__name__}: {exc}")


def read_raw(source: str | None = None) -> pa.Table:
    """Load all raw Parquet files (optionally for one source) as a single table."""
    root = data_dir() / "raw"
    pattern = f"{source}/*.parquet" if source else "*/*.parquet"
    files = sorted(root.glob(pattern))
    if not files:
        return ARROW_SCHEMA.empty_table()
    return pa.concat_tables(pq.read_table(f, schema=ARROW_SCHEMA) for f in files)
