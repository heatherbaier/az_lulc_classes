"""Stage 2: near-duplicate removal across all sources (methods.md A.3).

MinHash + LSH (datasketch) on word shingles. Keep one canonical document per
cluster, preferring releasable sources, then the earliest date; record the
cluster id and member doc_ids so syndication counts aren't lost for Part B.
"""

from __future__ import annotations

import pyarrow as pa


def run(table: pa.Table, threshold: float = 0.85) -> pa.Table:
    raise NotImplementedError("Dedup stage is not implemented yet.")
