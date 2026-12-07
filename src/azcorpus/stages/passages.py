"""Stage 3: split into passages and keep land-relevant ones (methods.md A.5).

Split on paragraphs (merging short ones up to ~200 words), then keep a passage if
it matches the seed lexicon or scores above a threshold on an embedding-based
relevance classifier. Passage ids are '<doc_id>#p<n>' so released passage lists
can point at licensed text without including it.
"""

from __future__ import annotations

import pyarrow as pa


def run(table: pa.Table) -> pa.Table:
    raise NotImplementedError("Passage stage is not implemented yet.")
