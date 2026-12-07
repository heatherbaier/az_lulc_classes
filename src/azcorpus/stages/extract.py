"""Stage 1: text extraction (methods.md A.2).

For documents with `file_path` and no `text`: born-digital PDFs go through
docling (or marker), and scanned PDFs through ocrmypdf/Tesseract first. Record the
extraction method and a quality score in `extra` so poor OCR can be filtered.
"""

from __future__ import annotations

import pyarrow as pa


def run(table: pa.Table) -> pa.Table:
    raise NotImplementedError("Extraction stage is not implemented yet.")
