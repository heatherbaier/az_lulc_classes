"""Text extraction for documents that arrived as files (methods.md A.2).

Applies to documents with `file_path` and no text (so far: LegiScan bills that
LegiScan serves as PDF; later: city/county plans and ADWR documents). Uses docling
when installed (`pip install -e ".[extract]"`, heavy: pulls in torch); otherwise
these documents are counted and skipped, and the build manifest says how many.
Scanned PDFs will need an OCR pass (ocrmypdf) first; not wired in yet.
"""

from __future__ import annotations

import logging
from typing import Any

from azcorpus.store import data_dir

log = logging.getLogger(__name__)


def available() -> bool:
    try:
        import docling  # noqa: F401
    except ImportError:
        return False
    return True


def extract(doc: dict[str, Any]) -> str | None:
    """Return extracted text for one document, or None if extraction isn't possible."""
    if not doc.get("file_path") or not available():
        return None
    from docling.document_converter import DocumentConverter

    path = data_dir() / doc["file_path"]
    try:
        result = DocumentConverter().convert(str(path))
        return result.document.export_to_markdown()
    except Exception as exc:  # noqa: BLE001 - one bad file shouldn't stop a build
        log.warning("Extraction failed for %s: %s", path, exc)
        return None
