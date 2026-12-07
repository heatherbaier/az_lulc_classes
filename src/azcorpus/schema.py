"""The one record type every connector produces.

Connectors only fetch and fill in `Document`. Everything downstream (extraction,
deduplication, passage filtering) works on this schema and never on a source's
native format.
"""

from __future__ import annotations

import datetime as dt
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class SourceType(str, Enum):
    NEWS = "news"
    PLANNING = "planning"
    POLICY = "policy"
    LEGISLATIVE = "legislative"
    RESEARCH = "research"
    HISTORICAL = "historical"


class Document(BaseModel):
    """One fetched document (an article, a plan, a newspaper page, an abstract...)."""

    # Identity
    doc_id: str = Field(description="Globally unique: '<source>:<native_id>'")
    source: str = Field(description="Connector name, e.g. 'openalex'")
    native_id: str = Field(description="The source's own identifier")
    source_type: SourceType

    # Descriptive metadata
    title: str | None = None
    url: str | None = None
    date: dt.date | None = None
    year: int | None = None
    publisher: str | None = Field(None, description="Newspaper, journal or issuing agency")
    authors: list[str] = Field(default_factory=list)
    jurisdiction: list[str] = Field(
        default_factory=list, description="Places the document is about, e.g. ['AZ', 'Phoenix']"
    )
    language: str | None = "en"

    # Content: text if the source gives it, otherwise a downloaded file for the extract stage
    text: str | None = None
    file_path: str | None = Field(None, description="Path relative to the data dir")

    # Rights
    license: str | None = Field(None, description="SPDX-style id where known, e.g. 'CC-BY-4.0'")
    releasable: bool = Field(False, description="May the full text go into a public release?")

    # Provenance
    query: str | None = Field(None, description="Search that surfaced this document")
    fetched_at: dt.datetime = Field(default_factory=lambda: dt.datetime.now(dt.timezone.utc))
    extra: dict[str, Any] = Field(default_factory=dict, description="Source-specific fields")

    @model_validator(mode="after")
    def _fill_year(self) -> Document:
        if self.year is None and self.date is not None:
            self.year = self.date.year
        return self

    @classmethod
    def make_id(cls, source: str, native_id: str) -> str:
        return f"{source}:{native_id}"


def parse_date(value: str | None) -> dt.date | None:
    """Parse a full 'YYYY-MM-DD' date (extra characters after it are ignored).

    Partial dates return None rather than inventing a day; set `year` directly instead.
    """
    if not value:
        return None
    try:
        return dt.date.fromisoformat(value.strip()[:10])
    except ValueError:
        return None
