"""Chronicling America (Library of Congress): historical newspaper pages with OCR.

Uses the loc.gov JSON API (the old chroniclingamerica.loc.gov API was retired in 2025).
Docs: https://www.loc.gov/apis/additional-apis/chronicling-america-api/

One Document = one newspaper page, since OCR isn't split into articles; the
passage stage splits pages later.

NOTE: the response field names below follow LoC's documentation and examples but
have not yet been checked against a live response from this environment (the
host was blocked when this was written). Run `azcorpus fetch chronam --max 5`
and inspect the output before a large pull.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from typing import Any

from azcorpus.connectors.base import Connector
from azcorpus.schema import Document, SourceType, parse_date

log = logging.getLogger(__name__)

SEARCH_URL = "https://www.loc.gov/collections/chronicling-america/"


def _first(value: Any) -> Any:
    if isinstance(value, list):
        return value[0] if value else None
    return value


def native_id_from_url(url: str) -> str:
    """'https://www.loc.gov/resource/sn84020558/1912-03-01/ed-1/?sp=3' -> 'sn84020558/1912-03-01/ed-1/seq-3'."""
    match = re.search(r"/resource/([^?#]+?)/?(?:\?.*sp=(\d+))?$", url)
    if not match:
        return url
    path, seq = match.group(1), match.group(2)
    return f"{path}/seq-{seq}" if seq else path


class ChronAmConnector(Connector):
    name = "chronam"
    source_type = SourceType.NEWS
    min_interval = 3.0  # LoC asks for at most ~20 requests/minute

    def fetch(
        self,
        query: str,
        max_results: int | None = None,
        state: str = "arizona",
        start_year: int | None = None,
        end_year: int | None = None,
        fetch_text: bool = True,
        **_: Any,
    ) -> Iterator[Document]:
        params: dict[str, Any] = {
            "q": query,
            "fa": f"location_state:{state}",
            "dl": "page",
            "fo": "json",
            "c": 100,
            "sp": 1,
        }
        if start_year or end_year:
            params["dates"] = f"{start_year or 1770}/{end_year or 1963}"

        yielded = 0
        url: str | None = SEARCH_URL
        # After the first page, `pagination.next` is a full URL carrying the parameters.
        while url:
            data = self.get_json(url, params)
            for item in data.get("results", []):
                doc = self.to_document(item, query, fetch_text=fetch_text)
                if doc is None:
                    continue
                yield doc
                yielded += 1
                if max_results and yielded >= max_results:
                    return
            url = (data.get("pagination") or {}).get("next")
            params = {}

    def to_document(
        self, item: dict[str, Any], query: str | None = None, fetch_text: bool = True
    ) -> Document | None:
        url = item.get("id") or item.get("url")
        if not url:
            return None
        text = item.get("full_text")
        if isinstance(text, list):
            text = "\n".join(text)
        if not text and fetch_text:
            text = self._fetch_page_text(url)

        native_id = native_id_from_url(url)
        cities = item.get("location_city") or []
        return Document(
            doc_id=Document.make_id(self.name, native_id),
            source=self.name,
            native_id=native_id,
            source_type=self.source_type,
            title=_first(item.get("partof_title")) or item.get("title"),
            url=url,
            date=parse_date(item.get("date")),
            publisher=_first(item.get("partof_title")),
            jurisdiction=["AZ", *[c.title() for c in cities]],
            text=text or None,
            license="LoC-no-known-restrictions",
            releasable=True,
            query=query,
            extra={
                "lccn": _first(item.get("number_lccn")),
                "page_seq": native_id.rsplit("seq-", 1)[-1] if "seq-" in native_id else None,
            },
        )

    def _fetch_page_text(self, page_url: str) -> str | None:
        """Fall back to the page's own JSON record, which links its OCR text file."""
        try:
            sep = "&" if "?" in page_url else "?"
            record = self.get_json(f"{page_url}{sep}fo=json")
            page = record.get("page") or []
            resources = record.get("resources") or []
            candidates = [p.get("fulltext_file") for p in (page if isinstance(page, list) else [page])]
            candidates += [r.get("fulltext_file") for r in resources]
            text_url = next((c for c in candidates if c), None)
            if not text_url:
                return None
            return self.get(text_url).text
        except Exception as exc:  # noqa: BLE001 - one bad page shouldn't stop a run
            log.warning("No OCR text for %s: %s", page_url, exc)
            return None
