"""Chronicling America (Library of Congress): historical newspaper pages with OCR.

Uses the loc.gov JSON API (the old chroniclingamerica.loc.gov API was retired in 2025).
Docs: https://www.loc.gov/apis/additional-apis/chronicling-america-api/

One Document = one newspaper page, since OCR isn't split into articles; the
passage stage splits pages later.

Search results don't include page text, only a ~770-character OCR snippet in
`description`. Each result's `word_coordinates_url` names the page's ALTO OCR file,
so we call the Text Services endpoint for it with `full_text=1`, which returns
JSON: {"<segment>": {"full_text": "..."}}. Checked against live responses Dec 2026.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

from azcorpus.connectors.base import Connector
from azcorpus.schema import Document, SourceType, parse_date

log = logging.getLogger(__name__)

SEARCH_URL = "https://www.loc.gov/collections/chronicling-america/"
TEXT_SERVICE_URL = "https://tile.loc.gov/text-services/word-coordinates-service"


def fulltext_url(word_coordinates_url: str | None) -> str | None:
    """Turn a search result's snippet URL into the full-page OCR text URL."""
    if not word_coordinates_url:
        return None
    segment = parse_qs(urlparse(word_coordinates_url).query).get("segment")
    if not segment:
        return None
    return f"{TEXT_SERVICE_URL}?{urlencode({'segment': segment[0], 'format': 'alto_xml', 'full_text': 1})}"


def parse_fulltext_response(payload: Any) -> str | None:
    """The text service returns {segment: {"full_text": ...}}; accept plain text too."""
    if isinstance(payload, str):
        return payload or None
    if isinstance(payload, dict):
        for value in payload.values():
            if isinstance(value, dict) and value.get("full_text"):
                return value["full_text"]
    return None


def _first(value: Any) -> Any:
    if isinstance(value, list):
        return value[0] if value else None
    return value


def decade_ranges(start_year: int | None, end_year: int | None) -> list[str | None]:
    """loc.gov's `dates` filter only returned results for whole decades ('1910/1919';
    '1910/1912' gave 0 hits when tested Dec 2026), so query the covering decades and
    trim to the exact years locally."""
    if not start_year and not end_year:
        return [None]
    first = (start_year or 1770) // 10 * 10
    last = (end_year or 1963) // 10 * 10
    return [f"{d}/{d + 9}" for d in range(first, last + 1, 10)]


def _year(date: str | None) -> int | None:
    try:
        return int(date[:4]) if date else None
    except ValueError:
        return None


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
        """Search pages in one state.

        `query` is matched strictly: a multi-word query behaves close to a phrase
        ("irrigation canal" -> 88 AZ pages, "irrigation" -> ~63,000), so prefer
        single terms. Year filtering is done by decade, see `decade_ranges`.
        """
        base: dict[str, Any] = {
            "q": query,
            "fa": f"location_state:{state}",
            "dl": "page",
            "fo": "json",
            "c": 160,  # largest page size LoC offers
        }
        yielded = 0
        for dates in decade_ranges(start_year, end_year):
            params = {**base, "dates": dates} if dates else dict(base)
            url: str | None = SEARCH_URL
            while url:
                data = self.get_json(url, params)
                for item in data.get("results", []):
                    year = _year(item.get("date"))
                    if (start_year and year and year < start_year) or (end_year and year and year > end_year):
                        continue
                    doc = self.to_document(item, query, fetch_text=fetch_text)
                    if doc is None:
                        continue
                    yield doc
                    yielded += 1
                    if max_results and yielded >= max_results:
                        return
                # After the first page, `pagination.next` is a full URL carrying the parameters.
                url = (data.get("pagination") or {}).get("next")
                params = {}

    def to_document(
        self, item: dict[str, Any], query: str | None = None, fetch_text: bool = True
    ) -> Document | None:
        url = item.get("id") or item.get("url")
        if not url:
            return None
        url = url.replace("http://", "https://", 1)
        text = None
        if fetch_text:
            text = self._fetch_page_text(url, item.get("word_coordinates_url"))
        if not text:  # keep the snippet rather than nothing, and flag it
            text = _first(item.get("description"))
            text_is_snippet = bool(text)
        else:
            text_is_snippet = False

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
                "county": _first(item.get("location_county")),
                "text_is_snippet": text_is_snippet,
            },
        )

    def _fetch_page_text(self, page_url: str, word_coordinates_url: str | None) -> str | None:
        """Full OCR text for one page; falls back to the page's JSON record for the URL."""
        try:
            text_url = fulltext_url(word_coordinates_url)
            if not text_url:
                sep = "&" if "?" in page_url else "?"
                record = self.get_json(f"{page_url}{sep}fo=json")
                text_url = next(
                    (r["fulltext_file"] for r in record.get("resources") or [] if r.get("fulltext_file")),
                    None,
                )
            if not text_url:
                return None
            return parse_fulltext_response(self.get_json(text_url))
        except Exception as exc:  # noqa: BLE001 - one bad page shouldn't stop a run
            log.warning("No OCR text for %s: %s", page_url, exc)
            return None
