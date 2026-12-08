"""Federal Register: federal rules, proposed rules and notices (1994 onward).

API docs: https://www.federalregister.gov/developers/documentation/api/v1 (no key).

The search API has no place filter, so queries combine land terms with place names
and can be narrowed by agency. One search returns at most 10,000 results; when a
query hits that cap, the connector re-runs it one year at a time.

Full text comes from each document's `raw_text_url`. From cloud IPs those links
redirect to a bot check (seen Dec 2026); from a university network they normally
load. When full text is unavailable the abstract is kept and `extra.text_is_abstract`
is set, and after a few consecutive blocks the connector stops trying for that run.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
from collections.abc import Iterator
from typing import Any

from azcorpus.connectors.base import Connector, as_list
from azcorpus.schema import Document, SourceType, parse_date
from azcorpus.text import html_to_text

log = logging.getLogger(__name__)

API_URL = "https://www.federalregister.gov/api/v1/documents.json"
FIELDS = [
    "document_number", "title", "abstract", "agencies", "publication_date", "type",
    "html_url", "raw_text_url", "topics", "docket_ids", "regulation_id_numbers",
]
# Routine notices with no land-use content, dropped by title before fetching text.
# Override with `exclude_titles` (a regex; empty string keeps everything).
DEFAULT_EXCLUDE_TITLES = (
    r"quarterly status (report|tabulation)"
    r"|agency information collection"
    r"|information collection activit"
    r"|sunshine act"
    r"|privacy act of 1974"
    r"|senior executive service"
)
RESULT_CAP = 10_000
PER_PAGE = 1000
FIRST_YEAR = 1994
BLOCKED_HOST = "unblock.federalregister.gov"
MAX_CONSECUTIVE_BLOCKS = 3


class FederalRegisterConnector(Connector):
    name = "federal_register"
    source_type = SourceType.POLICY
    min_interval = 0.5

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._blocked_in_a_row = 0

    def fetch(
        self,
        query: str,
        max_results: int | None = None,
        agencies: list[str] | str | None = None,
        doc_types: list[str] | str | None = None,
        from_year: int | None = None,
        to_year: int | None = None,
        fetch_text: bool = True,
        exclude_titles: str | None = DEFAULT_EXCLUDE_TITLES,
        **_: Any,
    ) -> Iterator[Document]:
        """`query` uses Federal Register search syntax: quotes for phrases, `|` for OR.

        `agencies` are slugs such as 'land-management-bureau' or 'reclamation-bureau'
        (list: https://www.federalregister.gov/api/v1/agencies.json). `doc_types` are
        RULE, PRORULE, NOTICE or PRESDOCU.
        """
        base = self._params(query, as_list(agencies), as_list(doc_types))
        first = from_year or FIRST_YEAR
        last = to_year or dt.date.today().year

        probe = self.get_json(API_URL, {**self._dated(base, first, last), "per_page": 1})
        if probe.get("count", 0) >= RESULT_CAP and last > first:
            log.info("%r has %s+ results: splitting by year", query, RESULT_CAP)
            windows = [(y, y) for y in range(first, last + 1)]
        else:
            windows = [(first, last)]

        exclude = re.compile(exclude_titles, re.I) if exclude_titles else None
        results = (item for start, end in windows for item in self._search(self._dated(base, start, end)))
        yielded = skipped = 0
        for item in results:
            if exclude and exclude.search(item.get("title") or ""):
                skipped += 1
                continue
            yield self.to_document(item, query, fetch_text=fetch_text)
            yielded += 1
            if max_results and yielded >= max_results:
                break
        if skipped:
            log.info("Skipped %d routine notices by title (exclude_titles)", skipped)

    @staticmethod
    def _params(query: str, agencies: list[str], doc_types: list[str]) -> dict[str, Any]:
        params: dict[str, Any] = {
            "conditions[term]": query,
            "fields[]": FIELDS,
            "per_page": PER_PAGE,
            "order": "oldest",
        }
        if agencies:
            params["conditions[agencies][]"] = agencies
        if doc_types:
            params["conditions[type][]"] = [t.upper() for t in doc_types]
        return params

    @staticmethod
    def _dated(params: dict[str, Any], start: int, end: int) -> dict[str, Any]:
        return {
            **params,
            "conditions[publication_date][gte]": f"{start}-01-01",
            "conditions[publication_date][lte]": f"{end}-12-31",
        }

    def _search(self, params: dict[str, Any]) -> Iterator[dict[str, Any]]:
        url: str | None = API_URL
        while url:
            data = self.get_json(url, params)
            if data.get("count", 0) > RESULT_CAP:
                log.warning("Window still exceeds %s results; only the first %s are reachable", RESULT_CAP, RESULT_CAP)
            yield from data.get("results") or []
            url = data.get("next_page_url")
            params = {}  # next_page_url carries the parameters

    def to_document(self, item: dict[str, Any], query: str | None = None, fetch_text: bool = True) -> Document:
        number = item["document_number"]
        text, from_abstract = None, False
        if fetch_text and item.get("raw_text_url") and self._blocked_in_a_row < MAX_CONSECUTIVE_BLOCKS:
            text = self._fetch_text(item["raw_text_url"])
        if not text:
            text, from_abstract = item.get("abstract"), True
        agencies = [a.get("name") or a.get("raw_name") for a in item.get("agencies") or []]
        return Document(
            doc_id=Document.make_id(self.name, number),
            source=self.name,
            native_id=number,
            source_type=self.source_type,
            title=item.get("title"),
            url=item.get("html_url"),
            date=parse_date(item.get("publication_date")),
            publisher=agencies[0] if agencies else None,
            authors=[a for a in agencies if a],
            jurisdiction=["US"],
            text=text,
            license="US-Government-Work",
            releasable=True,
            query=query,
            extra={
                "doc_type": item.get("type"),
                "agencies": agencies,
                "topics": item.get("topics") or [],
                "docket_ids": item.get("docket_ids") or [],
                "rins": item.get("regulation_id_numbers") or [],
                "text_is_abstract": from_abstract,
            },
        )

    def _fetch_text(self, url: str) -> str | None:
        try:
            # Don't follow redirects: the bot-check page is the only one we've seen,
            # and following it costs several slow retries.
            resp = self.get(url, allow_redirects=False)
        except Exception as exc:  # noqa: BLE001 - keep the abstract instead
            log.warning("Full text failed for %s: %s", url, exc)
            return None
        if resp.is_redirect:
            if BLOCKED_HOST not in resp.headers.get("location", ""):
                log.warning("Unexpected redirect for %s -> %s", url, resp.headers.get("location"))
            self._blocked_in_a_row += 1
            if self._blocked_in_a_row == MAX_CONSECUTIVE_BLOCKS:
                log.warning(
                    "Federal Register full text is redirecting to a bot check from this network; "
                    "keeping abstracts only for the rest of this run. Try from a university network."
                )
            return None
        self._blocked_in_a_row = 0
        return html_to_text(resp.text) or None
