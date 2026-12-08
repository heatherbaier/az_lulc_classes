"""OpenAlex works: research abstracts.

API docs: https://developers.openalex.org/ . OpenAlex has no filter on where a study
took place, so queries combine land terms with place names, and jurisdiction is
assigned later from the text.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from typing import Any

from azcorpus.connectors.base import Connector
from azcorpus.schema import Document, SourceType, parse_date

log = logging.getLogger(__name__)

API_URL = "https://api.openalex.org/works"
SELECT = ",".join(
    [
        "id", "doi", "display_name", "publication_date", "publication_year", "language",
        "authorships", "primary_location", "abstract_inverted_index", "type",
    ]
)
PER_PAGE = 200
NO_KEY_LIMIT = 10_000  # results reachable with page= paging when no API key is set
# Licenses under which we may redistribute abstract text.
OPEN_LICENSES = {"cc-by", "cc0", "public-domain", "cc-by-sa"}


def rebuild_abstract(inverted_index: dict[str, list[int]] | None) -> str | None:
    """Turn OpenAlex's {word: [positions]} index back into plain text."""
    if not inverted_index:
        return None
    positions = [(pos, word) for word, poss in inverted_index.items() for pos in poss]
    return " ".join(word for _, word in sorted(positions))


class OpenAlexConnector(Connector):
    name = "openalex"
    source_type = SourceType.RESEARCH
    min_interval = 0.15  # well under OpenAlex's 10 requests/s

    def __init__(self, *args: Any, api_key: str | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Free key: https://openalex.org/settings/api-key. Needed to page past 10,000 results.
        self.api_key = api_key or os.environ.get("OPENALEX_API_KEY")

    def fetch(
        self,
        query: str,
        max_results: int | None = None,
        from_year: int | None = None,
        to_year: int | None = None,
        filters: str | None = None,
        search_in: str = "title_and_abstract",
        **_: Any,
    ) -> Iterator[Document]:
        """Search works; `filters` is a raw OpenAlex filter string.

        search_in: 'title_and_abstract' (default) matches the query against titles
            and abstracts only. 'all' uses OpenAlex's general search, which also
            matches papers' full text and pulls in many off-topic works (tested
            Dec 2026: 8,616 hits vs 45 for the same fallowing query).
        """
        filter_parts = ["has_abstract:true"]
        params: dict[str, Any] = {}
        if search_in == "all":
            params["search"] = query
        elif search_in == "title_and_abstract":
            # Commas separate filters in OpenAlex, so they can't appear in the value.
            filter_parts.append(f"title_and_abstract.search:{query.replace(',', ' ')}")
        else:
            raise ValueError("search_in must be 'title_and_abstract' or 'all'")
        if from_year:
            filter_parts.append(f"from_publication_date:{from_year}-01-01")
        if to_year:
            filter_parts.append(f"to_publication_date:{to_year}-12-31")
        if filters:
            filter_parts.append(filters)

        params |= {"filter": ",".join(filter_parts), "select": SELECT, "per-page": PER_PAGE}
        if self.api_key:
            params["api_key"] = self.api_key
            params["cursor"] = "*"  # cursor paging (no result limit) needs a key
        else:
            params["page"] = 1  # numbered pages work without a key, up to 10,000 results

        yielded = 0
        while True:
            data = self.get_json(API_URL, params)
            results = data.get("results") or []
            for work in results:
                doc = self.to_document(work, query)
                if doc is None:
                    continue
                yield doc
                yielded += 1
                if max_results and yielded >= max_results:
                    return
            if not results:
                return
            if self.api_key:
                params["cursor"] = (data.get("meta") or {}).get("next_cursor")
                if not params["cursor"]:
                    return
            else:
                if params["page"] * PER_PAGE >= NO_KEY_LIMIT:
                    total = (data.get("meta") or {}).get("count")
                    log.warning(
                        "%r: stopped at %d results (%s match). Without an API key OpenAlex only "
                        "serves the first %d; set OPENALEX_API_KEY to get the rest.",
                        query, NO_KEY_LIMIT, total, NO_KEY_LIMIT,
                    )
                    return
                params["page"] += 1

    def to_document(self, work: dict[str, Any], query: str | None = None) -> Document | None:
        abstract = rebuild_abstract(work.get("abstract_inverted_index"))
        if not abstract:
            return None
        native_id = work["id"].rsplit("/", 1)[-1]
        location = work.get("primary_location") or {}
        source = location.get("source") or {}
        license_ = location.get("license")
        return Document(
            doc_id=Document.make_id(self.name, native_id),
            source=self.name,
            native_id=native_id,
            source_type=self.source_type,
            title=work.get("display_name"),
            url=work.get("doi") or location.get("landing_page_url") or work["id"],
            date=parse_date(work.get("publication_date")),
            year=work.get("publication_year"),
            publisher=source.get("display_name"),
            authors=[
                a["author"]["display_name"]
                for a in work.get("authorships") or []
                if a.get("author", {}).get("display_name")
            ],
            language=work.get("language"),
            text=abstract,
            license=license_,
            releasable=license_ in OPEN_LICENSES,
            query=query,
            extra={"work_type": work.get("type"), "doi": work.get("doi")},
        )
