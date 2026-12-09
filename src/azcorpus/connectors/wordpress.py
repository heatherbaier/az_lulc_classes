"""Arizona news sites on WordPress: Cronkite News, Arizona Luminaria, Arizona Mirror.

Each site's public REST API (`/wp-json/wp/v2/posts`) returns full article HTML,
so no scraping is needed. The archives are small enough (Cronkite News ~16k
articles since 2015, Luminaria ~2k since 2022) to fetch whole: leave `query`
empty or "*" and let the passage filter decide what is about land. A query is
passed to WordPress's own keyword search instead.

Licensing (checked Dec 2026): Cronkite News lets news organizations republish
with attribution ("Use Our Content"), and Luminaria also carries stories from
other outlets (High Country News, AZCIR) under their own CC BY-NC-ND / BY-ND terms.
Neither is a license to redistribute a dataset, so `releasable` is False: the
text stays in the corpus, a release lists URLs and passage ids.

Arizona Mirror sits behind a Cloudflare bot check that blocks cloud IPs (Dec
2026). It may load from a university network; if not, the connector stops with
a message after the first refused page.

Spanish-language posts (Luminaria publishes Spanish editions, some posts are
bilingual) are kept with `language="es"` for the majority language. The passage
stage checks language per passage and rejects Spanish ones as `not_english`
until there is a Spanish lexicon.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
from collections.abc import Iterator
from typing import Any, ClassVar

import requests

from azcorpus.connectors.base import Connector, as_list
from azcorpus.schema import Document, SourceType, parse_date
from azcorpus.text import html_to_text, language

log = logging.getLogger(__name__)

PER_PAGE = 100
FIELDS = "id,date,modified,link,title,content,excerpt,categories,tags"
_REPUBLISHED = re.compile(
    r"(?:first appeared|originally published|was republished from|is republished here)[^.]*?"
    r"(?:on|by|in|from)\s+(?:the\s+)?([A-Z][\w&'’ .-]{2,60}?)(?:\s+and\b|[,.]|\s+under\b)",
)
def republished_from(text: str) -> str | None:
    """'This article first appeared on High Country News and is republished...' -> outlet."""
    for m in _REPUBLISHED.finditer(text[-3000:]):
        outlet = m.group(1).strip()
        if outlet.split()[0] not in {"Spanish", "English", "Español", "print", "The"}:
            return outlet
    return None


class WordPressNewsConnector(Connector):
    """Base for one WordPress news site; subclasses set the site details."""

    source_type = SourceType.NEWS
    min_interval = 1.0
    site: ClassVar[str]
    publisher: ClassVar[str]
    license: ClassVar[str]
    jurisdiction: ClassVar[list[str]] = ["AZ"]

    @property
    def api(self) -> str:
        return f"https://{self.site}/wp-json/wp/v2"

    def _categories(self) -> dict[int, str]:
        names: dict[int, str] = {}
        page = 1
        while True:
            batch = self._page(f"{self.api}/categories", {"per_page": 100, "page": page, "_fields": "id,name"})
            names.update({c["id"]: html_to_text(c["name"]) for c in batch})
            if len(batch) < 100:
                return names
            page += 1

    def _page(self, url: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        try:
            resp = self.get(url, params)
        except requests.HTTPError as err:
            status = err.response.status_code if err.response is not None else None
            if status == 400 and params.get("page", 1) > 1:  # past the last page
                return []
            if status == 403:
                raise SystemExit(
                    f"{self.site} refused the request (403, likely a bot check). "
                    "Try from the university network, or skip this source."
                ) from err
            raise
        return resp.json()

    def fetch(
        self,
        query: str = "",
        max_results: int | None = None,
        from_date: str | None = None,
        to_date: str | None = None,
        exclude_categories: list[str] | str | None = None,
        **_: Any,
    ) -> Iterator[Document]:
        """Every post (or posts matching `query`), oldest first.

        `from_date`/`to_date` are ISO dates. `exclude_categories` drops posts whose
        categories include any of these names (case-insensitive), e.g. Sports.
        """
        categories = self._categories()
        excluded = {c.lower() for c in as_list(exclude_categories)}
        params: dict[str, Any] = {"per_page": PER_PAGE, "orderby": "date", "order": "asc", "_fields": FIELDS}
        if query and query.strip() not in {"*", "all"}:
            params["search"] = query
        if from_date:
            params["after"] = f"{from_date}T00:00:00"
        if to_date:
            params["before"] = f"{to_date}T23:59:59"

        fetched = skipped = 0
        page = 1
        while True:
            batch = self._page(f"{self.api}/posts", {**params, "page": page})
            for post in batch:
                cats = [categories.get(c, str(c)) for c in post.get("categories") or []]
                if excluded and any(c.lower() in excluded for c in cats):
                    skipped += 1
                    continue
                yield self._document(post, cats, query)
                fetched += 1
                if max_results and fetched >= max_results:
                    return
            if len(batch) < PER_PAGE:
                break
            page += 1
            if page % 20 == 0:
                log.info("%s: %d posts so far", self.site, fetched)
        if skipped:
            log.info("%s: skipped %d posts in excluded categories", self.site, skipped)

    def _document(self, post: dict[str, Any], categories: list[str], query: str) -> Document:
        text = html_to_text(post["content"]["rendered"])
        title = html_to_text(post["title"]["rendered"])
        date = parse_date((post.get("date") or "")[:10])
        origin = republished_from(text)
        return Document(
            doc_id=f"{self.name}:{post['id']}",
            source=self.name,
            native_id=str(post["id"]),
            source_type=self.source_type,
            title=title,
            url=post.get("link"),
            date=date,
            publisher=origin or self.publisher,
            jurisdiction=list(self.jurisdiction),
            language=language(f"{title} {text}"),
            text=text,
            license=self.license,
            releasable=False,
            query=query or "*",
            fetched_at=dt.datetime.now(dt.timezone.utc),
            extra={
                "site": self.site,
                "categories": categories,
                "tags": post.get("tags") or [],
                "modified": post.get("modified"),
                "excerpt": html_to_text((post.get("excerpt") or {}).get("rendered", "")),
                "republished_from": origin,
            },
        )


class CronkiteNewsConnector(WordPressNewsConnector):
    """Cronkite News (ASU / Arizona PBS), 2015 onward."""

    name = "cronkite_news"
    site = "cronkitenews.azpbs.org"
    publisher = "Cronkite News"
    license = "Cronkite-News-republish-with-attribution"


class AzLuminariaConnector(WordPressNewsConnector):
    """Arizona Luminaria (Tucson), 2022 onward."""

    name = "az_luminaria"
    site = "azluminaria.org"
    publisher = "Arizona Luminaria"
    license = "AZ-Luminaria-republish-terms"


class AzMirrorConnector(WordPressNewsConnector):
    """Arizona Mirror (States Newsroom), 2018 onward. Blocked from cloud IPs."""

    name = "az_mirror"
    site = "azmirror.com"
    publisher = "Arizona Mirror"
    license = "CC-BY-NC-ND-4.0"
