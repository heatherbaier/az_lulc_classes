"""Base class shared by all connectors: HTTP session, retries and rate limiting."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any, ClassVar

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from azcorpus.schema import Document, SourceType

log = logging.getLogger(__name__)

# Deliberately generic: no personal contact details are sent to external services.
USER_AGENT = "azcorpus/0.1 (academic research corpus builder)"


class Connector(ABC):
    """Fetches documents from one source and yields them as `Document`s.

    Subclasses set the class attributes and implement `fetch`. They should not
    write files themselves (except downloading binaries into `file_dir`):
    `azcorpus.store` handles output.
    """

    name: ClassVar[str]
    source_type: ClassVar[SourceType]
    min_interval: ClassVar[float] = 1.0  # seconds between requests

    def __init__(self, session: requests.Session | None = None) -> None:
        self.session = session or self._make_session()
        self._last_request = 0.0

    @staticmethod
    def _make_session() -> requests.Session:
        session = requests.Session()
        session.headers["User-Agent"] = USER_AGENT
        retry = Retry(
            total=5,
            backoff_factor=2,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
            respect_retry_after_header=True,
        )
        session.mount("https://", HTTPAdapter(max_retries=retry))
        session.mount("http://", HTTPAdapter(max_retries=retry))
        return session

    def get(
        self, url: str, params: dict[str, Any] | None = None, allow_redirects: bool = True
    ) -> requests.Response:
        """Rate-limited GET; raises on HTTP errors (after retries)."""
        wait = self.min_interval - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()
        log.debug("GET %s %s", url, params)
        resp = self.session.get(url, params=params, timeout=60, allow_redirects=allow_redirects)
        resp.raise_for_status()
        return resp

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        return self.get(url, params).json()

    @abstractmethod
    def fetch(self, query: str, max_results: int | None = None, **params: Any) -> Iterator[Document]:
        """Yield documents matching `query`. `params` are source-specific filters."""


def as_list(value: list[str] | str | None) -> list[str]:
    """Normalize a list option: YAML gives lists, `-p key=a,b` gives a comma string."""
    if not value:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    return list(value)
