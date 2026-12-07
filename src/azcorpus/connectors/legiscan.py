"""LegiScan: Arizona Legislature bills (2010 onward), CC BY 4.0.

API reference: https://legiscan.com/legiscan (free key, 30,000 queries/month).
Set LEGISCAN_API_KEY in the environment; never commit it.

How it spends queries:
  1. getDatasetList (1 query) lists the state's sessions.
  2. getDataset (1 query per session) returns a ZIP of every bill's JSON:
     number, title, description, subjects, and the list of text versions.
  3. Bill text is optional and costs 1 query per bill (getBillText, latest version
     only), so it is only fetched for bills whose title/description/subjects
     match `query` (a regular expression), capped by `max_text_queries`.

Bills without fetched text keep "title. description" as their text, flagged with
`extra.text_is_description`.

NOTE: written from LegiScan's API documentation and not yet run against the live
API (no key in the development environment). Run with `--max 20` first.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from azcorpus.connectors.base import Connector
from azcorpus.schema import Document, SourceType, parse_date
from azcorpus.store import data_dir
from azcorpus.text import html_to_text

log = logging.getLogger(__name__)

API_URL = "https://api.legiscan.com/"


class LegiScanError(RuntimeError):
    pass


class LegiScanConnector(Connector):
    name = "legiscan"
    source_type = SourceType.LEGISLATIVE
    min_interval = 0.5

    def __init__(self, *args: Any, api_key: str | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.api_key = api_key or os.environ.get("LEGISCAN_API_KEY")
        self.queries_used = 0

    def call(self, op: str, **params: Any) -> dict[str, Any]:
        if not self.api_key:
            raise LegiScanError("Set LEGISCAN_API_KEY (free key: https://legiscan.com/legiscan)")
        data = self.get_json(API_URL, {"key": self.api_key, "op": op, **params})
        self.queries_used += 1
        if data.get("status") != "OK":
            raise LegiScanError(f"{op} failed: {data.get('alert', data)}")
        return data

    def fetch(
        self,
        query: str,
        max_results: int | None = None,
        state: str = "AZ",
        from_year: int | None = None,
        to_year: int | None = None,
        fetch_text: bool = True,
        max_text_queries: int = 1000,
        include_unmatched: bool = True,
        **_: Any,
    ) -> Iterator[Document]:
        """
        query:  regex (case-insensitive) on title, description and subjects, deciding
                which bills get full text, e.g. 'groundwater|land use|zoning|solar'.
        include_unmatched: also keep bills that don't match, as title + description
                only (cheap, and useful for counting what the legislature talks about).
        """
        pattern = re.compile(query, re.I) if query else None
        sessions = self.call("getDatasetList", state=state).get("datasetlist") or []
        sessions = [
            s for s in sessions
            if (not from_year or s.get("year_end", 0) >= from_year)
            and (not to_year or s.get("year_start", 9999) <= to_year)
        ]
        log.info("%d %s sessions selected", len(sessions), state)

        yielded = text_queries = 0
        for session in sorted(sessions, key=lambda s: s.get("year_start", 0)):
            for bill in self._session_bills(session):
                matched = bool(pattern and pattern.search(_bill_search_text(bill)))
                if not matched and not include_unmatched:
                    continue
                text = None
                if matched and fetch_text and text_queries < max_text_queries:
                    text = self._latest_text(bill)
                    text_queries += 1
                    if text_queries == max_text_queries:
                        log.warning("Reached max_text_queries=%d; remaining bills keep descriptions only", max_text_queries)
                yield self.to_document(bill, session, text=text, matched=matched, query=query)
                yielded += 1
                if max_results and yielded >= max_results:
                    log.info("LegiScan queries used this run: %d", self.queries_used)
                    return
        log.info("LegiScan queries used this run: %d", self.queries_used)

    def _session_bills(self, session: dict[str, Any]) -> Iterator[dict[str, Any]]:
        data = self.call("getDataset", id=session["session_id"], access_key=session["access_key"])
        archive = base64.b64decode(data["dataset"]["zip"])
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            for name in sorted(zf.namelist()):
                if "/bill/" in name and name.endswith(".json"):
                    yield json.loads(zf.read(name))["bill"]

    def _latest_text(self, bill: dict[str, Any]) -> str | None:
        texts = bill.get("texts") or []
        if not texts:
            return None
        latest = max(texts, key=lambda t: t.get("date") or "")
        try:
            doc = self.call("getBillText", id=latest["doc_id"])["text"]
        except Exception as exc:  # noqa: BLE001 - keep the description instead
            log.warning("No text for bill %s: %s", bill.get("bill_number"), exc)
            return None
        content = base64.b64decode(doc["doc"])
        mime = (doc.get("mime") or "").lower()
        if "html" in mime:
            return html_to_text(content.decode("utf-8", errors="replace"))
        if "text/plain" in mime:
            return content.decode("utf-8", errors="replace")
        # PDFs and Word files: save for the extract stage and keep the description.
        ext = {"application/pdf": "pdf", "application/msword": "doc"}.get(mime, "bin")
        out = data_dir() / "raw" / self.name / "files" / f"{latest['doc_id']}.{ext}"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(content)
        bill["_file_path"] = str(out.relative_to(data_dir()))
        return None

    def to_document(
        self,
        bill: dict[str, Any],
        session: dict[str, Any],
        text: str | None = None,
        matched: bool = False,
        query: str | None = None,
    ) -> Document:
        bill_id = str(bill["bill_id"])
        description = ". ".join(x for x in [bill.get("title"), bill.get("description")] if x)
        return Document(
            doc_id=Document.make_id(self.name, bill_id),
            source=self.name,
            native_id=bill_id,
            source_type=self.source_type,
            title=f"{bill.get('bill_number', '')}: {bill.get('title', '')}".strip(": "),
            url=bill.get("state_link") or bill.get("url"),
            date=parse_date(bill.get("status_date")),
            year=session.get("year_start"),
            publisher=f"{session.get('state', 'AZ')} Legislature",
            jurisdiction=[bill.get("state") or "AZ"],
            text=text or description or None,
            file_path=bill.get("_file_path"),
            license="CC-BY-4.0",
            releasable=True,
            query=query,
            extra={
                "bill_number": bill.get("bill_number"),
                "session": session.get("session_name"),
                "status": bill.get("status"),
                "subjects": [s.get("subject_name") for s in bill.get("subjects") or []],
                "matched_query": matched,
                "text_is_description": text is None,
            },
        )


def _bill_search_text(bill: dict[str, Any]) -> str:
    subjects = " ".join(s.get("subject_name", "") for s in bill.get("subjects") or [])
    return " ".join([bill.get("title") or "", bill.get("description") or "", subjects])
