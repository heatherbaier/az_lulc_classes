"""NEPATEC 2.0 (PNNL): federal NEPA documents (CE, EA, EIS) with page-level text.

Dataset: https://huggingface.co/datasets/PNNL/NEPATEC2.0 (CC0). It is gated: log in
to Hugging Face, accept the terms on the dataset page, then either run
`hf auth login` or set HF_TOKEN.

The dataset is ~500 JSONL files (EIS alone is ~16 GB), one NEPA project per line.
This connector streams one file at a time, keeps projects located in the target
state, and yields one Document per file (PDF) of each kept project. Run it on the
HPC, not a laptop.

`query` is the state to keep (default 'arizona'). A project is kept when its
location text names the state, its project ID carries a BLM state office code
(e.g. 'DOI-BLM-AZ-...'), or its location names a county from `COUNTIES`.

Schema notes: field names follow the dataset card. PNNL warns that CE, EA and EIS
records "have slight variations in formatting", so field access is defensive; check
the first run's output (`--max 20`) before a full pull.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from azcorpus.connectors.base import Connector, as_list
from azcorpus.schema import Document, SourceType
from azcorpus.store import data_dir

log = logging.getLogger(__name__)

REPO_ID = "PNNL/NEPATEC2.0"
PROCESSES = ("CE", "EA", "EIS")
PAGE_BREAK = "\f"  # pages joined with form feeds so page numbers can be recovered

STATES = {
    "arizona": {
        "names": [r"\bArizona\b", r"\bAZ\b"],
        "blm_office": "AZ",  # also used as the jurisdiction code
        # Counties whose names are unambiguous outside Arizona when followed by "County".
        "counties": [
            "Maricopa", "Pima", "Pinal", "Yavapai", "Coconino", "Mohave", "La Paz",
            "Cochise", "Graham", "Greenlee",
        ],
    },
}


def value(node: Any) -> Any:
    """NEPATEC wraps most fields as {"value": x}; accept bare values too."""
    if isinstance(node, dict) and "value" in node:
        return node["value"]
    return node


def text_of(node: Any) -> str:
    v = value(node)
    if isinstance(v, list):
        return "; ".join(str(x) for x in v if x)
    return str(v).strip() if v not in (None, "") else ""


_ID_YEAR = re.compile(r"-(19[7-9]\d|20[0-4]\d)-")


def year_from_project_id(project_id: str) -> int | None:
    """NEPATEC has no date field, but agency NEPA numbers usually embed the year,
    e.g. 'DOI-BLM-AZ-C020-2023-0007-EA' -> 2023. None when no year is found."""
    match = _ID_YEAR.search(project_id or "")
    return int(match.group(1)) if match else None


class StateFilter:
    def __init__(self, state: str) -> None:
        try:
            spec = STATES[state.lower()]
        except KeyError:
            raise ValueError(f"No filter defined for '{state}'. Known: {', '.join(STATES)}")
        self.state = state.lower()
        self.abbrev = spec["blm_office"]
        self.name_re = re.compile("|".join(spec["names"]))
        self.blm_re = re.compile(rf"BLM-{spec['blm_office']}-", re.I)
        self.county_re = re.compile(rf"\b({'|'.join(spec['counties'])}) Count(y|ies)\b", re.I)

    def match(self, project_id: str, location: str) -> list[str]:
        """Return the reasons a project matches (empty list = no match)."""
        reasons = []
        if self.name_re.search(location):
            reasons.append("location")
        if self.blm_re.search(project_id):
            reasons.append("blm_office")
        reasons += [f"county:{m.group(1).title()}" for m in self.county_re.finditer(location)]
        return reasons


class NepatecConnector(Connector):
    name = "nepatec"
    source_type = SourceType.POLICY
    min_interval = 0.0  # reads local files; downloads go through huggingface_hub

    def fetch(
        self,
        query: str = "arizona",
        max_results: int | None = None,
        processes: list[str] | str = PROCESSES,
        agencies: list[str] | str | None = None,
        main_only: bool = False,
        local_dir: str | None = None,
        delete_after: bool = False,
        **_: Any,
    ) -> Iterator[Document]:
        """
        processes: subset of CE, EA, EIS.
        agencies:  folder names to keep, e.g. ['BLM', 'USDA'] (default: all).
        main_only: keep only files flagged as the main document (drops appendices).
        local_dir: read an existing download (e.g. from `hf download`)
                   instead of fetching from Hugging Face.
        delete_after: delete each downloaded file once processed, to save disk.
        """
        state = StateFilter(query or "arizona")
        processes = [p.upper() for p in as_list(processes)]
        agencies = {a.upper() for a in as_list(agencies)}

        yielded = kept_projects = scanned = 0
        for rel_path in self._list_files(processes, agencies, local_dir):
            path = self._local_file(rel_path, local_dir)
            process = rel_path.split("/")[0]
            for project in _read_jsonl(path):
                scanned += 1
                for doc in self.project_documents(project, process, state, main_only, rel_path):
                    yield doc
                    yielded += 1
                    if max_results and yielded >= max_results:
                        return
            if delete_after and not local_dir:
                Path(path).unlink(missing_ok=True)
            log.info("%s: %d projects scanned so far, %d documents kept", rel_path, scanned, yielded)
        log.info("Done: %d projects scanned, %d documents kept", scanned, yielded)

    def project_documents(
        self,
        project_record: dict[str, Any],
        process: str,
        state: StateFilter,
        main_only: bool = False,
        source_file: str | None = None,
    ) -> Iterator[Document]:
        project = project_record.get("project") or {}
        proc = project_record.get("process") or {}
        project_id = text_of(project.get("project_ID"))
        location = text_of(project.get("location"))
        reasons = state.match(project_id, location)
        if not reasons:
            return

        project_meta = {
            "project_id": project_id,
            "project_title": text_of(project.get("project_title")),
            "project_sector": text_of(project.get("project_sector")),
            "project_type": text_of(project.get("project_type")),
            "project_sponsor": text_of(project.get("project_sponsor")),
            "location": location,
            "process": process,
            "process_type": text_of(proc.get("process_type")),
            "lead_agency": text_of(proc.get("lead_agency")),
            "state_match": reasons,
            "source_file": source_file,
        }
        counties = [r.split(":", 1)[1] for r in reasons if r.startswith("county:")]
        year = year_from_project_id(project_id)

        for i, doc in enumerate(project_record.get("documents") or []):
            meta = doc.get("metadata") or {}
            dmeta = meta.get("document_metadata") or {}
            fmeta = meta.get("file_metadata") or {}
            is_main = text_of(fmeta.get("main_document")).lower() in {"yes", "true", "1"}
            if main_only and not is_main:
                continue
            pages = doc.get("pages") or []
            text = PAGE_BREAK.join(
                str(p.get("page text") or p.get("page_text") or "") for p in pages
            ).strip()
            if not text:
                continue
            file_id = text_of(fmeta.get("file_ID")) or text_of(dmeta.get("document_ID")) or f"{project_id}-{i}"
            title = (
                text_of(dmeta.get("document_title"))
                or text_of(fmeta.get("section_or_volume_title"))
                or project_meta["project_title"]
            )
            yield Document(
                doc_id=Document.make_id(self.name, file_id),
                source=self.name,
                native_id=file_id,
                source_type=self.source_type,
                title=title or None,
                url=f"https://huggingface.co/datasets/{REPO_ID}",
                year=year,
                publisher=project_meta["lead_agency"] or None,
                authors=[a for a in [text_of(dmeta.get("prepared_by"))] if a],
                jurisdiction=[state.abbrev, *counties],
                text=text,
                license="CC0-1.0",
                releasable=True,
                query=f"state:{state.state}",
                extra={
                    **project_meta,
                    "document_type": text_of(dmeta.get("document_type")),
                    "file_name": text_of(fmeta.get("file_name")),
                    "main_document": is_main,
                    "n_pages": len(pages),
                    "ce_category": text_of(dmeta.get("ce_category")),
                },
            )

    # --- file access -----------------------------------------------------------------

    def _list_files(self, processes: list[str], agencies: set[str], local_dir: str | None) -> list[str]:
        if local_dir:
            root = Path(local_dir)
            files = [str(p.relative_to(root)) for p in root.glob("*/*/*.jsonl")]
        else:
            from huggingface_hub import list_repo_files

            files = list_repo_files(REPO_ID, repo_type="dataset")
        keep = []
        for f in sorted(files):
            parts = f.split("/")
            if len(parts) != 3 or not f.endswith(".jsonl"):
                continue
            if parts[0].upper() in processes and (not agencies or parts[1].upper() in agencies):
                keep.append(f)
        log.info("%d NEPATEC files selected", len(keep))
        return keep

    def _local_file(self, rel_path: str, local_dir: str | None) -> str:
        if local_dir:
            return str(Path(local_dir) / rel_path)
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import GatedRepoError

        # Keep the (large) Hugging Face cache with the corpus data, not in $HOME,
        # unless the user has already pointed HF_HOME somewhere.
        cache_dir = None if os.environ.get("HF_HOME") else str(data_dir() / "cache" / "huggingface")
        try:
            return hf_hub_download(REPO_ID, rel_path, repo_type="dataset", cache_dir=cache_dir)
        except GatedRepoError:
            raise SystemExit(
                f"No access to {REPO_ID}. Accept the terms at https://huggingface.co/datasets/{REPO_ID} "
                "while logged in, then run `hf auth login` (or set HF_TOKEN) and retry."
            ) from None


def _read_jsonl(path: str) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                log.warning("%s line %d: bad JSON (%s)", path, n, exc)
