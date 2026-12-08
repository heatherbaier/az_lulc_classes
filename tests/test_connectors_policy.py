"""Federal Register, NEPATEC and LegiScan connectors, tested offline."""

import base64
import io
import json
import zipfile

import pytest
from conftest import FakeSession, Redirect

from azcorpus.connectors.federal_register import FederalRegisterConnector
from azcorpus.connectors.legiscan import LegiScanConnector, LegiScanError
from azcorpus.connectors.nepatec import NepatecConnector, StateFilter, year_from_project_id
from azcorpus.text import html_to_text

# --- Federal Register (fixture is a trimmed live response, Dec 2026) -------------------


def _fr(*payloads):
    conn = FederalRegisterConnector(session=FakeSession(*payloads))
    conn.min_interval = 0
    return conn


def test_federal_register_full_text(load_fixture):
    page = load_fixture("federal_register_page.json")
    html = "<html><body><pre>EPA approves Arizona&#39;s UIC program.\n\nSection 2.</pre></body></html>"
    conn = _fr({"count": 1}, page, html)
    (doc,) = conn.fetch("arizona groundwater", agencies="environmental-protection-agency", from_year=2025)

    assert doc.doc_id == "federal_register:2025-17769"
    assert doc.text.startswith("EPA approves Arizona's UIC program.")
    assert doc.extra["text_is_abstract"] is False
    assert doc.publisher == "Environmental Protection Agency"
    assert doc.releasable is True

    _, params = conn.session.calls[1]
    assert params["conditions[agencies][]"] == ["environmental-protection-agency"]
    assert params["conditions[publication_date][gte]"] == "2025-01-01"


def test_federal_register_keeps_abstract_when_blocked(load_fixture):
    page = load_fixture("federal_register_page.json")
    page["results"] = page["results"] * 5
    blocked = Redirect("https://unblock.federalregister.gov/")
    conn = _fr({"count": 5}, page, blocked, blocked, blocked)
    docs = list(conn.fetch("x", from_year=2025, to_year=2025))

    assert len(docs) == 5
    assert all(d.extra["text_is_abstract"] for d in docs)
    assert docs[0].text.startswith("The U.S. Environmental Protection Agency")
    # After 3 blocks in a row it stops asking: 1 probe + 1 search + 3 text requests.
    assert len(conn.session.calls) == 5


def test_federal_register_splits_by_year_at_result_cap(load_fixture):
    page = load_fixture("federal_register_page.json")
    empty = {"count": 0, "results": [], "next_page_url": None}
    conn = _fr({"count": 10_000}, page, empty)
    docs = list(conn.fetch("arizona", from_year=2024, to_year=2025, fetch_text=False))
    assert len(docs) == 1
    years = [c[1]["conditions[publication_date][gte]"] for c in conn.session.calls[1:]]
    assert years == ["2024-01-01", "2025-01-01"]


def test_federal_register_skips_routine_notices(load_fixture):
    page = load_fixture("federal_register_page.json")
    routine = dict(page["results"][0], document_number="X", title="Quarterly Status Report of Water Service")
    page["results"] = [routine, *page["results"]]
    conn = _fr({"count": 2}, page)
    docs = list(conn.fetch("x", from_year=2025, to_year=2025, fetch_text=False))
    assert [d.native_id for d in docs] == ["2025-17769"]
    conn = _fr({"count": 2}, page)
    assert len(list(conn.fetch("x", from_year=2025, to_year=2025, fetch_text=False, exclude_titles=""))) == 2


def test_html_to_text():
    assert html_to_text("<p>One &amp; two</p><script>x()</script><p>Three</p>") == "One & two\n\nThree"


# --- NEPATEC (fixtures follow the dataset card's schema) --------------------------------


def test_state_filter():
    az = StateFilter("arizona")
    assert az.match("X", "Phoenix, AZ") == ["location"]
    assert az.match("DOI-BLM-AZ-C010-2020-0001-EA", "") == ["blm_office"]
    assert az.match("X", "Pima County") == ["county:Pima"]
    assert az.match("X", "Clark County, Nevada") == []
    assert az.match("X", "Yuma County, Colorado") == []  # Yuma deliberately not a county cue


def test_nepatec_year_from_id():
    assert year_from_project_id("DOI-BLM-AZ-C020-2023-0007-EA") == 2023
    assert year_from_project_id("P1") is None


def test_nepatec_filters_to_arizona(fixtures_dir):
    conn = NepatecConnector()
    docs = list(conn.fetch("arizona", local_dir=str(fixtures_dir / "nepatec")))

    ids = sorted(d.native_id for d in docs)
    assert ids == ["F1", "F2", "F3", "F5"]  # Nevada project (F4) dropped
    f1 = next(d for d in docs if d.native_id == "F1")
    assert f1.text == "Desert scrub would be converted to solar arrays.\fPage two."
    assert f1.jurisdiction == ["AZ", "Maricopa"]
    assert f1.extra["project_title"] == "Sonoran Solar Project"
    assert f1.extra["main_document"] is True and f1.extra["n_pages"] == 2
    assert f1.license == "CC0-1.0" and f1.releasable
    f3 = next(d for d in docs if d.native_id == "F3")
    assert f3.year == 2020 and f1.year is None


def test_nepatec_options(fixtures_dir):
    conn = NepatecConnector()
    local = str(fixtures_dir / "nepatec")
    main = [d.native_id for d in conn.fetch("arizona", local_dir=local, main_only=True)]
    assert "F2" not in main
    eis = [d.native_id for d in conn.fetch("arizona", local_dir=local, processes="EIS")]
    assert eis == ["F5"]
    blm = [d.native_id for d in conn.fetch("arizona", local_dir=local, agencies=["BLM"])]
    assert "F5" not in blm


# --- LegiScan (fixtures follow the API documentation; untested live) --------------------


def _dataset_zip(bills):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for b in bills:
            zf.writestr(f"AZ/2023-2024_56th_Legislature/bill/{b['bill_number']}.json", json.dumps({"bill": b}))
    return base64.b64encode(buf.getvalue()).decode()


BILLS = [
    {
        "bill_id": 1, "bill_number": "HB2001", "state": "AZ", "title": "Groundwater; rural management areas",
        "description": "An act relating to groundwater.", "status_date": "2023-03-01", "status": 4,
        "state_link": "https://www.azleg.gov/bill/HB2001", "subjects": [{"subject_name": "Water"}],
        "texts": [{"doc_id": 11, "date": "2023-01-10"}, {"doc_id": 12, "date": "2023-02-20"}],
    },
    {
        "bill_id": 2, "bill_number": "SB1002", "state": "AZ", "title": "Lottery; appropriation",
        "description": "An act relating to the lottery.", "status_date": "2023-04-01", "subjects": [], "texts": [],
    },
]
SESSION = {"session_id": 2000, "access_key": "k", "year_start": 2023, "year_end": 2024,
           "session_name": "56th Legislature", "state": "AZ"}


def test_legiscan_fetch():
    html = base64.b64encode(b"<html><body><p>Section 1. Groundwater.</p></body></html>").decode()
    session = FakeSession(
        {"status": "OK", "datasetlist": [SESSION]},
        {"status": "OK", "dataset": {"session_id": 2000, "zip": _dataset_zip(BILLS)}},
        {"status": "OK", "text": {"doc": html, "mime": "text/html"}},
    )
    conn = LegiScanConnector(session=session, api_key="test")
    conn.min_interval = 0
    docs = list(conn.fetch("groundwater|land use", from_year=2023))

    assert [d.extra["bill_number"] for d in docs] == ["HB2001", "SB1002"]
    hb, sb = docs
    assert hb.text == "Section 1. Groundwater." and hb.extra["matched_query"]
    assert sb.text.startswith("Lottery; appropriation.") and sb.extra["text_is_description"]
    assert session.calls[2][1]["id"] == 12  # latest text version only
    assert conn.queries_used == 3


def test_legiscan_requires_key(monkeypatch):
    monkeypatch.delenv("LEGISCAN_API_KEY", raising=False)
    with pytest.raises(LegiScanError):
        list(LegiScanConnector().fetch("x"))
