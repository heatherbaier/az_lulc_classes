import datetime as dt

from conftest import FakeSession

from azcorpus.connectors.chronam import ChronAmConnector, native_id_from_url
from azcorpus.connectors.openalex import OpenAlexConnector, rebuild_abstract


def test_rebuild_abstract_orders_by_position():
    index = {"world": [1], "hello": [0, 2]}
    assert rebuild_abstract(index) == "hello world hello"
    assert rebuild_abstract(None) is None


def test_openalex_fetch(load_fixture):
    session = FakeSession(load_fixture("openalex_page.json"))
    conn = OpenAlexConnector(session=session, api_key=None)
    conn.min_interval = 0
    docs = list(conn.fetch("fallowing Arizona", from_year=1990))

    assert len(docs) == 1  # the work without an abstract is skipped
    doc = docs[0]
    assert doc.doc_id == "openalex:W1111111111"
    assert doc.text == "Fallowing expanded near Phoenix."
    assert doc.date == dt.date(2019, 6, 15) and doc.year == 2019
    assert doc.authors == ["A. Researcher"]
    assert doc.publisher == "Example Journal of Land Use"
    assert doc.releasable is True and doc.license == "cc-by"

    _, params = session.calls[0]
    assert params["search"] == "fallowing Arizona"
    assert "from_publication_date:1990-01-01" in params["filter"]
    assert "api_key" not in params


def test_openalex_respects_max_results(load_fixture):
    page = load_fixture("openalex_page.json")
    page["meta"]["next_cursor"] = "abc"  # would page forever without the limit
    conn = OpenAlexConnector(session=FakeSession(page), api_key=None)
    conn.min_interval = 0
    assert len(list(conn.fetch("x", max_results=1))) == 1


def test_chronam_native_id():
    url = "https://www.loc.gov/resource/sn84020558/1912-03-01/ed-1/?sp=3"
    assert native_id_from_url(url) == "sn84020558/1912-03-01/ed-1/seq-3"


def test_chronam_fetch(load_fixture):
    session = FakeSession(load_fixture("chronam_page.json"))
    conn = ChronAmConnector(session=session)
    conn.min_interval = 0
    docs = list(conn.fetch("canal", start_year=1900, end_year=1920))

    assert len(docs) == 1
    doc = docs[0]
    assert doc.doc_id == "chronam:sn84020558/1912-03-01/ed-1/seq-3"
    assert "CANAL" in doc.text
    assert doc.jurisdiction == ["AZ", "Phoenix"]
    assert doc.releasable is True
    _, params = session.calls[0]
    assert params["fa"] == "location_state:arizona"
    assert params["dates"] == "1900/1920"


def test_chronam_falls_back_to_page_record():
    search = {
        "pagination": {"next": None},
        "results": [{"id": "https://www.loc.gov/resource/sn1/1910-01-01/ed-1/?sp=1", "date": "1910-01-01"}],
    }
    record = {"page": [{"fulltext_file": "https://tile.loc.gov/text/sn1.txt"}]}
    session = FakeSession(search, record, "OCR TEXT")
    conn = ChronAmConnector(session=session)
    conn.min_interval = 0
    (doc,) = conn.fetch("x")
    assert doc.text == "OCR TEXT"
    assert session.calls[1][0].endswith("?sp=1&fo=json")
