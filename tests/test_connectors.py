import datetime as dt

from conftest import FakeSession

from azcorpus.connectors.chronam import (
    ChronAmConnector,
    decade_ranges,
    fulltext_url,
    native_id_from_url,
)
from azcorpus.connectors.openalex import OpenAlexConnector, rebuild_abstract


def test_rebuild_abstract_orders_by_position():
    index = {"world": [1], "hello": [0, 2]}
    assert rebuild_abstract(index) == "hello world hello"
    assert rebuild_abstract(None) is None


def test_openalex_fetch(load_fixture):
    session = FakeSession(load_fixture("openalex_page.json"), {"results": []})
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
    assert "title_and_abstract.search:fallowing Arizona" in params["filter"]
    assert "search" not in params
    assert "from_publication_date:1990-01-01" in params["filter"]
    assert "api_key" not in params


def test_openalex_paging_with_and_without_key(load_fixture):
    first = load_fixture("openalex_page.json")
    empty = {"meta": {"next_cursor": None}, "results": []}

    no_key = OpenAlexConnector(session=FakeSession(first, empty), api_key=None)
    no_key.min_interval = 0
    list(no_key.fetch("x"))
    pages = [p.get("page") for _, p in no_key.session.calls]
    assert pages == [1, 2] and all("cursor" not in p for _, p in no_key.session.calls)

    keyed_first = dict(first, meta={"next_cursor": "abc"})
    keyed = OpenAlexConnector(session=FakeSession(keyed_first, empty), api_key="k")
    keyed.min_interval = 0
    list(keyed.fetch("x"))
    assert [p.get("cursor") for _, p in keyed.session.calls] == ["*", "abc"]
    assert all(p["api_key"] == "k" for _, p in keyed.session.calls)


def test_openalex_respects_max_results(load_fixture):
    page = load_fixture("openalex_page.json")
    page["meta"]["next_cursor"] = "abc"  # would page on without the limit
    conn = OpenAlexConnector(session=FakeSession(page), api_key="k")
    conn.min_interval = 0
    assert len(list(conn.fetch("x", max_results=1))) == 1


def test_chronam_native_id():
    url = "https://www.loc.gov/resource/sn84020558/1912-03-01/ed-1/?sp=3"
    assert native_id_from_url(url) == "sn84020558/1912-03-01/ed-1/seq-3"


def test_chronam_fulltext_url():
    snippet_url = (
        "https://tile.loc.gov/text-services/word-coordinates-service?format=alto_xml"
        "&segment=%2Fservice%2Fx%2F0184.xml&q=canal&relevant_snippet=1"
    )
    url = fulltext_url(snippet_url)
    assert "segment=%2Fservice%2Fx%2F0184.xml" in url and "full_text=1" in url
    assert "relevant_snippet" not in url and "q=" not in url
    assert fulltext_url(None) is None


def test_chronam_fetch(load_fixture):
    # Fixtures are trimmed copies of live loc.gov responses (Dec 2026).
    session = FakeSession(load_fixture("chronam_page.json"), load_fixture("chronam_fulltext.json"))
    conn = ChronAmConnector(session=session)
    conn.min_interval = 0
    docs = list(conn.fetch("irrigation", start_year=1942, end_year=1942))

    assert len(docs) == 1
    doc = docs[0]
    assert doc.doc_id == "chronam:sn83025332/1942-06-25/ed-1/seq-1"
    assert doc.url.startswith("https://")
    assert "WAR RELOCATION AUTHORITY" in doc.text.replace("7AR", "WAR")
    assert doc.extra["text_is_snippet"] is False
    assert doc.jurisdiction == ["AZ", "Poston"]
    assert doc.date == dt.date(1942, 6, 25)
    _, params = session.calls[0]
    assert params["fa"] == "location_state:arizona"
    assert params["dates"] == "1940/1949"
    assert "full_text=1" in session.calls[1][0]


def test_chronam_keeps_snippet_when_text_missing(load_fixture):
    session = FakeSession(load_fixture("chronam_page.json"), {})
    conn = ChronAmConnector(session=session)
    conn.min_interval = 0
    (doc,) = conn.fetch("x")
    assert doc.text and doc.extra["text_is_snippet"] is True


def test_chronam_decade_ranges():
    assert decade_ranges(None, None) == [None]
    assert decade_ranges(1905, 1921) == ["1900/1909", "1910/1919", "1920/1929"]


def test_chronam_trims_to_exact_years(load_fixture):
    # The fixture page is dated 1942: outside 1940-1941, so dropped without fetching text.
    session = FakeSession(load_fixture("chronam_page.json"))
    conn = ChronAmConnector(session=session)
    conn.min_interval = 0
    assert list(conn.fetch("x", start_year=1940, end_year=1941)) == []
    assert len(session.calls) == 1
