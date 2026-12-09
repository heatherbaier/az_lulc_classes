from conftest import FakeSession

from azcorpus.connectors import wordpress
from azcorpus.connectors.wordpress import AzLuminariaConnector, republished_from
from azcorpus.text import language
from azcorpus.stages.clean import strip_boilerplate

CATEGORIES = [{"id": 83, "name": "Environment"}, {"id": 85, "name": "Sports"}]


def test_fetch_posts_and_exclude_categories(load_fixture, monkeypatch):
    monkeypatch.setattr(wordpress, "PER_PAGE", 2)
    monkeypatch.setattr(AzLuminariaConnector, "min_interval", 0)
    posts = load_fixture("wordpress_posts.json")
    session = FakeSession(CATEGORIES, posts, [])  # categories, page 1 (full), page 2 (empty)
    docs = list(AzLuminariaConnector(session=session).fetch("*"))
    assert [d.native_id for d in docs] == ["64193", "64211"]
    d = docs[0]
    assert d.doc_id == "az_luminaria:64193" and d.source_type.value == "news"
    assert d.year == 2026 and d.language == "en" and not d.releasable
    assert "Project Blue" in d.title and len(d.text.split()) > 200 and "<div" not in d.text
    assert d.extra["categories"] == ["Environment"]
    assert docs[1].publisher == "High Country News" and docs[1].extra["republished_from"] == "High Country News"
    assert "search" not in session.calls[1][1] and session.calls[1][1]["order"] == "asc"
    assert session.calls[2][1]["page"] == 2

    session = FakeSession(CATEGORIES, posts, [])
    docs = list(AzLuminariaConnector(session=session).fetch("data center", exclude_categories="sports"))
    assert [d.native_id for d in docs] == ["64193"]
    assert session.calls[1][1]["search"] == "data center"


def test_language_and_outlet_detection():
    assert language("El agua de la ciudad es para los residentes del valle") == "es"
    assert language("The water of the city is for the residents of the valley") == "en"
    assert republished_from("This story was originally published in Spanish. Translated by X.") is None
    assert republished_from("This article first appeared on Arizona Center for Investigative Reporting and is"
                            " republished here under a Creative Commons license.") == "Arizona Center for Investigative Reporting"


def test_news_boilerplate():
    text = "Lee en español\nTucson approved the rezoning.\nCronkite News offers an audio version of this story using AI."
    assert strip_boilerplate(text, "az_luminaria").startswith("Tucson")
    assert "audio version" not in strip_boilerplate(text, "cronkite_news")


def test_spanish_passages_are_marked_not_english():
    from azcorpus.lexicon import Lexicon
    from azcorpus.stages.passages import passages_for

    lexicon = Lexicon({"schemes": {"x": {"classes": {"Cropland": ["cropland"]}}}})
    es = "Los residentes de casas móviles en el condado de Pima tienen ingresos más bajos que los dueños. " * 14
    en = "The county rezoned the cropland for homes after residents asked for more housing near the canal. " * 14
    doc = {"doc_id": "d", "source": "az_luminaria", "source_type": "news", "text": es + "\n\n" + en}
    results = list(passages_for(doc, lexicon, reject_sample_rate=1.0))
    assert results[0][1] == ["not_english", "no_land_terms"]
    assert results[1][0] is True
