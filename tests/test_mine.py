import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from azcorpus.build import build
from azcorpus.mine import load_config, normalize_term, run_dir
from azcorpus.mine.inventory import inventory, land_assoc
from azcorpus.mine.terms import TERM_SCHEMA, mmr
from azcorpus.mine.workset import make_workset, read_workset
from azcorpus.schema import Document, SourceType
from azcorpus.store import RunWriter, data_dir

LAND = (
    "Developers in Buckeye, Arizona converted fallowed alfalfa fields and pecan orchards into "
    "master-planned communities. The county rezoned the cropland for homes near the canal, and "
    "utility-scale solar farms went up on state trust land along the Gila River."
)
LAND_B = (
    "The proposed transmission line would cross creosote bush flats, desert washes and grazing "
    "allotments managed by the Bureau of Land Management south of Tucson, Arizona, before reaching "
    "a substation beside irrigated cotton fields and a new industrial park near Casa Grande."
)


def _corpus():
    """Two NEPATEC documents from one project (8 passages) and one news story (1 passage)."""
    nepa = [
        Document(doc_id=f"nepatec:{n}", source="nepatec", native_id=str(n), source_type=SourceType.PLANNING,
                 text="\f".join(f"{base} Page {i} adds acres of riparian habitat near Yuma." for i in range(4)),
                 releasable=True, extra={"project_id": "P1", "project_title": "Big EIS"})
        for n, base in ((1, LAND), (2, LAND_B))
    ]
    news = Document(doc_id="news:1", source="news", native_id="1", source_type=SourceType.NEWS,
                    text=LAND + " Tucson residents asked about water.", releasable=False)
    with RunWriter("nepatec", "r1", params={}) as w:
        w.write(nepa)
    with RunWriter("news", "r1", params={}) as w:
        w.write([news])
    build("v1")


def test_normalize_term():
    assert normalize_term("Pecan orchards") == "pecan orchard"
    assert normalize_term("the mobile-home parks,") == "the mobile home park"
    assert normalize_term("United States") == "united states"
    assert normalize_term("communities") == "community" and normalize_term("grass") == "grass"
    assert normalize_term("right_of_way") == "right of way"
    assert normalize_term("species") == "species" and normalize_term("endangered species") == "endangered species"
    assert normalize_term("time series") == "time series"


def test_workset_caps_groups_and_weights():
    _corpus()
    config = {"workset": {"cap_per_group": 3, "in_region_only": True}}
    info = make_workset("v1", None, config)
    rows = read_workset("v1").to_pylist()
    nepa = [r for r in rows if r["source"] == "nepatec"]
    assert len(nepa) == 3 and {r["group_id"] for r in nepa} == {"nepatec-project:P1"}
    assert all(r["group_weight"] == pytest.approx(8 / 3) for r in nepa)  # 8 passages in the project, 3 kept
    news = [r for r in rows if r["source"] == "news"]
    assert len(news) == 1 and news[0]["group_weight"] == 1
    # two source types, equal weighted totals
    assert sum(r["source_type_weight"] for r in nepa) == pytest.approx(sum(r["source_type_weight"] for r in news))
    assert info["counts"]["nepatec"]["passages_workset"] == 3
    again = make_workset("v1", "v1b", config)  # stable choice across runs
    assert [r["passage_id"] for r in read_workset("v1b").to_pylist()] == [r["passage_id"] for r in rows]
    assert again["passages"] == info["passages"]
    with pytest.raises(SystemExit):
        make_workset("v1", None, config)  # exists


def test_mmr_prefers_relevant_and_diverse():
    doc = np.array([1.0, 0.0, 0.0])
    cands = np.array([[0.99, 0.14, 0.0], [0.98, 0.2, 0.0], [0.7, 0.0, 0.71], [0.0, 1.0, 0.0]])
    cands = cands / np.linalg.norm(cands, axis=1, keepdims=True)
    assert mmr(doc, cands, top_n=2, diversity=0.0) == [0, 1]
    assert mmr(doc, cands, top_n=2, diversity=0.5) == [0, 2]  # skips the near-duplicate
    assert mmr(doc, cands[:0], top_n=2, diversity=0.5) == []


def test_inventory_merges_methods_and_flags_new_terms():
    _corpus()
    make_workset("v1", None, {"workset": {"cap_per_group": 3}})
    pids = [r["passage_id"] for r in read_workset("v1").to_pylist()]
    out = run_dir("v1")
    rows = lambda method, terms, label=None: pq.write_table(  # noqa: E731
        pa.Table.from_pylist(
            [{"passage_id": p, "term": t, "surface": t, "label": label, "score": 0.5} for p in pids for t in terms],
            schema=TERM_SCHEMA,
        ),
        out / f"terms_{method}.parquet",
    )
    rows("noun_chunks", ["pecan orchard", "cropland"])
    rows("gliner", ["pecan orchard"], label="agricultural land")
    info = inventory("v1", min_passages=1)
    inv = {r["term"]: r for r in pq.read_table(out / "term_inventory.parquet").to_pylist()}
    assert info["terms"] == 2
    pecan = inv["pecan orchard"]
    assert pecan["methods"] == ["gliner", "noun_chunks"] and pecan["passages"] == len(pids)
    assert pecan["seed_tier"] is None and inv["cropland"]["seed_tier"] == "scheme"
    assert json.loads(pecan["gliner_labels"]) == {"agricultural land": len(pids)}
    assert pecan["weighted"] == pytest.approx(3 * 8 / 3 + 1)  # cap undone: 8 NEPATEC + 1 news
    assert json.loads(pecan["by_source_type"]) == {"planning": 3, "news": 1}


def test_default_mining_config_parses():
    cfg = load_config()
    assert cfg["workset"]["cap_per_group"] > 0 and cfg["gliner"]["labels"]


def test_content_phrase_filter():
    pytest.importorskip("gensim")
    from azcorpus.mine.terms import content_phrase

    assert content_phrase("right_of_way") and content_phrase("active_management_area")
    assert not any(content_phrase(p) for p in ("he_said", "more_than", "has_been", "it_s", "u_s"))
    assert not content_phrase("blm_az_c030") and not content_phrase("43_cfr")
    from azcorpus.mine.terms import _tokens
    assert _tokens("See https://cronkitenews.azpbs.org/wp/x and www.blm.gov for alfalfa") == ["see", "and", "for", "alfalfa"]


def test_noun_chunks_end_to_end():
    spacy = pytest.importorskip("spacy")
    try:
        spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("en_core_web_sm not installed")
    from azcorpus.mine.terms import nouns, phrases

    _corpus()
    make_workset("v1", None, {"workset": {"cap_per_group": 3}})
    info = nouns("v1", {"noun_chunks": {"n_process": 1}})
    terms = set(pq.read_table(run_dir("v1") / "terms_noun_chunks.parquet").column("term").to_pylist())
    assert {"fallowed alfalfa field", "pecan orchard", "master planned community"} <= terms
    assert "buckeye" not in terms  # proper-noun-only chunks are skipped
    assert info["passages"] == 4
    info = phrases("v1", {"phrases": {"min_count": 2, "threshold": 0.1}})
    assert info["passages"] == 4


def test_is_name():
    from azcorpus.mine.inventory import is_name

    assert is_name("Colorado River") and is_name("Glen Canyon Dam") and is_name("Lake of the Woods")
    assert not is_name("pecan orchards") and not is_name("Orchards") and not is_name("Pecan orchards")


def test_land_association_and_names():
    _corpus()
    make_workset("v1", None, {"workset": {"cap_per_group": 3}})
    pids = [r["passage_id"] for r in read_workset("v1").to_pylist()]
    out = run_dir("v1")

    def write(name, rows):
        pq.write_table(pa.Table.from_pylist(
            [{"passage_id": p, "term": normalize_term(t), "surface": t, "label": None, "score": None} for p, t in rows],
            schema=TERM_SCHEMA), out / f"terms_{name}.parquet")

    # every workset passage mentions both; only "section" is also common in background text
    write("noun_chunks", [(p, t) for p in pids for t in ("pecan orchards", "section", "Lake Mead", "Lake Mead")]
          + [(p, "Affected Environment") for p in pids] + [(p, "affected environment") for p in pids[:1]])
    write("background", [(f"bg{i}", "section") for i in range(40)] + [(f"bg{i}", "comment") for i in range(40)]
          + [(f"news{i}", "purpose and need") for i in range(2)])
    # background passages: 40 rejected planning passages and 40 rejected news passages
    planning = {r["source_type"] for r in read_workset("v1").to_pylist() if r["source"] == "nepatec"}.pop()
    news = {r["source_type"] for r in read_workset("v1").to_pylist() if r["source"] == "news"}.pop()
    pq.write_table(pa.Table.from_pylist(
        [{"passage_id": f"bg{i}", "source_type": planning} for i in range(40)]
        + [{"passage_id": f"news{i}", "source_type": news} for i in range(40)]),
        data_dir() / "corpus" / "v1" / "passages_rejected_sample.parquet")
    inventory("v1", min_passages=1, min_stratum=1)
    inv = {r["term"]: r for r in pq.read_table(out / "term_inventory.parquet").to_pylist()}
    assert inv["pecan orchard"]["land_assoc"] > 2 > inv["section"]["land_assoc"]
    assert inv["section"]["bg_passages"] == 40
    assert set(json.loads(inv["pecan orchard"]["land_assoc_by_type"])) == {planning, news}
    assert inv["lake mead"]["is_name"]  # "Mead" is always capitalized
    assert not inv["affected environment"]["is_name"]  # a heading: its words also appear in lower case


def test_land_assoc_compares_within_source_type():
    """EIS boilerplate is in every planning passage, kept or rejected. Most kept passages
    are planning and most rejected ones news, so pooled counts would call it land-related."""
    from collections import Counter

    ws_size, bg_size = Counter(planning=900, news=100), Counter(planning=100, news=900)
    bg = {"planning": Counter({"purpose and need": 100}), "news": Counter()}
    r = land_assoc(Counter(planning=900), bg, ws_size, bg_size, ["planning", "news"], "purpose and need")
    assert abs(r["land_assoc"]) < 0.1  # pooled: log2((900/1000) / (100/1000)) > 3
    bg = {"planning": Counter({"orchard": 1}), "news": Counter({"orchard": 9})}
    r = land_assoc(Counter(planning=300, news=30), bg, ws_size, bg_size, ["planning", "news"], "orchard")
    assert r["land_assoc"] > 3
    assert land_assoc(Counter(), bg, ws_size, bg_size, [], "orchard")["land_assoc"] is None
