import json

import pyarrow.parquet as pq

from azcorpus.build import build
from azcorpus.diagnostics import inspect
from azcorpus.lexicon import Lexicon
from azcorpus.schema import Document, SourceType
from azcorpus.stages import dedup
from azcorpus.stages.clean import quality, strip_boilerplate
from azcorpus.stages.passages import passages_for, split
from azcorpus.store import RunWriter

LEX = Lexicon(
    {
        "filter": {"min_generic": 2, "min_words": 5, "min_quality": 0.75},
        "schemes": {"nlcd": {"classes": {"Cultivated Crops": ["cropland"], "Barren Land": None}}},
        "regional": {"water": ["fallow", "land use"]},
        "generic": ["land", "acre", "parcel", "desert"],
    }
)

# --- lexicon --------------------------------------------------------------------------


def test_lexicon_tiers_and_forms():
    m = LEX.match("Fallowed croplands near the desert; 40-acre parcels. Land-use maps.")
    assert m.specific == {"fallow", "cropland", "land use"}
    assert m.generic == {"desert", "acre", "parcel"}  # "land" is inside "land use" here
    assert m.groups == {"nlcd", "water"}
    assert LEX.match("barren land").specific == {"barren land"}  # class name used when no terms


def test_lexicon_relevance_rule():
    assert LEX.is_relevant(LEX.match("a fallow field"))
    assert LEX.is_relevant(LEX.match("a desert parcel"))  # two generic terms
    assert not LEX.is_relevant(LEX.match("the desert"))  # only one generic term
    assert not LEX.is_relevant(LEX.match("basketball scores"))


def test_default_lexicon_loads():
    lx = Lexicon.load()
    tiers = {t.tier for t in lx.terms}
    assert tiers == {"scheme", "regional", "generic", "ignore"}
    assert lx.is_relevant(lx.match("The new data center sits on a 40-acre parcel."))


def test_ignore_phrases_are_not_counted():
    lx = Lexicon({"schemes": {"x": {"classes": {"Forest": ["forest"]}}}, "generic": ["land"],
                  "ignore": ["forest service", "bureau of land management"]})
    m = lx.match("The Forest Service and the Bureau of Land Management manage forest land.")
    assert m.specific == {"forest"} and m.generic == {"land"}
    assert not lx.match("The Forest Service met.").terms


# --- clean ----------------------------------------------------------------------------


def test_strip_federal_register_boilerplate():
    text = (
        "[Federal Register Volume 60, Number 21 (Wednesday, February 1, 1995)]\n[Notices]\n"
        "[Pages 6283-6289]\nFrom the Federal Register Online via the Government Publishing Office "
        "[www.gpo.gov]\n[FR Doc No: 95-2345]\n\nBureau of Reclamation\n[[Page 6284]]\nBody text."
    )
    assert strip_boilerplate(text, "federal_register") == "Bureau of Reclamation\nBody text."
    assert strip_boilerplate(text, "openalex") == text


def test_quality_separates_scrambled_ocr():
    assert quality("The project would convert 60 acres of desert scrub in La Paz County.") > 0.9
    assert quality("T MATER B RIAL BIOL FIS L SO OGI SHER URC CAL R EH CE E") < 0.75
    assert quality("1,234 5,678 9.10") == 0.0


# --- passages -------------------------------------------------------------------------


def test_split_keeps_pages_and_merges_short_paragraphs():
    text = "Para one.\n\nPara two.\fPage two text."
    chunks = split(text)
    assert [(c.page, c.text) for c in chunks] == [(1, "Para one. Para two."), (2, "Page two text.")]


def test_split_windows_text_without_punctuation():
    text = " ".join(["word"] * 650)  # OCR with no sentence ends
    sizes = [c.n_words for c in split(text)]
    assert sum(sizes) == 650 and max(sizes) <= 300


def test_passages_for_records_reasons():
    doc = {
        "doc_id": "x:1", "source": "x", "source_type": "news", "releasable": True,
        "text": "Farmers left two thousand acres of cropland fallow this year.\n\n"
                "The team won the game on Friday night at home again.",
    }
    rows = list(passages_for(doc, LEX, reject_sample_rate=1.0))
    assert len(rows) == 1  # short paragraphs merge into one passage
    kept, reasons, row = rows[0]
    assert kept and row["specific_terms"] == ["cropland", "fallow"]

    off_topic = dict(doc, text="The team won the game on Friday night at home again.")
    ((kept, reasons, row),) = passages_for(off_topic, LEX, reject_sample_rate=1.0)
    assert not kept and reasons == ["no_land_terms"] and row is not None
    ((_, _, row),) = passages_for(off_topic, LEX, reject_sample_rate=0.0)
    assert row is None  # rejected and not sampled


# --- dedup ----------------------------------------------------------------------------

STORY = " ".join(f"word{i}" for i in range(300))


def test_dedup_exact_and_near_duplicates():
    docs = [
        {"doc_id": "a", "text": STORY, "releasable": False},
        {"doc_id": "b", "text": STORY.upper(), "releasable": True},  # same after normalizing
        {"doc_id": "c", "text": STORY + " plus a short tagline", "releasable": False},
        {"doc_id": "d", "text": " ".join(f"other{i}" for i in range(300)), "releasable": True},
    ]
    (cluster,) = dedup.find_clusters(docs)
    assert cluster.members == ["a", "b", "c"]
    assert cluster.canonical == "b"  # releasable wins
    assert cluster.method == "minhash"


def test_canonical_prefers_full_text_over_abstract():
    full = {"doc_id": "f", "text": "x " * 10, "releasable": True, "_extra": {}}
    abstract = {"doc_id": "a", "text": "x " * 20, "releasable": True, "_extra": {"text_is_abstract": True}}
    assert min([abstract, full], key=dedup.canonical_key)["doc_id"] == "f"


# --- end to end -----------------------------------------------------------------------


def _doc(source, n, text, **kw):
    return Document(
        doc_id=f"{source}:{n}", source=source, native_id=str(n), source_type=SourceType.NEWS,
        text=text, releasable=True, **kw,
    )


def test_build_end_to_end(tmp_data_dir, capsys):
    land = " ".join(f"Developers bought {n} acres of fallow cropland near Buckeye for homes." for n in range(8))
    with RunWriter("news_a", "r1", params={}) as w:
        w.write([_doc("news_a", 1, land), _doc("news_a", 2, "The team won again on Friday night at home.")])
    with RunWriter("news_b", "r1", params={}) as w:
        w.write([_doc("news_b", 1, land + " Reprinted with permission.")])

    m = build("vtest")
    out = tmp_data_dir / "corpus" / "vtest"
    docs = pq.read_table(out / "documents.parquet").to_pylist()
    dups = pq.read_table(out / "duplicates.parquet").to_pylist()
    passages = pq.read_table(out / "passages.parquet").to_pylist()

    assert len(docs) == 2 and len(dups) == 1
    assert {d["cluster_size"] for d in docs} == {2, 1}
    assert len(passages) == 1 and "fallow" in passages[0]["specific_terms"]
    assert m["totals"]["passages_kept"] == 1
    assert m["params"]["lexicon_digest"]
    assert json.loads((out / "manifest.json").read_text())["version"] == "vtest"
    assert passages[0]["places"] == "arizona" and passages[0]["in_region"] is True  # Buckeye

    inspect("vtest", samples=1)
    report = capsys.readouterr().out
    assert "news_a" in report and "fallow" in report and "Concentration" in report


def test_places_and_region_rule():
    from azcorpus.stages import geo

    az = geo.places("Brenda SEZ in La Paz County, Arizona, near Phoenix")
    ks = geo.places("That area of Kansas east of U.S. 283 to the Nebraska border")
    tribes = geo.places("the Colorado River Indian Tribes and Lake Mead")
    assert (az.label, az.arizona) == ("arizona", 3)
    assert ks.label == "other"
    assert (tribes.arizona, tribes.southwest) == (1, 1)  # longest name wins over "Colorado River"
    assert geo.places("West Virginia").other == 1 and geo.places("Glendale and Mesa").total == 0

    none = geo.Places()
    assert geo.in_region(az, 0.1) and not geo.in_region(ks, 0.9)
    assert geo.in_region(none, 0.8) and not geo.in_region(none, 0.2) and geo.in_region(none, None)
    assert geo.in_region(none, 0.2, local=True) and not geo.in_region(ks, 0.2, local=True)


def test_infer_year_from_running_headers():
    from azcorpus.stages.clean import infer_year

    text = "Draft PEIS December 2010\fcites a June 1985 study\fDraft PEIS December 2010\fby March 2035, March 2035, March 2035"
    assert infer_year(text, max_year=2026) == 2010
    assert infer_year("issued May 2001 only once", max_year=2026) is None


def test_tables_are_rejected():
    from azcorpus.stages.clean import numeric_share

    table = "IV-B 640 2.07 2.70 0.63 C IV-B 640 0.83 0.93 0.10 C IV-B 640 0.15 0.83 0.68 C " * 4
    prose = "A total of 615.2 acres of State Trust land would be required under Alternative 3."
    assert numeric_share(table) > 0.3 > numeric_share(prose)
    lexicon = Lexicon({"schemes": {"x": {"classes": {"Cropland": ["cropland"]}}}, "filter": {"max_numeric": 0.3}})
    doc = {"doc_id": "d", "source": "s", "source_type": "planning", "text": table + " cropland"}
    (kept, reasons, _), = passages_for(doc, lexicon, reject_sample_rate=1.0)
    assert not kept and "table" in reasons and "no_land_terms" not in reasons


def test_ambiguous_terms_need_a_real_land_word():
    lex = Lexicon(
        {
            "schemes": {"x": {"classes": {"Water": ["stream", "lake"], "Barren": ["landfill"]}}},
            "generic": ["land", "hospital"],
            "ambiguous": ["stream", "lake", "hospital"],
        }
    )
    waste = lex.match("monitor each process stream at the plant")
    assert waste.specific == set() and waste.generic == {"stream"} and not lex.is_relevant(waste)
    assert lex.is_relevant(lex.match("the landfill and its leachate stream"))
    assert not lex.is_relevant(lex.match("the Lake Havasu City hospital board"))  # two ambiguous words only
    assert lex.is_relevant(lex.match("the lake shore and the land around it"))


def test_fix_letter_spacing():
    from azcorpus.stages.clean import fix_letter_spacing

    spaced = "A  s u r v e y  w o u l d  b e  c o m p l e t e d  b e f o r e  w o r k"
    assert fix_letter_spacing(spaced) == ("A survey would be completed before work", 1, 0)
    assert fix_letter_spacing("A s u r v e y w o u l d b e d o n e")[1:] == (0, 1)
    assert fix_letter_spacing("Normal  text  with  double  spaces.")[0] == "Normal  text  with  double  spaces."


def test_sentence_cut_by_page_break_is_carried_over():
    cut = "The basin and range topography of the Chihuahuan Desert consists of broad valleys bordered by"
    chunks = split(cut + "\fjagged mountain ranges. " + "Next topic sentence here. " * 5 + "\fA new page.")
    assert chunks[0].page == 1 and chunks[0].text.startswith("The basin") and "jagged mountain ranges" in chunks[0].text
    assert chunks[-1].page == 3
