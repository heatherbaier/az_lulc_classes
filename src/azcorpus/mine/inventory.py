"""Merge all term files into one candidate-term inventory (methods.md B output, first cut).

One row per normalized term:
  methods            which extractors found it (noun_chunks, phrases, keyphrases, gliner)
  passages           distinct passages containing it (any method)
  docs, groups       distinct documents and projects/documents (after the workset cap)
  weighted           passages x group_weight (undoes the per-project cap)
  balanced           passages x source_type_weight (each source type counts equally)
  by_source_type     JSON {source_type: passages}
  by_decade          JSON {decade: passages}
  first_year, last_year
  gliner_labels      JSON {label: passages} where GLiNER tagged it
  keyphrase_passages passages where it was a top keyphrase
  gliner_passages    passages where GLiNER tagged it with a land-type label
  name_share         share of occurrences written as a capitalized name ("Lake Powell")
  is_name            contains a word that is almost always capitalized ("Mead", "Pima"), and
                     is mostly written as a name or rarely seen with its case (phrases
                     are lower-cased). Title Case headings such as
                     "Affected Environment" are not names, since their words appear in
                     lower case elsewhere
  bg_passages        background passages (rejected as not about land) containing it
  land_assoc         log2 of the term's rate in the workset over its rate in the
                     background (+0.5 smoothing). High: tied to land text ("fallow field").
                     Near 0 or below: general or report vocabulary ("section", "comment")
  seed_tier          scheme / regional / generic if the seed lexicon lists it, else null
                     (null = candidate concept the seed vocabulary does not have)

Terms found in fewer than `min_passages` passages are left out. Salience metrics
(normalized frequency, bursts, news vs planning) are a later step built on this.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections import Counter, defaultdict
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from azcorpus.lexicon import Lexicon
from azcorpus.mine import normalize_term, require, run_dir, write_manifest

log = logging.getLogger(__name__)

METHODS = ["noun_chunks", "phrases", "keyphrases", "gliner"]


def is_name(surface: str | None) -> bool:
    """'Colorado River', 'Lake Powell', 'Copper World': every word capitalized.
    Single capitalized words are not counted (sentence-initial nouns)."""
    words = (surface or "").split()
    return len(words) > 1 and all(w[:1].isupper() for w in words if w.isalpha() and len(w) > 3)


def _seed_tiers(lexicon: Lexicon) -> dict[str, str]:
    return {normalize_term(t.text): t.tier for t in lexicon.terms if t.tier != "ignore"}


def inventory(workset: str, min_passages: int = 5, lexicon_path: str | None = None) -> dict[str, Any]:
    out = run_dir(workset)
    started = time.time()
    ws = pq.read_table(
        require(workset, "workset.parquet", "workset"),
        columns=["passage_id", "doc_id", "group_id", "source_type", "year", "decade", "group_weight",
                 "source_type_weight"],
    ).to_pylist()
    meta = {r["passage_id"]: r for r in ws}
    del ws

    passages: dict[str, set] = defaultdict(set)
    methods: dict[str, set] = defaultdict(set)
    labels: dict[str, Counter] = defaultdict(Counter)
    keyphrase_hits: Counter = Counter()
    named: Counter = Counter()  # occurrences written as a capitalized name
    occurrences: Counter = Counter()
    word_total: Counter = Counter()  # how often each word is capitalized, across all surfaces
    word_caps: Counter = Counter()
    used = []
    for method in METHODS:
        path = out / f"terms_{method}.parquet"
        if not path.exists():
            continue
        used.append(method)
        cols = ["passage_id", "term", "surface"] + (["label"] if method == "gliner" else [])
        for batch in pq.ParquetFile(path).iter_batches(batch_size=200_000, columns=cols):
            pids, terms = batch.column("passage_id").to_pylist(), batch.column("term").to_pylist()
            surfaces = batch.column("surface").to_pylist()
            labs = batch.column("label").to_pylist() if method == "gliner" else [None] * len(pids)
            for pid, term, surf, lab in zip(pids, terms, surfaces, labs):
                # Re-normalize from the text as written, so normalization fixes apply
                # without rerunning extraction.
                term = normalize_term(surf) if surf else term
                if not term:
                    continue
                if method != "phrases":  # phrases are lower-cased tokens; no case to read
                    occurrences[term] += 1
                    if is_name(surf):
                        named[term] += 1
                    for w in surf.split():
                        if w.isalpha() and len(w) > 2:
                            word_total[w.lower()] += 1
                            word_caps[w.lower()] += w[0].isupper()
                passages[term].add(pid)
                methods[term].add(method)
                if lab:
                    labels[term][lab] += 1
                if method == "keyphrases":
                    keyphrase_hits[term] += 1
        log.info("inventory: read %s", method)
    if not used:
        raise SystemExit(f"No term files in {out}: run `azcorpus mine nouns` (or another extractor) first")

    proper = {w for w, n in word_total.items() if n >= 5 and word_caps[w] / n >= 0.9}

    background: Counter = Counter()
    n_background = 0
    bg_path = out / "terms_background.parquet"
    if bg_path.exists():
        bg = pq.read_table(bg_path, columns=["passage_id", "surface"])
        seen_pairs = set()
        for pid, surf in zip(bg.column("passage_id").to_pylist(), bg.column("surface").to_pylist()):
            term = normalize_term(surf)
            if term and (pid, term) not in seen_pairs:
                seen_pairs.add((pid, term))
                background[term] += 1
        n_background = len(set(bg.column("passage_id").to_pylist()))
        del bg, seen_pairs
    n_workset = len(meta)

    seeds = _seed_tiers(Lexicon.load(lexicon_path))
    rows = []
    for term, pids in passages.items():
        if len(pids) < min_passages:
            continue
        ms = [meta[p] for p in pids if p in meta]
        years = [m["year"] for m in ms if m["year"]]
        rows.append({
            "term": term,
            "methods": sorted(methods[term]),
            "passages": len(ms),
            "docs": len({m["doc_id"] for m in ms}),
            "groups": len({m["group_id"] for m in ms}),
            "weighted": round(sum(m["group_weight"] for m in ms), 2),
            "balanced": round(sum(m["source_type_weight"] for m in ms), 2),
            "by_source_type": json.dumps(dict(Counter(m["source_type"] for m in ms))),
            "by_decade": json.dumps({str(k): v for k, v in sorted(Counter(m["decade"] for m in ms if m["decade"]).items())}),
            "first_year": min(years) if years else None,
            "last_year": max(years) if years else None,
            "gliner_labels": json.dumps(dict(labels[term])) if labels[term] else None,
            "keyphrase_passages": keyphrase_hits[term],
            "gliner_passages": sum(labels[term].values()),
            "name_share": round(named[term] / occurrences[term], 3) if occurrences[term] else None,
            # Contains an always-capitalized word, and is mostly written as a name (or is
            # seldom seen with its case, e.g. found only by phrases: "pima county").
            "is_name": any(w in proper for w in term.split())
            and (occurrences[term] < 5 or named[term] / occurrences[term] >= 0.5),
            "bg_passages": background[term] if n_background else None,
            "land_assoc": round(math.log2(((len(ms) + 0.5) / n_workset) / ((background[term] + 0.5) / n_background)), 2)
            if n_background else None,
            "seed_tier": seeds.get(term),
        })
    rows.sort(key=lambda r: -r["passages"])
    schema = pa.schema([
        ("term", pa.string()), ("methods", pa.list_(pa.string())), ("passages", pa.int32()),
        ("docs", pa.int32()), ("groups", pa.int32()), ("weighted", pa.float32()), ("balanced", pa.float32()),
        ("by_source_type", pa.string()), ("by_decade", pa.string()), ("first_year", pa.int32()),
        ("last_year", pa.int32()), ("gliner_labels", pa.string()), ("keyphrase_passages", pa.int32()),
        ("gliner_passages", pa.int32()), ("name_share", pa.float32()), ("is_name", pa.bool_()),
        ("bg_passages", pa.int32()), ("land_assoc", pa.float32()), ("seed_tier", pa.string()),
    ])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), out / "term_inventory.parquet")
    info = {
        "methods": used, "min_passages": min_passages, "terms": len(rows),
        "workset_passages": n_workset, "background_passages": n_background,
        "terms_in_seed_lexicon": sum(1 for r in rows if r["seed_tier"]),
        "seconds": round(time.time() - started),
    }
    write_manifest(workset, "inventory", info)
    return info


def show(workset: str, top: int = 40, min_for_assoc: int = 50) -> None:
    """Print ranked term lists. Lists for steps that have not run are skipped."""
    table = pq.read_table(require(workset, "term_inventory.parquet", "inventory")).to_pylist()
    print(f"{len(table):,} terms in {workset}\n")
    # "New" = not in the seed lexicon and not a name of a place, project or agency.
    new = [r for r in table if not r["seed_tier"] and not r["is_name"]]
    has_bg = any(r["land_assoc"] is not None for r in table)
    lists = [("Most frequent terms", table[:top])]
    if has_bg:
        common = [r for r in new if r["passages"] >= min_for_assoc]
        lists += [
            (f"Most land-associated NEW terms (land_assoc, >= {min_for_assoc} passages)",
             sorted(common, key=lambda r: -r["land_assoc"])[:top]),
            ("Most frequent NEW terms with land_assoc >= 1 (twice as common in land text)",
             [r for r in new if r["land_assoc"] >= 1][:top]),
            ("Least land-associated frequent terms (report and general vocabulary)",
             sorted(common, key=lambda r: r["land_assoc"])[:top // 2]),
        ]
    else:
        lists.append(("Most frequent NEW terms (run `mine background` for land association)", new[:top]))
    if any(r["gliner_passages"] for r in table):
        lists.append(("NEW terms GLiNER tagged most often", sorted(new, key=lambda r: -r["gliner_passages"])[:top]))
    if any(r["keyphrase_passages"] for r in table):
        lists.append(("NEW terms most often a top keyphrase", sorted(new, key=lambda r: -r["keyphrase_passages"])[:top]))
    lists.append(("Most frequent names (places, projects, agencies)", [r for r in table if r["is_name"]][:top]))

    for title, rows in lists:
        print(f"--- {title}")
        print(f"  {'passages':>8s} {'weighted':>9s} {'assoc':>6s}  {'term':45s} methods")
        for r in rows:
            label = ""
            if r["gliner_labels"]:
                lab = json.loads(r["gliner_labels"])
                label = f"  [{max(lab, key=lab.get)}]"
            assoc = f"{r['land_assoc']:6.1f}" if r["land_assoc"] is not None else "     -"
            print(f"  {r['passages']:>8,d} {r['weighted']:>9,.0f} {assoc}  {r['term'][:45]:45s} "
                  f"{','.join(m[:4] for m in r['methods'])}{label}")
        print()
