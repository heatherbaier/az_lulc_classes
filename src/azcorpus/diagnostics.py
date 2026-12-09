"""`azcorpus inspect <version>`: what is in a built corpus, and what the filter did.

Reads only the columns it needs; passage text is loaded just for the samples.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

from azcorpus.store import data_dir


def _pct(n: int, total: int) -> str:
    return f"{100 * n / total:5.1f}%" if total else "  -  "


def _section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def _group_labels(corpus: Path) -> dict[str, str]:
    """doc_id -> a label for concentration stats: NEPATEC project, else document title."""
    docs = pq.read_table(corpus / "documents.parquet", columns=["doc_id", "source", "title", "extra"]).to_pylist()
    labels = {}
    for d in docs:
        extra = json.loads(d["extra"]) if d.get("extra") else {}
        if d["source"] == "nepatec" and extra.get("project_id"):
            title = extra.get("project_title") or ""
            labels[d["doc_id"]] = f"{extra['project_id']}  {title[:60]}"
        else:
            labels[d["doc_id"]] = (d.get("title") or d["doc_id"])[:80]
    return labels


def _print_samples(path: Path, ids: list[str], label: str) -> None:
    if not ids:
        return
    print(f"\n--- {label} ({len(ids)} random) ---")
    table = pq.read_table(
        path,
        columns=[c for c in ("passage_id", "source", "year", "specific_terms", "generic_terms", "reject_reasons",
                             "quality", "places", "text") if c in pq.read_schema(path).names],
        filters=[("passage_id", "in", ids)],
    )
    for r in table.to_pylist():
        terms = ", ".join(r["specific_terms"] + [f"({g})" for g in r["generic_terms"]]) or "-"
        reasons = f"  rejected: {', '.join(r['reject_reasons'])}" if r["reject_reasons"] else ""
        where = f"  place={r['places']}" if "places" in r else ""
        print(f"\n[{r['source']} {r['year'] or ''}] {r['passage_id']}  q={r['quality']:.2f}{where}{reasons}")
        print(f"  terms: {terms}")
        print(f"  {' '.join(r['text'].split())[:400]}")


def inspect(version: str, samples: int = 5, top: int = 12, seed: int = 0) -> None:
    corpus = data_dir() / "corpus" / version
    if not corpus.exists():
        raise SystemExit(f"No corpus at {corpus}")
    manifest = json.loads((corpus / "manifest.json").read_text())
    rng = random.Random(seed)

    cols = ["passage_id", "doc_id", "source", "year", "specific_terms"]
    has_geo = "in_region" in pq.read_schema(corpus / "passages.parquet").names
    if has_geo:
        cols += ["places", "in_region", "year_inferred"]
    kept = pq.read_table(corpus / "passages.parquet", columns=cols)
    sources = kept.column("source").to_pylist()
    doc_ids = kept.column("doc_id").to_pylist()
    years = kept.column("year").to_pylist()
    specific = kept.column("specific_terms").to_pylist()
    pids = kept.column("passage_id").to_pylist()
    total = len(sources)

    _section(f"Corpus {version}: {total:,} kept passages (built {manifest['built_at'][:10]})")
    by_source = Counter(sources)
    generic_only = Counter(s for s, terms in zip(sources, specific) if not terms)
    print(f"{'source':18s} {'passages':>10s} {'share':>7s} {'docs':>7s} {'general-words-only':>19s}")
    docs_per_source = defaultdict(set)
    for s, d in zip(sources, doc_ids):
        docs_per_source[s].add(d)
    for s, n in by_source.most_common():
        print(f"{s:18s} {n:>10,d} {_pct(n, total):>7s} {len(docs_per_source[s]):>7,d} "
              f"{generic_only[s]:>10,d} ({_pct(generic_only[s], n).strip()})")

    if has_geo:
        places = kept.column("places").to_pylist()
        region = kept.column("in_region").to_pylist()
        inferred = kept.column("year_inferred").to_pylist()
        _section("Where kept passages are about (stages/geo.py)")
        print(f"{'source':18s} {'in region':>16s} {'arizona':>9s} {'southwest':>10s} {'other':>8s} {'none':>8s}"
              f" {'year inferred':>14s}")
        for s in by_source:
            idx = [i for i, src in enumerate(sources) if src == s]
            n = len(idx)
            pl = Counter(places[i] for i in idx)
            reg = sum(region[i] for i in idx)
            inf = sum(inferred[i] for i in idx)
            print(f"{s:18s} {reg:>9,d} {_pct(reg, n)} " + " ".join(
                f"{_pct(pl[k], n):>{w}s}" for k, w in (("arizona", 9), ("southwest", 10), ("other", 8), ("none", 8)))
                + f" {_pct(inf, n):>14s}")
        reg_total = sum(region)
        print(f"{'TOTAL':18s} {reg_total:>9,d} {_pct(reg_total, total)}")

        out_docs = Counter(d for d, r in zip(doc_ids, region) if not r)
        labels_out = _group_labels(corpus)
        print(f"\nDocuments with the most out-of-region passages:")
        for d, c in out_docs.most_common(top):
            src = d.split(":", 1)[0]
            print(f"  {c:>8,d}  {src:16s} {labels_out.get(d, d)}")

    _section("Kept passages by decade")
    decades = sorted({(y // 10) * 10 for y in years if y})
    print(f"{'source':18s}" + "".join(f"{d:>8d}" for d in decades) + f"{'none':>8s}")
    for s in by_source:
        row = Counter((y // 10) * 10 if y else None for src, y in zip(sources, years) if src == s)
        print(f"{s:18s}" + "".join(f"{row.get(d, 0):>8,d}" for d in decades) + f"{row.get(None, 0):>8,d}")

    _section(f"Concentration: largest {top} projects/documents per source")
    labels = _group_labels(corpus)
    for s, n in by_source.most_common():
        groups = Counter(labels.get(d, d) for src, d in zip(sources, doc_ids) if src == s)
        top_n = groups.most_common(top)
        share = sum(c for _, c in top_n)
        unit = "projects" if s == "nepatec" else "documents"
        print(f"\n{s}: {len(groups):,} {unit}; the largest {len(top_n)} hold {_pct(share, n).strip()} of its passages")
        for label, c in top_n:
            print(f"  {c:>8,d} {_pct(c, n)}  {label}")

    _section(f"Top {top} seed terms per source (scheme + Southwest terms)")
    for s in by_source:
        terms = Counter(t for src, ts in zip(sources, specific) if src == s for t in ts)
        print(f"{s:18s} " + ", ".join(f"{t} ({c:,})" for t, c in terms.most_common(top)))

    _section("Filter outcomes (from manifest)")
    for s, c in manifest["counts"].items():
        tot = c.get("passages_total", 0)
        parts = [f"kept {_pct(c.get('passages_kept', 0), tot).strip()}"]
        for reason in ("no_land_terms", "low_quality", "table", "short", "not_english"):
            parts.append(f"{reason} {_pct(c.get(f'passages_rejected_{reason}', 0), tot).strip()}")
        print(f"{s:18s} " + ", ".join(parts))

    _section("Repairs during cleaning (from manifest)")
    for s, c in manifest["counts"].items():
        print(f"{s:18s} years inferred {c.get('year_inferred', 0):,} docs, "
              f"letter-spaced lines fixed {c.get('letter_spaced_lines_fixed', 0):,}, "
              f"left unfixed {c.get('letter_spaced_lines_unfixable', 0):,}")

    if samples:
        _section("Samples: read these to judge the filter")
        go_ids = [p for p, ts in zip(pids, specific) if not ts]
        _print_samples(corpus / "passages.parquet", rng.sample(go_ids, min(samples, len(go_ids))),
                       "KEPT on general words only (most likely false positives)")
        ok_ids = [p for p, ts in zip(pids, specific) if ts]
        _print_samples(corpus / "passages.parquet", rng.sample(ok_ids, min(samples, len(ok_ids))),
                       "KEPT with scheme/Southwest terms")
        if has_geo:
            out_ids = [p for p, r in zip(pids, region) if not r]
            _print_samples(corpus / "passages.parquet", rng.sample(out_ids, min(samples, len(out_ids))),
                           "KEPT but out of region (check the place rule)")
        rejected_path = corpus / "passages_rejected_sample.parquet"
        rej = pq.read_table(rejected_path, columns=["passage_id", "reject_reasons"]).to_pylist()
        for reason in ("no_land_terms", "low_quality", "table", "short"):
            ids = [r["passage_id"] for r in rej if reason in r["reject_reasons"]]
            _print_samples(rejected_path, rng.sample(ids, min(samples, len(ids))),
                           f"REJECTED: {reason} (most likely false negatives for no_land_terms)")


# Kept for callers that want the numbers without printing (e.g. notebooks).
def kept_share_by_source(version: str) -> dict[str, float]:
    table = pq.read_table(data_dir() / "corpus" / version / "passages.parquet", columns=["source"])
    counts = pc.value_counts(table.column("source")).to_pylist()
    total = table.num_rows
    return {c["values"]: c["counts"] / total for c in counts}
