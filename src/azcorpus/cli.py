"""Command line: `azcorpus list`, `fetch`, `status`, `build`, `inspect`, `mine`.

Examples:
    azcorpus fetch openalex --query "groundwater fallowing Arizona" --max 50
    azcorpus fetch chronam --query irrigation --param start_year=1900 --param end_year=1920
    azcorpus fetch openalex --config sources/queries.yaml
    azcorpus build v0.1
    azcorpus inspect v0.1 > inspect_v0.1.txt
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import yaml

from azcorpus.connectors import REGISTRY, get_connector
from azcorpus.store import RunWriter, data_dir, make_run_id


def _parse_value(value: str) -> Any:
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    return value


def _parse_params(pairs: list[str]) -> dict[str, Any]:
    params = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"--param expects key=value, got '{pair}'")
        params[key] = _parse_value(value)
    return params


def load_jobs(config: Path, source: str) -> list[dict[str, Any]]:
    """Read query jobs for one source from a YAML config (see sources/queries.yaml)."""
    cfg = yaml.safe_load(config.read_text()) or {}
    section = cfg.get(source) or {}
    defaults = section.get("defaults", {})
    jobs = []
    for entry in section.get("queries", []):
        job = {**defaults, **(entry if isinstance(entry, dict) else {"query": entry})}
        jobs.append(job)
    if not jobs:
        raise SystemExit(f"No queries for '{source}' in {config}")
    return jobs


def cmd_fetch(args: argparse.Namespace) -> None:
    connector_cls = get_connector(args.source)
    if args.config:
        jobs = load_jobs(Path(args.config), args.source)
        label = Path(args.config).stem
    elif args.query:
        jobs = [{"query": args.query, **_parse_params(args.param)}]
        label = args.query
    else:
        raise SystemExit("Give --query or --config")

    if args.max is not None:
        for job in jobs:
            job["max_results"] = args.max

    connector = connector_cls()
    run_id = make_run_id(label)
    with RunWriter(args.source, run_id, params={"jobs": jobs}) as writer:
        for job in jobs:
            job = dict(job)
            query = job.pop("query")
            logging.info("%s: %r %s", args.source, query, job or "")
            before, dups_before = writer.n_accepted, writer.n_duplicates
            writer.write(connector.fetch(query, **job))
            new = writer.n_accepted - before
            logging.info("  -> %d new documents, %d already found by earlier queries", new, writer.n_duplicates - dups_before)
    print(f"Wrote {writer.n_written} documents ({writer.n_duplicates} duplicates skipped)")
    print(f"  {writer.path}")


def cmd_list(_: argparse.Namespace) -> None:
    for name, cls in sorted(REGISTRY.items()):
        doc = (cls.__dict__.get("__doc__") or sys.modules[cls.__module__].__doc__ or "").strip()
        summary = doc.splitlines()[0] if doc else ""
        print(f"{name:18s} {cls.source_type.value:12s} {summary}")


def cmd_status(_: argparse.Namespace) -> None:
    root = data_dir() / "raw"
    manifests = sorted(root.glob("*/*.manifest.json"))
    if not manifests:
        print(f"No runs under {root}")
        return
    for path in manifests:
        m = json.loads(path.read_text())
        print(f"{m['source']:12s} {m['run_id']:50s} {m['status']:9s} {m['n_documents']:>7d} docs")


def cmd_build(args: argparse.Namespace) -> None:
    from azcorpus.build import build

    sources = [s.strip() for s in args.sources.split(",")] if args.sources else None
    m = build(
        args.version,
        sources=sources,
        overwrite=args.overwrite,
        lexicon_path=args.lexicon,
        dedup_threshold=args.dedup_threshold,
        reject_sample_rate=args.reject_sample,
    )
    print_build_summary(m)
    print(f"\nWrote {data_dir() / 'corpus' / args.version}")


def print_build_summary(m: dict) -> None:
    cols = [
        ("documents_raw_unique", "docs"),
        ("duplicates", "dups"),
        ("documents_canonical", "kept docs"),
        ("passages_total", "passages"),
        ("passages_kept", "kept"),
        ("passages_rejected_no_land_terms", "no land"),
        ("passages_rejected_low_quality", "bad OCR"),
        ("passages_rejected_short", "short"),
    ]
    print(f"{'source':18s}" + "".join(f"{label:>11s}" for _, label in cols))
    for src, c in [*m["counts"].items(), ("TOTAL", m["totals"])]:
        print(f"{src:18s}" + "".join(f"{c.get(key, 0):>11,d}" for key, _ in cols))
    needs = m["totals"].get("needs_extraction", 0)
    if needs:
        print(f"\n{needs} documents have only a PDF and were skipped: install the extract extra (docling).")
    top = ", ".join(f"{t} ({n})" for t, n in m["top_specific_terms"][:15])
    print(f"\nMost frequent seed terms in kept passages: {top}")


def cmd_inspect(args: argparse.Namespace) -> None:
    from azcorpus.diagnostics import inspect

    inspect(args.version, samples=args.samples, top=args.top, seed=args.seed)


def cmd_mine(args: argparse.Namespace) -> None:
    from azcorpus.mine import load_config

    config = load_config(args.config)
    step = args.step
    if step == "workset":
        from azcorpus.mine.workset import make_workset

        info = make_workset(args.target, args.name, config, overwrite=args.overwrite)
        name = args.name or args.target
        print(f"Workset {name}: {info['passages']:,} passages")
        for source, c in info["counts"].items():
            print(f"  {source:18s} corpus {c.get('passages_corpus', 0):>9,d}  in scope {c.get('passages_in_scope', 0):>9,d}"
                  f"  workset {c.get('passages_workset', 0):>9,d}  groups {c.get('groups', 0):>6,d}")
        return
    if step == "inventory":
        from azcorpus.mine.inventory import inventory, show

        info = inventory(args.target, min_passages=args.min_passages)
        print(f"{info['terms']:,} terms ({info['terms_in_seed_lexicon']:,} in the seed lexicon) from {info['methods']}\n")
        show(args.target, top=args.top)
        return
    from azcorpus.mine import terms

    func = {"nouns": terms.nouns, "background": terms.background, "phrases": terms.phrases, "embed": terms.embed,
            "keyphrases": terms.keyphrases, "gliner": terms.gliner}[step]
    info = func(args.target, config, limit=args.limit)
    print(json.dumps({k: v for k, v in info.items() if k != "settings"}, indent=2, default=str))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="azcorpus", description=__doc__.splitlines()[0])
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    # Shared by every subcommand, so it can go after the subcommand name.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--data-dir",
        help="Where raw data and corpora live (default: $AZCORPUS_DATA, else ./data)",
    )

    p_fetch = sub.add_parser("fetch", parents=[common], help="Fetch documents from one source into data/raw/")
    p_fetch.add_argument("source", help="Connector name (see `azcorpus list`)")
    p_fetch.add_argument("--query", "-q")
    p_fetch.add_argument("--config", "-c", help="YAML file with a section per source")
    p_fetch.add_argument("--max", type=int, help="Max documents per query")
    p_fetch.add_argument("--param", "-p", action="append", default=[], help="key=value filter")
    p_fetch.set_defaults(func=cmd_fetch)

    sub.add_parser("list", parents=[common], help="List available connectors").set_defaults(func=cmd_list)
    sub.add_parser("status", parents=[common], help="Summarize fetch runs").set_defaults(func=cmd_status)

    p_build = sub.add_parser("build", parents=[common], help="Clean, dedup and split raw data into a versioned corpus")
    p_build.add_argument("version", help="e.g. v0.1; output goes to data/corpus/<version>/")
    p_build.add_argument("--sources", help="Comma-separated connector names (default: all)")
    p_build.add_argument("--overwrite", action="store_true", help="Replace an existing version")
    p_build.add_argument("--lexicon", help="Seed lexicon YAML (default: sources/seed_lexicon.yaml)")
    p_build.add_argument("--dedup-threshold", type=float, default=0.85, help="Jaccard similarity for near duplicates")
    p_build.add_argument("--reject-sample", type=float, default=0.02, help="Share of rejected passages kept for audit")
    p_build.set_defaults(func=cmd_build)

    p_inspect = sub.add_parser("inspect", parents=[common], help="Report on a built corpus, with passage samples")
    p_inspect.add_argument("version")
    p_inspect.add_argument("--samples", type=int, default=5, help="Passages to print per category (0 for none)")
    p_inspect.add_argument("--top", type=int, default=12, help="Rows in the top-N tables")
    p_inspect.add_argument("--seed", type=int, default=0, help="Change to see different samples")
    p_inspect.set_defaults(func=cmd_inspect)

    p_mine = sub.add_parser(
        "mine", parents=[common],
        help="Part B: workset, term extraction, embeddings, inventory (needs environment-mine.yml)",
    )
    p_mine.add_argument(
        "step", choices=["workset", "nouns", "background", "phrases", "embed", "keyphrases", "gliner", "inventory"],
        help="workset takes a corpus version; every other step takes a workset name",
    )
    p_mine.add_argument("target", help="Corpus version (workset step) or workset name (other steps)")
    p_mine.add_argument("--name", help="Workset name (workset step; default: the corpus version)")
    p_mine.add_argument("--config", help="Settings file (default: sources/mining.yaml)")
    p_mine.add_argument("--limit", type=int, help="Only the first N passages (for a quick test)")
    p_mine.add_argument("--overwrite", action="store_true")
    p_mine.add_argument("--min-passages", type=int, default=5, help="inventory: drop rarer terms")
    p_mine.add_argument("--top", type=int, default=40, help="inventory: rows to print per list")
    p_mine.set_defaults(func=cmd_mine)

    args = parser.parse_args(argv)
    if getattr(args, "data_dir", None):
        os.environ["AZCORPUS_DATA"] = str(Path(args.data_dir).expanduser().resolve())
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args.func(args)


if __name__ == "__main__":
    main()
