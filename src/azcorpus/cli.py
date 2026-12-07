"""Command line: `azcorpus list`, `azcorpus fetch`, `azcorpus status`.

Examples:
    azcorpus fetch openalex --query "groundwater fallowing Arizona" --max 50
    azcorpus fetch chronam --query irrigation --param start_year=1900 --param end_year=1920
    azcorpus fetch openalex --config sources/queries.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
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
            writer.write(connector.fetch(query, **job))
    print(f"Wrote {writer.n_written} documents ({writer.n_duplicates} duplicates skipped)")
    print(f"  {writer.path}")


def cmd_list(_: argparse.Namespace) -> None:
    for name, cls in sorted(REGISTRY.items()):
        doc = (sys.modules[cls.__module__].__doc__ or "").strip()
        summary = doc.splitlines()[0] if doc else ""
        print(f"{name:12s} {cls.source_type.value:12s} {summary}")


def cmd_status(_: argparse.Namespace) -> None:
    root = data_dir() / "raw"
    manifests = sorted(root.glob("*/*.manifest.json"))
    if not manifests:
        print(f"No runs under {root}")
        return
    for path in manifests:
        m = json.loads(path.read_text())
        print(f"{m['source']:12s} {m['run_id']:50s} {m['status']:9s} {m['n_documents']:>7d} docs")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="azcorpus", description=__doc__.splitlines()[0])
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="Fetch documents from one source into data/raw/")
    p_fetch.add_argument("source", help="Connector name (see `azcorpus list`)")
    p_fetch.add_argument("--query", "-q")
    p_fetch.add_argument("--config", "-c", help="YAML file with a section per source")
    p_fetch.add_argument("--max", type=int, help="Max documents per query")
    p_fetch.add_argument("--param", "-p", action="append", default=[], help="key=value filter")
    p_fetch.set_defaults(func=cmd_fetch)

    sub.add_parser("list", help="List available connectors").set_defaults(func=cmd_list)
    sub.add_parser("status", help="Summarize fetch runs").set_defaults(func=cmd_status)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args.func(args)


if __name__ == "__main__":
    main()
