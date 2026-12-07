# az_lulc_classes

A text-derived land use / land cover class scheme for the Southwest. See
[`methods.md`](methods.md) for the research design and
[`docs/part_a_sources.md`](docs/part_a_sources.md) for the source survey.

## Repository layout

```
src/azcorpus/          Part A corpus pipeline (installable package, no analysis code)
  schema.py            Document: the one record type every connector produces
  connectors/          one module per source; fetch only, no shared processing
  stages/              shared stages: extract -> dedup -> passages (not implemented yet)
  store.py             Parquet output + per-run manifests
  cli.py               `azcorpus` command
sources/               query configs and curated source lists (YAML)
tests/                 offline tests with recorded fixtures
data/                  not in git; set AZCORPUS_DATA to store elsewhere
docs/                  notes and source survey
```

Analysis code for Parts B–E should import from `azcorpus` and never the other way
round, so the pipeline can be split into its own repo later if needed.

## Setup

```bash
uv venv && uv pip install -e ".[dev]"
```

Or with conda (e.g. on the HPC), from the repo root:

```bash
conda env create -f environment.yml && conda activate azcorpus
```

Optional API keys go in environment variables (e.g. `OPENALEX_API_KEY`); never commit them.

## Usage

```bash
azcorpus list                                    # available connectors
azcorpus fetch openalex -q '"Maricopa County" AND "land use"' --max 50
azcorpus fetch chronam -q irrigation -p start_year=1910 -p end_year=1912 --max 5
azcorpus fetch openalex --config sources/queries.yaml
azcorpus status                                  # summary of fetch runs
pytest
```

Each fetch writes `data/raw/<source>/<run_id>.parquet` plus a `.manifest.json`
recording the parameters, counts and whether the run completed.

## Adding a connector

1. Create `src/azcorpus/connectors/<name>.py` with a `Connector` subclass that sets
   `name`, `source_type` and `min_interval`, and implements
   `fetch(query, max_results=None, **params) -> Iterator[Document]`.
2. Use `self.get_json()` / `self.get()` for requests: they handle rate limiting and retries.
3. Set `license` and `releasable` on every document. If unsure, use `releasable=False`.
4. If the source gives PDFs rather than text, download them under
   `data/raw/<name>/files/` and set `file_path`; the extract stage handles the rest.
5. Register the class in `connectors/__init__.py`, add a recorded response to
   `tests/fixtures/` and a test in `tests/test_connectors.py`.
