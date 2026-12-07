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

API keys and logins go in environment variables or your own config, never in the repo.

## Sources

| Connector | What | Access needed | Tested live |
|---|---|---|---|
| `openalex` | Research abstracts | none (`OPENALEX_API_KEY` optional) | yes |
| `chronam` | Historical newspaper pages (LoC) | none | yes |
| `federal_register` | Federal rules and notices, 1994+ | none | yes (abstracts; see below) |
| `nepatec` | Federal NEPA documents (PNNL NEPATEC 2.0) | Hugging Face login + accept dataset terms | no (gated) |
| `legiscan` | Arizona bills, 2010+ | `LEGISCAN_API_KEY` (free) | no (needs key) |

Notes:
- **Federal Register** full text redirects to a bot check from cloud IPs; from ASU's
  network it should load. If blocked, abstracts are kept (`extra.text_is_abstract`).
- **NEPATEC** scans ~20 GB of JSONL, so run it on the HPC. The download cache goes to
  `$AZCORPUS_DATA/cache/huggingface` unless `HF_HOME` is set. One-time setup:
  accept the terms at https://huggingface.co/datasets/PNNL/NEPATEC2.0, then
  `huggingface-cli login`.
- **LegiScan** spends 1 query per session plus 1 per bill whose full text is fetched
  (free tier: 30,000/month). The run log reports queries used.

## Usage

```bash
azcorpus list                                    # available connectors
azcorpus fetch openalex -q '"Maricopa County" AND "land use"' --max 50
azcorpus fetch chronam -q irrigation -p start_year=1910 -p end_year=1912 --max 5
azcorpus fetch federal_register -q '"Arizona" (groundwater | fallowing)' -p agencies=reclamation-bureau --max 20
azcorpus fetch nepatec -q arizona -p processes=EA -p agencies=BLM --max 20
azcorpus fetch legiscan -q 'groundwater|land use' -p from_year=2023 --max 20
azcorpus fetch openalex --config sources/queries.yaml
azcorpus status                                  # summary of fetch runs
pytest
```

`-p key=value` sets a source-specific option; comma-separated values become lists
(`-p processes=EA,EIS`). Each fetch writes `data/raw/<source>/<run_id>.parquet` plus a
`.manifest.json` recording the parameters, counts and whether the run completed.

## Adding a connector

1. Create `src/azcorpus/connectors/<name>.py` with a `Connector` subclass that sets
   `name`, `source_type` and `min_interval`, and implements
   `fetch(query, max_results=None, **params) -> Iterator[Document]`.
2. Use `self.get_json()` / `self.get()` for requests: they handle rate limiting and retries.
3. Set `license` and `releasable` on every document. If unsure, use `releasable=False`.
4. If the source gives PDFs rather than text, download them under
   `data/raw/<name>/files/` and set `file_path`; the extract stage handles the rest.
5. Register the class in `connectors/__init__.py`, add a recorded response to
   `tests/fixtures/` and a test under `tests/`.
