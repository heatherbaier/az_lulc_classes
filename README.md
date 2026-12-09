# az_lulc_classes

A text-derived land use / land cover class scheme for the Southwest. See
[`methods.md`](methods.md) for the research design and
[`docs/part_a_sources.md`](docs/part_a_sources.md) for the source survey.

## Repository layout

```
src/azcorpus/          Part A corpus pipeline (installable package, no analysis code)
  schema.py            Document: the one record type every connector produces
  connectors/          one module per source; fetch only, no shared processing
  stages/              shared stages: clean -> extract -> dedup -> passages
  lexicon.py           seed-term matching for the passage filter
  build.py             `azcorpus build`: raw data -> versioned corpus
  store.py             Parquet output + per-run manifests
  cli.py               `azcorpus` command
sources/               query configs and the seed lexicon (YAML)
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
| `openalex` | Research abstracts | none; free `OPENALEX_API_KEY` needed past 10,000 results per query | yes |
| `chronam` | Historical newspaper pages (LoC) | none | yes |
| `federal_register` | Federal rules and notices, 1994+ | none | yes (abstracts; see below) |
| `nepatec` | Federal NEPA documents (PNNL NEPATEC 2.0) | Hugging Face login + accept dataset terms | yes (on Sol) |
| `legiscan` | Arizona bills, 2010+ | `LEGISCAN_API_KEY` (free) | no (needs key) |
| `cronkite_news` | Cronkite News (ASU / Arizona PBS), 2015+, ~16k articles | none | yes |
| `az_luminaria` | Arizona Luminaria (Tucson), 2022+, ~2k articles | none | yes |
| `az_mirror` | Arizona Mirror, 2018+ | none, but a bot check blocks cloud IPs; try from ASU | blocked from cloud |

News text is not releasable (republishing terms cover news outlets, not datasets):
a public release lists URLs and passage ids. Spanish passages (Luminaria's Spanish
editions) are rejected as `not_english` until there is a Spanish lexicon.

Notes:
- **Federal Register** full text redirects to a bot check from cloud IPs; from ASU's
  network it should load. If blocked, abstracts are kept (`extra.text_is_abstract`).
- **NEPATEC** scans ~20 GB of JSONL, so run it on the HPC. The download cache goes to
  `$AZCORPUS_DATA/cache/huggingface` unless `HF_HOME` is set. One-time setup:
  accept the terms at https://huggingface.co/datasets/PNNL/NEPATEC2.0, then
  `hf auth login`.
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

## Building the corpus

```bash
azcorpus build v0.1                          # all fetched sources
azcorpus build v0.2 --sources openalex,nepatec --overwrite
```

Writes `data/corpus/<version>/`:

| File | Contents |
|---|---|
| `documents.parquet` | one canonical copy per duplicate cluster, with cleaned text and `cluster_size` |
| `duplicates.parquet` | every other copy, pointing to its canonical `doc_id` (keeps repetition countable) |
| `passages.parquet` | land-relevant passages (~200 words) with matched seed terms, page numbers, and place tags (`places`, `doc_region_share`, `in_region`) |
| `passages_rejected_sample.parquet` | 2% sample of rejected passages with reasons, for checking the filter |
| `manifest.json` | counts per source and stage, parameters, lexicon hash, git commit |

Stages: strip source boilerplate, extract text from PDFs (needs the optional
`extract` extra), remove exact and near duplicates across all sources (MinHash,
Jaccard ≥ 0.85), split into passages, keep passages that are long enough, read as
text (OCR quality score), are not data tables (share of numeric tokens), and match
the seed lexicon. Documents without a date (NEPATEC) get a year from the most
frequent "Month YYYY" in their page headers (`year_inferred`). Each passage is
tagged with the places it names (`stages/geo.py`); `in_region` marks passages about
Arizona or the Southwest, for Part B to filter on. Nothing is dropped for place. Speed is roughly 12 minutes
per million passages.

To check a build:

```bash
azcorpus inspect v0.1 > inspect_v0.1.txt     # --seed N for other samples
```

It reports each source's share of kept passages, the largest projects or documents
per source, how many passages got in on general words alone, counts by decade, top
seed terms, and random samples of kept and rejected passages to read.

**Seed lexicon** (`sources/seed_lexicon.yaml`): class names from NLCD, Anderson,
Chesapeake, MAG and CAP LTER, Southwest-specific terms, and broad land vocabulary.
It only decides which passages are about land; it does not limit the classes the
project can produce. A passage passes with one scheme/Southwest term or two general
land words, so land concepts nobody listed still get in, and the rejected sample
shows what is dropped. The Chesapeake, MAG and CAP LTER lists were drafted from
memory and must be checked against official documentation. Tune the filter there
(`min_generic`, `min_words`, `min_quality`) and add terms freely.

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
