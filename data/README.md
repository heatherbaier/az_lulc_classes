# data/

Not tracked in git (see `.gitignore`). Layout:

- `raw/<source>/<run_id>.parquet`: connector output, one file per fetch run
- `raw/<source>/<run_id>.manifest.json`: parameters, counts and timestamps for that run
- `corpus/<version>/`: output of the shared stages (documents, passages, manifest)

Set `AZCORPUS_DATA`, or pass `--data-dir` to any command, to keep data somewhere else
(e.g. ASU research storage). The default `data/` is relative to the directory you run from.
