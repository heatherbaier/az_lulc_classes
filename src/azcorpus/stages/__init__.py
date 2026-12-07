"""Shared, source-agnostic stages that turn raw connector output into the corpus.

Order: extract -> dedup -> passages. Each stage reads and writes Parquet under
`<data_dir>/corpus/<version>/`. Not implemented yet; see each module's docstring.
"""
