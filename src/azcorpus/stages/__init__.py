"""Shared, source-agnostic stages that turn raw connector output into the corpus.

Order (run by `azcorpus build`, see azcorpus.build): clean -> extract -> dedup ->
passages. Each stage works on plain document dicts; azcorpus.build handles I/O.
"""
