"""Part B: text mining for candidate land concepts (methods.md Part B).

Steps write into <data_dir>/mining/<workset>/, one file set per step:

  workset   which corpus passages Part B uses, with weights       workset.parquet
  nouns     spaCy noun chunks per passage                         terms_noun_chunks.parquet
  background  noun chunks of rejected (not-land) passages          terms_background.parquet
  phrases   gensim collocations (bigrams, trigrams)               phrases.parquet, terms_phrases.parquet
  embed     sentence-transformer passage embeddings (GPU)         embeddings.npy
  keyphrases  KeyBERT-style top noun chunks per passage (GPU)     terms_keyphrases.parquet
  gliner    zero-shot land-type entities (GPU)                    terms_gliner.parquet
  inventory all term files merged into one table with counts      term_inventory.parquet

Every step also writes <step>.manifest.json with its settings and counts.
Heavy libraries (spaCy, torch, gensim) are imported inside each step, so the
corpus tools work without them (see environment-mine.yml).
"""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

import yaml

from azcorpus.store import data_dir

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "sources" / "mining.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    return yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text())


def run_dir(workset: str) -> Path:
    return data_dir() / "mining" / workset


def write_manifest(workset: str, step: str, info: dict[str, Any]) -> Path:
    path = run_dir(workset) / f"{step}.manifest.json"
    info = {"step": step, "workset": workset, "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(), **info}
    path.write_text(json.dumps(info, indent=2, default=str))
    return path


def require(workset: str, name: str, step: str) -> Path:
    path = run_dir(workset) / name
    if not path.exists():
        raise SystemExit(f"{path} not found: run `azcorpus mine {step} ...` first")
    return path


_SPACE = re.compile(r"[\s\-‐–—_/]+")
_EDGE = re.compile(r"^[^\w]+|[^\w]+$")


# Words that end in -s but are singular (or have no singular): left as they are.
_INVARIANT = {
    "species", "series", "means", "news", "headquarters", "corps", "physics", "economics",
    "politics", "ethics", "logistics", "mathematics", "hydraulics", "aesthetics", "lens", "gas",
    "canvas", "atlas", "bias", "alias", "chaos", "cosmos", "biomass", "always", "perhaps",
    "whereas", "thus", "various", "previous", "numerous", "plus", "basis", "outskirts",
    "surroundings", "premises", "earnings", "proceeds", "savings", "riches", "remains",
}


def singular(word: str) -> str:
    """Light, rule-based singular for the last word of a term, applied the same way
    to every method so their terms merge: 'orchards' -> 'orchard', 'communities' ->
    'community'. Leaves -ss/-us/-is words alone ('grass', 'cactus', 'analysis'),
    and words like 'species' and 'series' (_INVARIANT)."""
    if len(word) <= 3 or word in _INVARIANT or word.endswith(("ss", "us", "is")):
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "sses")):
        return word[:-2]
    if word.endswith("s"):
        return word[:-1]
    return word


def normalize_term(text: str) -> str:
    """Lower-case, hyphens/underscores as spaces, trimmed punctuation, last word
    singular unless the term is a multi-word name with every word capitalized.
    Lower-case input (gensim phrases) is always singularized."""
    raw = [_EDGE.sub("", w) for w in _SPACE.split(text)]
    raw = [w for w in raw if w]
    if not raw:
        return ""
    words = [w.lower() for w in raw]
    is_name = len(raw) > 1 and all(w[0].isupper() for w in raw)  # "United States", "Superstition Mountains"
    if not is_name:
        words[-1] = singular(words[-1])
    return " ".join(words)
