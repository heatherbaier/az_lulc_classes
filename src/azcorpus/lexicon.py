"""Seed lexicon loading and matching (sources/seed_lexicon.yaml).

Matching works on word tokens: each term is a tuple of lower-case words, looked up
in a dict at every token position (longest term first), so cost grows with
passage length, not with the size of the lexicon. Hyphens and spaces are
equivalent ("land-use" = "land use"), and the last word may carry an -s, -es,
-ed or -ing ending.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "sources" / "seed_lexicon.yaml"


@dataclass(frozen=True)
class Term:
    text: str
    tier: str  # "scheme", "regional", "generic", or "ignore" (consumed, never counted)
    group: str  # scheme name (nlcd, anderson...), regional category, or "generic"
    label: str  # class name for scheme terms, else the term itself
    weak: bool = False  # listed under `ambiguous`: keeps its class, counts as generic


@dataclass
class Match:
    terms: list[Term] = field(default_factory=list)

    @property
    def specific(self) -> set[str]:
        return {t.text for t in self.terms if t.tier != "generic" and not t.weak}

    @property
    def generic(self) -> set[str]:
        """General land words, plus ambiguous class words ("stream", "park")."""
        return {t.text for t in self.terms if t.tier == "generic" or t.weak}

    @property
    def has_core_generic(self) -> bool:
        return any(t.tier == "generic" and not t.weak for t in self.terms)

    @property
    def groups(self) -> set[str]:
        return {t.group for t in self.terms if t.tier != "generic"}


_TOKEN = re.compile(r"[a-z0-9]+")
_SUFFIXES = ("ing", "es", "ed", "s")


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _bases(word: str) -> list[str]:
    """The word itself plus the forms left after removing one inflectional ending."""
    out = [word]
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 2:
            out.append(word[: -len(suffix)])
    return out


class Lexicon:
    def __init__(self, config: dict[str, Any], source: str | None = None) -> None:
        self.config = config
        self.source = source
        self.filter = {"min_generic": 2, "min_words": 25, "min_quality": 0.75, "max_numeric": 1.0, **(config.get("filter") or {})}
        self.terms = self._collect(config)
        self._index: dict[tuple[str, ...], int] = {}
        for i, term in enumerate(self.terms):
            key = tuple(tokens(term.text))
            if key:
                self._index.setdefault(key, i)
        self._max_len = max((len(k) for k in self._index), default=1)

    @classmethod
    def load(cls, path: str | Path | None = None) -> Lexicon:
        path = Path(path or DEFAULT_PATH)
        return cls(yaml.safe_load(path.read_text()), source=str(path))

    @staticmethod
    def _collect(config: dict[str, Any]) -> list[Term]:
        seen: dict[str, Term] = {}

        def add(text: str, tier: str, group: str, label: str) -> None:
            key = text.strip().lower()
            # A term listed in several places keeps its most specific tier.
            if key and (key not in seen or seen[key].tier == "generic"):
                seen[key] = Term(key, tier, group, label)

        for scheme, spec in (config.get("schemes") or {}).items():
            for label, terms in (spec.get("classes") or {}).items():
                for t in terms or [label]:
                    add(t, "scheme", scheme, label)
        for category, terms in (config.get("regional") or {}).items():
            for t in terms or []:
                add(t, "regional", category, t)
        for t in config.get("generic") or []:
            add(t, "generic", "generic", t)
        # Class words with common non-land senses ("waste stream", "wash your hands",
        # "Lake Havasu City"): still recorded with their class, but on their own they
        # count like generic words, so a passage needs other land words to pass.
        for t in config.get("ambiguous") or []:
            key = t.strip().lower()
            if key in seen:
                old = seen[key]
                seen[key] = Term(old.text, old.tier, old.group, old.label, weak=True)
        # Phrases that contain land words but aren't about land ("Forest Service").
        # They override any tier, and as longer matches they win over their parts.
        for t in config.get("ignore") or []:
            key = t.strip().lower()
            if key:
                seen[key] = Term(key, "ignore", "ignore", t)
        return list(seen.values())

    @property
    def digest(self) -> str:
        """Short hash of the lexicon, recorded in build manifests."""
        blob = yaml.safe_dump(self.config, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]

    def match(self, text: str) -> Match:
        words = tokens(text)
        found: dict[int, Term] = {}
        i = 0
        while i < len(words):
            step = 1
            # Longest term first, so "land use" wins over "land".
            for n in range(min(self._max_len, len(words) - i), 0, -1):
                head = tuple(words[i : i + n - 1])
                idx = next(
                    (self._index[k] for b in _bases(words[i + n - 1]) if (k := (*head, b)) in self._index),
                    None,
                )
                if idx is not None:
                    if self.terms[idx].tier != "ignore":
                        found[idx] = self.terms[idx]
                    step = n
                    break
            i += step
        return Match(list(found.values()))

    def is_relevant(self, match: Match) -> bool:
        """One specific term, or `min_generic` general words of which at least one is
        not an ambiguous class word (two ambiguous words alone do not pass)."""
        if match.specific:
            return True
        return len(match.generic) >= self.filter["min_generic"] and match.has_core_generic
