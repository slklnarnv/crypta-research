"""Corpus acquisition and splits.

Text comes from Project Gutenberg (public domain). The splits are *disjoint by
book* so that no evaluation plaintext was ever seen by the language model:

* ``lm``    — trains the n-gram tables and the neural quality estimator
* ``train`` — plaintexts for controller training instances
* ``val``   — model selection for the learned controller
* ``test``  — final benchmark; deliberately military/historical prose, a
              domain shift from the mostly-fiction LM corpus
"""

from __future__ import annotations

import functools
import re
import urllib.request
from pathlib import Path

import numpy as np

from ..enigma.wiring import to_ints

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

SPLITS: dict[str, dict[int, str]] = {
    "lm": {
        1342: "Pride and Prejudice",
        2701: "Moby Dick",
        1661: "The Adventures of Sherlock Holmes",
        98: "A Tale of Two Cities",
        1400: "Great Expectations",
        345: "Dracula",
        84: "Frankenstein",
        1228: "On the Origin of Species",
        2600: "War and Peace",
        76: "Adventures of Huckleberry Finn",
    },
    "train": {35: "The Time Machine", 36: "The War of the Worlds", 174: "The Picture of Dorian Gray"},
    "val": {120: "Treasure Island"},
    "test": {132: "The Art of War", 4367: "Personal Memoirs of U. S. Grant"},
}

_URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"
_START = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.S)
_END = re.compile(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", re.S)


def _strip_boilerplate(raw: str) -> str:
    m = _START.search(raw)
    if m:
        raw = raw[m.end():]
    m = _END.search(raw)
    if m:
        raw = raw[: m.start()]
    return raw


def download(force: bool = False) -> None:
    """Fetch every book in :data:`SPLITS` into ``data/raw``."""
    raw_dir = DATA_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS.values():
        for book_id, title in split.items():
            path = raw_dir / f"pg{book_id}.txt"
            if path.exists() and not force:
                continue
            print(f"  downloading {book_id:>5}  {title}")
            req = urllib.request.Request(_URL.format(id=book_id), headers={"User-Agent": "crypta-research"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                path.write_bytes(resp.read())


@functools.lru_cache(maxsize=None)
def load_split(split: str) -> np.ndarray:
    """Concatenated letters (int64, A=0) of all books in ``split``; read-only, cached per process."""
    cache = DATA_DIR / f"{split}.npy"
    if cache.exists():
        arr = np.load(cache)
        arr.flags.writeable = False  # shared across callers: guard against in-place edits
        return arr
    download()
    parts = []
    for book_id in SPLITS[split]:
        raw = (DATA_DIR / "raw" / f"pg{book_id}.txt").read_text(encoding="utf-8", errors="ignore")
        parts.append(to_ints(_strip_boilerplate(raw)))
    arr = np.concatenate(parts)
    np.save(cache, arr)
    arr.flags.writeable = False
    return arr


def sample_plaintext(split: str, length: int, rng: np.random.Generator) -> np.ndarray:
    """A random contiguous ``length``-letter window from ``split``."""
    text = load_split(split)
    start = int(rng.integers(0, text.shape[0] - length))
    return text[start:start + length].copy()
