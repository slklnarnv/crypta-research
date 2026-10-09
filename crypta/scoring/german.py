"""German language tables for attacking Kriegsmarine traffic.

Same machinery as ngram.py, fed with German public-domain texts (Project
Gutenberg). IoC needs no tables (language-invariant); the trigram table
scores candidate decryptions for the plugboard hill climb. Umlauts are
transliterated (ae/oe/ue/ss) before encoding, mirroring German naval
typing practice.
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

import numpy as np

from .ngram import _conditional_logprobs, score_ints

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DE_DIR = DATA_DIR / "de"

BOOKS_DE = {
    2229: "Goethe - Faust I",
    7205: "Nietzsche - Also sprach Zarathustra",
    52074: "Kafka - Die Verwandlung",
    24036: "Goethe - Die Leiden des jungen Werthers",
}

_URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"
_HEAD = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.S)
_TAIL = re.compile(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", re.S)

_REPL = {"\u00e4": "ae", "\u00f6": "oe", "\u00fc": "ue",
         "\u00c4": "ae", "\u00d6": "oe", "\u00dc": "ue", "\u00df": "ss"}


def _to_ints(text):
    for k, v in _REPL.items():
        text = text.replace(k, v)
    return np.array([ord(ch) - 65 for ch in text.upper() if "A" <= ch <= "Z"], dtype=np.int64)


def german_text():
    cache = DE_DIR / "corpus.npy"
    if cache.exists():
        arr = np.load(cache)
        arr.flags.writeable = False
        return arr
    DE_DIR.mkdir(parents=True, exist_ok=True)
    parts = []
    for book_id, title in BOOKS_DE.items():
        path = DE_DIR / f"pg{book_id}.txt"
        if not path.exists():
            try:
                req = urllib.request.Request(_URL.format(id=book_id),
                                             headers={"User-Agent": "crypta-research"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    path.write_bytes(resp.read())
            except Exception as e:
                print(f"  skipping {book_id} ({title}): {e}")
                continue
        raw = path.read_text(encoding="utf-8", errors="ignore")
        m = _HEAD.search(raw)
        if m:
            raw = raw[m.end():]
        m = _TAIL.search(raw)
        if m:
            raw = raw[: m.start()]
        letters = _to_ints(raw)
        if letters.shape[0] < 100_000:
            print(f"  skipping {book_id} ({title}): too short after cleaning")
            continue
        parts.append(letters)
        print(f"  {book_id} {title}: {letters.shape[0]:,} letters")
    if len(parts) < 2:
        raise RuntimeError("not enough German books downloaded")
    arr = np.concatenate(parts)
    arr.flags.writeable = False
    np.save(cache, arr)
    return arr


def build_german_tables():
    """(tabs, german mean scores, random mean scores) for kinds 0..4."""
    text = german_text()
    uni = _conditional_logprobs(text, 1)
    bi = _conditional_logprobs(text, 2)
    tri = _conditional_logprobs(text, 3)
    quad = _conditional_logprobs(text, 4)
    tabs = (uni, bi, tri, quad)
    rng = np.random.default_rng(0)
    eng = np.zeros(5)
    rnd = np.zeros(5)
    windows = [text[s:s + 200] for s in rng.integers(0, text.shape[0] - 200, 200)]
    noise = [rng.integers(0, 26, 200) for _ in range(200)]
    for kind in range(5):
        eng[kind] = np.mean([score_ints(w, kind, tabs) for w in windows])
        rnd[kind] = np.mean([score_ints(w, kind, tabs) for w in noise])
    np.savez(DE_DIR / "ngrams_de.npz", uni=uni, bi=bi, tri=tri, quad=quad, eng=eng, rnd=rnd)
    return tabs, eng, rnd
