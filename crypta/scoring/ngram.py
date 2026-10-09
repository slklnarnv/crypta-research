"""Character n-gram language model and compiled fitness functions.

Fitness kinds (the ``kind`` argument of the kernels):

====  ===========  =====================================================
kind  name         value
====  ===========  =====================================================
0     IoC          index of coincidence (English ~0.066, uniform ~0.038)
1     unigram      mean log10 P(c)
2     bigram       mean log10 P(c2 | c1)
3     trigram      mean log10 P(c3 | c1 c2)
4     quadgram     mean log10 P(c4 | c1 c2 c3)
====  ===========  =====================================================

IoC is invariant to any relabelling of the output letters, which is why it is
the classic fitness for rotor screening with an unknown plugboard; n-gram
scores are sharper once part of the plugboard is right.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from .corpus import load_split

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
NGRAM_PATH = MODELS_DIR / "ngrams.npz"

IOC, UNI, BI, TRI, QUAD = 0, 1, 2, 3, 4
KIND_NAMES = ("ioc", "unigram", "bigram", "trigram", "quadgram")


@njit(cache=True, nogil=True)
def score_ints(text, kind, tabs):
    """Fitness of int-encoded ``text`` under ``kind``; ``tabs`` = (uni, bi, tri, quad)."""
    n = text.shape[0]
    if kind == IOC:
        counts = np.zeros(26, dtype=np.int64)
        for i in range(n):
            counts[text[i]] += 1
        s = 0
        for c in range(26):
            s += counts[c] * (counts[c] - 1)
        return s / (n * (n - 1.0))
    acc = 0.0
    if kind == UNI:
        t = tabs[0]
        for i in range(n):
            acc += t[text[i]]
        return acc / n
    if kind == BI:
        t = tabs[1]
        for i in range(n - 1):
            acc += t[text[i] * 26 + text[i + 1]]
        return acc / (n - 1)
    if kind == TRI:
        t = tabs[2]
        for i in range(n - 2):
            acc += t[(text[i] * 26 + text[i + 1]) * 26 + text[i + 2]]
        return acc / (n - 2)
    t = tabs[3]
    for i in range(n - 3):
        acc += t[((text[i] * 26 + text[i + 1]) * 26 + text[i + 2]) * 26 + text[i + 3]]
    return acc / (n - 3)


def _conditional_logprobs(text: np.ndarray, order: int, k: float = 0.5) -> np.ndarray:
    """log10 P(last | previous order-1 letters), add-k smoothed, flattened."""
    idx = np.zeros(text.shape[0] - order + 1, dtype=np.int64)
    for j in range(order):
        idx = idx * 26 + text[j: text.shape[0] - order + 1 + j]
    counts = np.bincount(idx, minlength=26 ** order).astype(np.float64).reshape(-1, 26) + k
    probs = counts / counts.sum(axis=1, keepdims=True)
    return np.log10(probs).reshape(-1).astype(np.float32)


@dataclass
class NgramModel:
    tabs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    # Per-kind expected fitness of English text and of uniform random text.
    # Used to map raw fitness to a length-independent "Englishness" in [~0, ~1].
    eng_mean: np.ndarray
    rand_mean: np.ndarray

    def score(self, text: np.ndarray, kind: int = TRI) -> float:
        return float(score_ints(np.ascontiguousarray(text, dtype=np.int64), kind, self.tabs))

    def englishness(self, value: float, kind: int = TRI) -> float:
        return float((value - self.rand_mean[kind]) / (self.eng_mean[kind] - self.rand_mean[kind]))

    @classmethod
    def build(cls) -> "NgramModel":
        text = load_split("lm")
        tabs = tuple(_conditional_logprobs(text, o) for o in (1, 2, 3, 4))
        rng = np.random.default_rng(0)
        eng = np.zeros(5)
        rnd = np.zeros(5)
        windows = [text[s:s + 400] for s in rng.integers(0, text.shape[0] - 400, 400)]
        noise = [rng.integers(0, 26, 400) for _ in range(400)]
        for kind in range(5):
            eng[kind] = np.mean([score_ints(w, kind, tabs) for w in windows])
            rnd[kind] = np.mean([score_ints(w, kind, tabs) for w in noise])
        MODELS_DIR.mkdir(exist_ok=True)
        np.savez_compressed(NGRAM_PATH, uni=tabs[0], bi=tabs[1], tri=tabs[2], quad=tabs[3], eng=eng, rnd=rnd)
        return cls(tabs, eng, rnd)  # type: ignore[arg-type]

    @classmethod
    def load(cls) -> "NgramModel":
        if not NGRAM_PATH.exists():
            return cls.build()
        z = np.load(NGRAM_PATH)
        return cls((z["uni"], z["bi"], z["tri"], z["quad"]), z["eng"], z["rnd"])


_DEFAULT: NgramModel | None = None


def default_model() -> NgramModel:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = NgramModel.load()
    return _DEFAULT
