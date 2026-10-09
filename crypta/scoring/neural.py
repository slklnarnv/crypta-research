"""Neural decryption-quality estimator (character CNN, PyTorch).

The search itself runs on n-gram scores: millions of evaluations need a score
that costs one table lookup per letter. The neural model answers a different
question, asked once per run: *what fraction of this decryption is correct?*
It regresses character accuracy from the decrypted text alone and backs the
``confidence`` reported by the CLI and API. ``evaluate`` compares it with the
trigram "englishness" heuristic as a predictor of true accuracy.

Training data are realistic partial decryptions. A plaintext window from the
``lm`` split is enciphered under a random key, then deciphered under a
corrupted copy of that key and labelled with the resulting accuracy:

* each true plugboard pair survives with probability ``q ~ U(0, 1)``; wrong
  pairs are added among the remaining letters (partially solved plugboards);
* with probability 0.2 the right ring and start position are shifted together,
  so the text is correct until the turnover point and garbage after it (what
  an unsolved ring setting looks like);
* with probability 0.1 the start position is replaced (an entirely wrong
  rotor setting).

Validation uses the disjoint ``val`` split.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
from torch import nn

from ..enigma.kernels import decrypt
from ..enigma.machine import I_PLUG, I_POS, I_RING
from .corpus import sample_plaintext
from .ngram import MODELS_DIR, TRI, default_model

SCORER_PATH = MODELS_DIR / "scorer.pt"
MIN_LEN, MAX_LEN = 30, 300
BATCH = 128


class CharCNN(nn.Module):
    def __init__(self, channels: int = 64):
        super().__init__()
        self.emb = nn.Embedding(26, 32)
        self.conv = nn.Sequential(
            nn.Conv1d(32, channels, 5, padding=2), nn.ReLU(),
            nn.Conv1d(channels, channels, 5, padding=4, dilation=2), nn.ReLU(),
            nn.Conv1d(channels, channels, 5, padding=8, dilation=4), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(2 * channels, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, L) int64
        h = self.conv(self.emb(x).transpose(1, 2))  # (B, C, L)
        pooled = torch.cat([h.mean(2), h.amax(2)], 1)
        return torch.sigmoid(self.head(pooled))[:, 0]


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------


def _random_full_key(rng: np.random.Generator) -> np.ndarray:
    from ..bench.instances import random_key

    return random_key(rng, int(rng.integers(5, 11))).to_array()


def _corrupt(key: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    c = key.copy()
    true = key[I_PLUG:]
    plug = np.arange(26, dtype=np.int64)
    q = rng.random()
    for a in range(26):
        b = int(true[a])
        if b > a and rng.random() < q:
            plug[a], plug[b] = b, a
    free = [a for a in range(26) if plug[a] == a]
    rng.shuffle(free)
    n_wrong = int(rng.integers(0, 1 + min(len(free) // 2, 10 - int((plug != np.arange(26)).sum() // 2))))
    for j in range(n_wrong):
        a, b = free[2 * j], free[2 * j + 1]
        plug[a], plug[b] = b, a
    c[I_PLUG:] = plug
    if rng.random() < 0.2:
        d = int(rng.integers(1, 26))
        c[I_RING + 2] = (c[I_RING + 2] + d) % 26
        c[I_POS + 2] = (c[I_POS + 2] + d) % 26
    if rng.random() < 0.1:
        c[I_POS:I_POS + 3] = rng.integers(0, 26, 3)
    return c


def make_batch(split: str, length: int, size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """``size`` partial decryptions of one ``length`` -> (texts (size, length), accuracies)."""
    X = np.empty((size, length), dtype=np.int64)
    y = np.empty(size, dtype=np.float32)
    for i in range(size):
        key = _random_full_key(rng)
        pt = sample_plaintext(split, length, rng)
        ct = decrypt(key, pt)
        dec = decrypt(_corrupt(key, rng), ct)
        X[i] = dec
        y[i] = float(np.mean(dec == pt))
    return X, y


# --------------------------------------------------------------------------
# training / inference
# --------------------------------------------------------------------------


def train(n_train: int = 60_000, epochs: int = 4, seed: int = 0, log=print) -> CharCNN:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    batches = []
    for _ in range(n_train // BATCH):  # one length per batch -> no padding/masking needed
        batches.append(make_batch("lm", int(rng.integers(MIN_LEN, MAX_LEN + 1)), BATCH, rng))
    log(f"generated {len(batches) * BATCH} training samples in {time.perf_counter() - t0:.0f}s")
    net = CharCNN()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=epochs * len(batches))
    history = []
    for ep in range(epochs):
        net.train()
        total = 0.0
        for j in rng.permutation(len(batches)):
            X, y = batches[j]
            loss = nn.functional.mse_loss(net(torch.from_numpy(X)), torch.from_numpy(y))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        metrics = evaluate(net, n=2_000, seed=seed + 1, save=False)
        rec = {"epoch": ep, "train_mse": total / len(batches), **{k: metrics[k] for k in ("mae", "spearman_cnn")}}
        history.append(rec)
        log(json.dumps(rec))
    torch.save({"state": net.state_dict(), "history": history}, SCORER_PATH)
    evaluate(net, seed=seed + 1, save=True, log=log)
    return net


def load() -> CharCNN:
    if not SCORER_PATH.exists():
        raise FileNotFoundError(f"{SCORER_PATH} missing; run `crypta train-scorer` first")
    net = CharCNN()
    net.load_state_dict(torch.load(SCORER_PATH, weights_only=False)["state"])
    return net.eval()


def predict_accuracy(net: CharCNN, text: np.ndarray) -> float:
    with torch.no_grad():
        return float(net(torch.from_numpy(np.ascontiguousarray(text, dtype=np.int64))[None])[0])


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def evaluate(net: CharCNN, n: int = 4_000, seed: int = 1, save: bool = True, log=print) -> dict:
    """Held-out (``val`` split) comparison of CNN vs trigram englishness as accuracy predictors."""
    from ..bench.runner import RESULTS_DIR

    rng = np.random.default_rng(seed)
    model = default_model()
    preds, labels, eng, lengths = [], [], [], []
    net.eval()
    for _ in range(n // BATCH):
        L = int(rng.integers(MIN_LEN, MAX_LEN + 1))
        X, y = make_batch("val", L, BATCH, rng)
        with torch.no_grad():
            preds.append(net(torch.from_numpy(X)).numpy())
        labels.append(y)
        eng.append([model.englishness(model.score(x, TRI), TRI) for x in X])
        lengths.append(np.full(BATCH, L))
    p, y, e, ln = (np.concatenate(v).astype(float) for v in (preds, labels, eng, lengths))
    # Best affine map englishness -> accuracy (fitted on the same data: favours the baseline)
    A = np.stack([e, np.ones_like(e)], 1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    e_lin = np.clip(A @ coef, 0, 1)
    out = {
        "n": int(y.size),
        "mae": float(np.mean(np.abs(p - y))),
        "mae_englishness_affine": float(np.mean(np.abs(e_lin - y))),
        "spearman_cnn": _spearman(p, y),
        "spearman_englishness": _spearman(e, y),
    }
    if save:
        RESULTS_DIR.mkdir(exist_ok=True)
        k = min(1500, y.size)
        out["samples"] = [[round(a, 4), round(b, 4), round(c, 4), int(d)] for a, b, c, d in zip(p[:k], y[:k], e[:k], ln[:k])]
        (RESULTS_DIR / "scorer_eval.json").write_text(json.dumps(out))
        log(json.dumps({k: v for k, v in out.items() if k != "samples"}))
    return out
