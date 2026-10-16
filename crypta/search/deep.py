"""Deep screening (v2): plugboard-aware ranking of rotor candidates.

The v1 pipeline screens rotor settings by the index of coincidence (IoC) of
the *empty-plugboard* decryption. IoC is invariant to the plugboard, but it is
also weak: with 10 cables in the true key, the true start position's raw rank
is spread anywhere between 0 and 17,576 (see ``results/screening.json`` and the
phase study in ``results/phase_study.json``). Deep screening replaces that
filter with a bounded plugboard climb per candidate:

    deep_score(key) = bigram fitness after a short hill climb of the plugboard
                      on a message prefix (``probe_positions``)

Two additional kernels fix a failure mode the v1 pipeline patches only after
refinement: *turnover phase*. Ring setting and window position of a rotor are
co-shifted in the real key (``ring_i + d``, ``pos_i + d`` does not change the
wiring offset at any keypress) - but it *does* move when the neighbouring rotor
steps, i.e. where the decryption seams (correct up to the first turnover,
garbage after). A candidate that matches the true wiring offsets with the
wrong phase looks broken to any full-message scorer, so it never gets refined
far enough to be repaired. ``phase_scan`` re-plays the same offsets at all 26
(right rotor) or 676 (right x middle) phases under a fixed plugboard, and
``deep_refine`` interleaves phase scans with climbs.

Everything here is a standalone ``njit`` kernel over the int64 key layout of
:mod:`crypta.enigma.machine`; the readable simulator remains the reference.

v2 field hunt
-------------
An unsolved candidate (all of its plugboard climbs missed) scores *below
thousands of wrong candidates*, so whenever a search prunes rotor settings by
score it risks deleting the truth (v1's stage-2 narrowing did exactly that).
The v2 tier-2 solver therefore never prunes: it runs *progressive rounds over
the whole position field*:

* round 0 - every position gets a pool of ``pool`` fresh staged climbs
  (IoC -> BI -> TRI ticket, :data:`FieldConfig.fresh`);
* later rounds - every position keeps its top ``keep`` states and spawns
  ``kids`` kick-children each (disconnect one random cable, cheap staged
  re-climb); the field is rescored and the loop stops as soon as the best
  field score clears a calibrated Englishness/gap threshold.

Kicks with pool diversity are the escape mechanism: single-climb success is
instance-dependent luck (measured p ~ 0.1-0.9), and on the deceptive
landscapes (climb stalls at 8-9 correct cables) fresh restarts *with
re-climbed perturbations of the best states* are what finds the last pairs
(measured in ``dbg14``/``dbg16``: seed 9 solved 16/16 with pool-8 + kicks).
Every climb is seeded from the global candidate index, so a field round is
reproducible no matter how work is split across processes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil

import numpy as np
from numba import njit

from ..enigma.kernels import decrypt_noplug, decrypt_table, scrambler_table
from ..enigma.machine import I_POS, I_REFL, I_RING, I_ROT
from ..parallel import process_pool
from ..scoring.ngram import BI, IOC, TRI, default_model, score_ints
from . import ops


@njit(cache=True, nogil=True, inline="always")
def _mk_key(rot, ring, refl, pos):
    key = np.zeros(36, dtype=np.int64)
    key[I_ROT:I_ROT + 3] = rot
    key[I_RING:I_RING + 3] = ring
    key[I_POS:I_POS + 3] = pos
    key[I_REFL] = refl
    return key


@njit(cache=True, nogil=True)
def screen_all(rot, ring, refl, ct, kind, tabs, out):
    """``out[i]`` = fitness ``kind`` of the empty-plug decryption of ``ct`` at
    start position ``i`` (``i = (pL*26 + pM)*26 + pR``) of one rotor order."""
    ct = ct[:ct.shape[0]]
    buf = np.empty_like(ct)
    pos = np.empty(3, dtype=np.int64)
    for pL in range(26):
        for pM in range(26):
            for pR in range(26):
                pos[0] = pL
                pos[1] = pM
                pos[2] = pR
                decrypt_noplug(rot, ring, pos, refl, ct, buf)
                out[(pL * 26 + pM) * 26 + pR] = score_ints(buf, kind, tabs)
    return 0


@njit(cache=True, nogil=True)
def probe_positions(rot, ring, refl, ct, positions, prefix, max_pairs, tabs,
                    k1, e1, k2, e2, k3, e3, warm, out_s, out_plug, out_evals):
    """Staged plugboard climb on the first ``prefix`` letters for each position.

    Up to three stages ``(kind, budget)`` run in sequence over the same
    plugboard state - the staging the production pipeline uses (index of
    coincidence first, then bigram, then trigram), which is what makes greedy
    climbing work at all. ``positions`` is int64[m, 3]; when ``warm`` is 1 the
    next candidate starts from the previous candidate's plugboard (spatial
    locality trick), otherwise from the identity. Records the final climbed
    fitness, the plugboard, and the evaluations spent per candidate.
    """
    ct_p = ct[:prefix]
    table = np.empty((prefix, 26), dtype=np.int64)
    buf = np.empty(prefix, dtype=np.int64)
    key = np.zeros(36, dtype=np.int64)
    key[I_ROT:I_ROT + 3] = rot
    key[I_RING:I_RING + 3] = ring
    key[I_REFL] = refl
    m = positions.shape[0]
    plug = np.arange(26, dtype=np.int64)
    for j in range(m):
        key[I_POS:I_POS + 3] = positions[j]
        scrambler_table(key, prefix, table)
        if j == 0 or warm == 0:
            plug[:] = np.arange(26, dtype=np.int64)
        used = 0
        last = ops._eval_plug(table, plug, ct_p, buf, k1, tabs)
        if e1 > 0:
            last, s1 = ops.hc_plug(table, ct_p, plug, k1, tabs, max_pairs, e1)
            used += s1
        if e2 > 0:
            last, s2 = ops.hc_plug(table, ct_p, plug, k2, tabs, max_pairs, e2)
            used += s2
        if e3 > 0:
            last, s3 = ops.hc_plug(table, ct_p, plug, k3, tabs, max_pairs, e3)
            used += s3
        out_s[j] = last
        out_plug[j] = plug
        out_evals[j] = used
    return 0


@njit(cache=True, nogil=True)
def score_key_plug(key, ct, plug, kind, tabs):
    """Full-message (or prefix) fitness of ``key`` under plugboard ``plug``."""
    table = np.empty((ct.shape[0], 26), dtype=np.int64)
    scrambler_table(key, ct.shape[0], table)
    buf = np.empty_like(ct)
    decrypt_table(table, plug, ct, buf)
    return score_ints(buf, kind, tabs)


@njit(cache=True, nogil=True)
def climb_key(key, ct, plug, kind, tabs, max_pairs, max_evals):
    """Hill climb the plugboard for a fixed (already phased) key; mutates plug."""
    table = np.empty((ct.shape[0], 26), dtype=np.int64)
    scrambler_table(key, ct.shape[0], table)
    return ops.hc_plug(table, ct, plug, kind, tabs, max_pairs, max_evals)


@njit(cache=True, nogil=True)
def phase_scan(key, ct, plug, kind, tabs, warp_middle, out_best, out_score, out_evals):
    """Re-play the same wiring offsets at every turnover phase of the right
    (and optionally middle) rotor, under a fixed plugboard.

    Variant ``(dM, dR)``: ``ring[i] := d``, ``pos[i] := offset_i + d`` - the
    first-letter wiring is unchanged, the seam placement moves. Returns the
    best (mutated ``out_best``), its fitness, and full-message trials spent.
    """
    sL = (key[I_POS] - key[I_RING] + 26) % 26
    sM = (key[I_POS + 1] - key[I_RING + 1] + 26) % 26
    sR = (key[I_POS + 2] - key[I_RING + 2] + 26) % 26
    trial = key.copy()
    buf = np.empty_like(ct)
    table = np.empty((ct.shape[0], 26), dtype=np.int64)
    best = -1e30
    n_trials = 0
    m_range = 26 if warp_middle else 1
    for dM in range(m_range):
        for dR in range(26):
            trial[I_RING] = 0  # the left ring is unobservable; pin it
            trial[I_POS] = sL  # left rotor offset preserved
            trial[I_RING + 1] = dM
            trial[I_POS + 1] = (sM + dM) % 26
            trial[I_RING + 2] = dR
            trial[I_POS + 2] = (sR + dR) % 26
            scrambler_table(trial, ct.shape[0], table)
            decrypt_table(table, plug, ct, buf)
            s = score_ints(buf, kind, tabs)
            n_trials += 1
            if s > best:
                best = s
                out_best[:] = trial
    out_score[0] = best
    out_evals[0] = n_trials
    return n_trials


@njit(cache=True, nogil=True)
def deep_score_key(rot, ring, refl, ct, pos, max_pairs, tabs, prefix, warp_middle,
                   probe_evals, reclimb_evals, plug, out_key, out_score, out_evals):
    """One candidate, end to end: staged prefix climb -> phase scan -> staged
    full-message reclimb. ``plug`` starts as the identity (or a warm plug) and
    is mutated to the final plugboard; ``out_key`` receives the phase-corrected
    key. ``out_evals`` totals the letter-weighted trials spent."""
    key = _mk_key(rot, ring, refl, pos)
    ct_p = ct[:prefix]
    table = np.empty((prefix, 26), dtype=np.int64)
    scrambler_table(key, prefix, table)
    e1 = probe_evals // 3
    _, a1 = ops.hc_plug(table, ct_p, plug, IOC, tabs, max_pairs, e1)
    _, a2 = ops.hc_plug(table, ct_p, plug, BI, tabs, max_pairs, probe_evals - e1)
    sc = np.empty(1)
    ev = np.empty(1, dtype=np.int64)
    e2 = phase_scan(key, ct_p, plug, BI, tabs, warp_middle, out_key, sc, ev)
    table_full = np.empty((ct.shape[0], 26), dtype=np.int64)
    scrambler_table(out_key, ct.shape[0], table_full)
    e3 = 0
    if reclimb_evals > 0:
        r1 = reclimb_evals // 5
        _, b1 = ops.hc_plug(table_full, ct, plug, IOC, tabs, max_pairs, 2 * r1)
        _, b2 = ops.hc_plug(table_full, ct, plug, BI, tabs, max_pairs, r1)
        _, b3 = ops.hc_plug(table_full, ct, plug, TRI, tabs, max_pairs, reclimb_evals - 3 * r1)
        e3 = b1 + b2 + b3
    buf = np.empty_like(ct)
    out_score[0] = ops._eval_plug(table_full, plug, ct, buf, TRI, tabs)
    out_evals[0] = a1 + a2 + e2 + e3 + 1
    return 0


def key_from_parts(rotors, rings, positions, reflector=0, plug=None) -> np.ndarray:
    """Python-side convenience: build an int64[36] key."""
    k = np.zeros(36, dtype=np.int64)
    k[I_ROT:I_ROT + 3] = rotors
    k[I_RING:I_RING + 3] = rings
    k[I_POS:I_POS + 3] = positions
    k[I_REFL] = reflector
    if plug is None:
        k[10:] = np.arange(26)
    else:
        k[10:] = plug
    return k


# --------------------------------------------------------------------------
# v2 field hunt: whole-field progressive rounds, confidence gated, no pruning
# --------------------------------------------------------------------------


def positions_grid() -> np.ndarray:
    """All 26^3 start-position triples, row ``i`` = (pL, pM, pR) with
    ``i = (pL * 26 + pM) * 26 + pR`` (same layout as the v1 screen tiles)."""
    idx = np.arange(26 ** 3, dtype=np.int64)
    return np.stack([idx // 676, (idx // 26) % 26, idx % 26], axis=1)


def accept_eng_for_length(n: int) -> float:
    """Length-dependent Englishness acceptance threshold for a field winner.

    Calibrated in ``dbg18`` (8 instances x 16 reps per length, p=10): the
    threshold sits between the wrong-band ceiling (what kicks on non-true
    positions can reach) and the solved-band minimum (the least English
    decryption the true-candidate hunt ever terminated at):

    =======  ==============  =================  =========
    length   wrong ceiling   solved minimum     threshold
    =======  ==============  =================  =========
    250      <= 0.35         >= 0.69            0.55
    150      <= 0.46         >= 0.95            0.65
    90       <= 0.64         >= 0.97            0.78
    60       <= 0.74         >= 0.99            0.85
    45       <= 0.88         ~  1.00            0.92
    < 40     -               -                  no signal
    =======  ==============  =================  =========

    Below 40 letters the raw scores of true and wrong candidates overlap
    (``dbg18``): the rule never accepts, and the hunt simply uses its rounds.
    """
    if n >= 200:
        return 0.55
    if n >= 120:
        return 0.65
    if n >= 75:
        return 0.78
    if n >= 50:
        return 0.85
    if n >= 40:
        return 0.92
    return 2.0  # unreachable: information-starved lengths never accept


@dataclass(frozen=True)
class FieldConfig:
    """Field-hunt recipe (calibrated in ``dbg16``).

    ``fresh`` is the staged-climb ticket for the round-0 pool children,
    ``kick`` for the round-r children. ``accept_eng``/``accept_gap_z`` gate the
    "confident winner" stop: Englishness of the best field score above the
    threshold, and standard deviations above the top-``k`` mean of the field's
    candidate-best scores (the wrong-candidate plateau). Both are calibrated
    per message length in ``dbg17`` before the benchmark rerun.
    """

    fresh: tuple[tuple[int, int], ...] = ((IOC, 400), (BI, 400), (TRI, 400))
    kick: tuple[tuple[int, int], ...] = ((IOC, 200), (BI, 300), (TRI, 400))
    pool: int = 8
    keep: int = 4
    kids: int = 2
    max_rounds: int = 8
    accept_eng: float = 0.5
    accept_gap_z: float = 3.0
    gap_k: int = 64

    @classmethod
    def for_message(cls, n: int) -> "FieldConfig":
        """Default recipe with the acceptance threshold calibrated for length ``n``."""
        return replace(cls(), accept_eng=accept_eng_for_length(n))


def _stages_arr(stages) -> np.ndarray:
    return np.asarray(stages, dtype=np.int64).reshape(-1, 2)


@njit(cache=True, nogil=True)
def _run_stages(table, ct, plug, stages, tabs, max_pairs):
    used = 0
    for s in range(stages.shape[0]):
        _, e = ops.hc_plug(table, ct, plug, stages[s, 0], tabs, max_pairs, stages[s, 1])
        used += e
    return used


@njit(cache=True, nogil=True)
def field_round0(rot, ring, refl, ct, positions, stages, tabs, max_pairs,
                 seed_base, base, out_plugs, out_scores):
    """Round 0 of the field hunt: a pool of fresh staged climbs per position.

    ``out_plugs[j, s]``/``out_scores[j, s]`` receive the s-th climb of position
    ``j`` (all climbs start from the empty plugboard). Global candidate
    ``base + j`` is seeded with ``seed_base + base + j``, so the result does not
    depend on how the position table is sliced. Returns message trials spent.
    """
    n = ct.shape[0]
    pool = out_plugs.shape[1]
    table = np.empty((n, 26), dtype=np.int64)
    buf = np.empty(n, dtype=np.int64)
    key = np.zeros(36, dtype=np.int64)
    key[I_ROT:I_ROT + 3] = rot
    key[I_RING:I_RING + 3] = ring
    key[I_REFL] = refl
    plug = np.empty(26, dtype=np.int64)
    evals = 0
    m = positions.shape[0]
    for j in range(m):
        key[I_POS:I_POS + 3] = positions[j]
        scrambler_table(key, n, table)
        ops.seed(seed_base + base + j)
        for s in range(pool):
            plug[:] = np.arange(26, dtype=np.int64)
            evals += _run_stages(table, ct, plug, stages, tabs, max_pairs) + 1
            out_plugs[j, s] = plug
            out_scores[j, s] = ops._eval_plug(table, plug, ct, buf, TRI, tabs)
    return evals


@njit(cache=True, nogil=True)
def field_kick_round(rot, ring, refl, ct, positions, stages, tabs, max_pairs,
                     keep, kids, seed_base, base, plugs, scores):
    """One progressive round, in place: keep the top ``keep`` states of every
    position, spawn ``kids`` kick-children each (disconnect one random cable,
    staged re-climb). ``keep * kids`` must equal the pool size. Returns trials.
    """
    n = ct.shape[0]
    m = positions.shape[0]
    pool = plugs.shape[1]
    table = np.empty((n, 26), dtype=np.int64)
    buf = np.empty(n, dtype=np.int64)
    key = np.zeros(36, dtype=np.int64)
    key[I_ROT:I_ROT + 3] = rot
    key[I_RING:I_RING + 3] = ring
    key[I_REFL] = refl
    parents = np.empty((keep, 26), dtype=np.int64)
    order = np.empty(pool, dtype=np.int64)
    child = np.empty(26, dtype=np.int64)
    evals = 0
    for j in range(m):
        key[I_POS:I_POS + 3] = positions[j]
        scrambler_table(key, n, table)
        ops.seed(seed_base + base + j)
        for s in range(pool):
            order[s] = s
        for a in range(pool):  # insertion sort, descending by score
            best = a
            for b in range(a + 1, pool):
                if scores[j, order[b]] > scores[j, order[best]]:
                    best = b
            order[a], order[best] = order[best], order[a]
        for i in range(keep):
            parents[i] = plugs[j, order[i]]
        slot = 0
        for i in range(keep):
            for _ in range(kids):
                child[:] = parents[i]
                a = np.random.randint(26)
                b = child[a]
                if b != a:  # disconnect the (a, b) cable, both letters free
                    child[a] = a
                    child[b] = b
                evals += _run_stages(table, ct, child, stages, tabs, max_pairs) + 1
                plugs[j, slot] = child
                scores[j, slot] = ops._eval_plug(table, child, ct, buf, TRI, tabs)
                slot += 1
    return evals


def _round0_range(rot, ring, refl, ct, positions, stages, tabs, max_pairs,
                  seed_base, base, pool):
    """Worker task: round-0 climbs for one slice; allocates and returns the pool."""
    m = positions.shape[0]
    out_plugs = np.empty((m, pool, 26), dtype=np.int64)
    out_scores = np.empty((m, pool))
    evals = field_round0(rot, ring, refl, ct, positions, stages, tabs, max_pairs,
                         seed_base, base, out_plugs, out_scores)
    return evals, out_plugs, out_scores


def _kick_range(rot, ring, refl, ct, positions, stages, tabs, max_pairs, keep, kids,
                seed_base, base, plugs, scores):
    """Worker task: one kick round on one slice; returns the mutated slice copies."""
    evals = field_kick_round(rot, ring, refl, ct, positions, stages, tabs, max_pairs,
                             keep, kids, seed_base, base, plugs, scores)
    return evals, plugs, scores


class FieldHunt:
    """Progressive whole-field hunt over a grid of rotor settings.

    The state is the per-position pool of plugboards and their TRI scores;
    :meth:`round0` seeds it, :meth:`kick` advances one progressive round. The
    caller (a strategy, controller, or the CLI) decides when to stop; the
    helpers :meth:`best`, :meth:`confidence` and :meth:`winner` expose the
    calibrated stop rule and the incumbent key.

    Positions are processed in batches; with ``workers > 1`` the batches are
    spread over a process pool. Every climb is seeded from the candidate's
    global row index, so the result does not depend on the batching or the
    number of workers.
    """

    def __init__(self, rotors, rings, reflector, ct, positions, model=None, *,
                 max_pairs: int = 10, config: FieldConfig | None = None,
                 seed: int = 0, batch: int = 1024):
        self.cfg = config or FieldConfig()
        self.model = model or default_model()
        self.tabs = self.model.tabs
        self.rotors = np.asarray(rotors, dtype=np.int64)
        self.rings = np.asarray(rings, dtype=np.int64)
        self.refl = int(reflector)
        self.ct = np.ascontiguousarray(ct, dtype=np.int64)
        self.positions = np.ascontiguousarray(positions, dtype=np.int64)
        self.max_pairs = int(max_pairs)
        self.seed = int(seed)
        self.batch = int(batch)
        m = len(self.positions)
        self.plugs = np.zeros((m, self.cfg.pool, 26), dtype=np.int64)
        self.scores = np.full((m, self.cfg.pool), -1e300)
        self.rounds = 0  # number of completed rounds
        self.evals = 0

    # ------------------------------------------------------------------ run
    def _ranges(self):
        m = len(self.positions)
        return [(s, min(s + self.batch, m)) for s in range(0, m, self.batch)]

    def round0(self, workers: int = 1) -> int:
        """Seed the pool: fresh staged climbs for every position."""
        if self.rounds > 0:
            raise RuntimeError("round 0 already ran")
        cfg = self.cfg
        stages = _stages_arr(cfg.fresh)
        spans = self._ranges()
        spent = 0
        if workers > 1 and len(spans) > 1:
            with process_pool(min(workers, len(spans))) as pool:
                futs = [(start, stop, pool.submit(
                    _round0_range, self.rotors, self.rings, self.refl, self.ct,
                    self.positions[start:stop], stages, self.tabs, self.max_pairs,
                    self.seed, start, cfg.pool)) for start, stop in spans]
                for start, stop, fut in futs:
                    e, op, os_ = fut.result()
                    spent += e
                    self.plugs[start:stop] = op
                    self.scores[start:stop] = os_
        else:
            for start, stop in spans:
                e, op, os_ = _round0_range(
                    self.rotors, self.rings, self.refl, self.ct,
                    self.positions[start:stop], stages, self.tabs, self.max_pairs,
                    self.seed, start, cfg.pool)
                spent += e
                self.plugs[start:stop] = op
                self.scores[start:stop] = os_
        self.rounds = 1
        self.evals += spent
        return spent

    def kick(self, workers: int = 1) -> int:
        """One progressive round over the whole field (in place)."""
        cfg = self.cfg
        if cfg.keep * cfg.kids != cfg.pool:
            raise RuntimeError("keep * kids must equal pool")
        stages = _stages_arr(cfg.kick)
        spans = self._ranges()
        spent = 0
        if workers > 1 and len(spans) > 1:
            with process_pool(min(workers, len(spans))) as pool:
                futs = []
                for start, stop in spans:
                    futs.append((start, stop, pool.submit(
                        _kick_range, self.rotors, self.rings, self.refl, self.ct,
                        self.positions[start:stop], stages, self.tabs, self.max_pairs,
                        cfg.keep, cfg.kids, self.seed, start,
                        self.plugs[start:stop], self.scores[start:stop])))
                for start, stop, fut in futs:
                    e, plugs, scores = fut.result()
                    spent += e
                    self.plugs[start:stop] = plugs
                    self.scores[start:stop] = scores
        else:
            for start, stop in spans:
                spent += _kick_range(
                    self.rotors, self.rings, self.refl, self.ct,
                    self.positions[start:stop], stages, self.tabs, self.max_pairs,
                    cfg.keep, cfg.kids, self.seed, start,
                    self.plugs[start:stop], self.scores[start:stop])[0]
        self.rounds += 1
        self.evals += spent
        return spent

    # -------------------------------------------------------------- readout
    def candidate_scores(self) -> np.ndarray:
        """Best score of each position's pool."""
        return self.scores.max(axis=1)

    def best(self) -> tuple[int, float]:
        cs = self.candidate_scores()
        j = int(np.argmax(cs))
        return j, float(cs[j])

    def top_stats(self, k: int | None = None) -> tuple[float, float]:
        """Mean and std of the top-``k`` candidate-best scores (the plateau)."""
        k = k or self.cfg.gap_k
        cs = np.sort(self.candidate_scores())[::-1]
        head = cs[:min(k, cs.shape[0])]
        return float(head.mean()), float(head.std())

    def confidence(self) -> dict:
        """Calibrated stop rule: (Englishness, gap z-score, verdict)."""
        j, s = self.best()
        eng = float(self.model.englishness(s, TRI))
        mean, std = self.top_stats()
        gap_z = float((s - mean) / std) if std > 1e-9 else float("inf")
        ok = eng >= self.cfg.accept_eng and gap_z >= self.cfg.accept_gap_z
        return {"index": j, "score": s, "englishness": eng, "gap_z": gap_z,
                "top_mean": mean, "top_std": std, "confident": bool(ok)}

    def winner(self) -> tuple[np.ndarray, dict]:
        """Incumbent key (best plug of the best candidate) plus confidence info."""
        info = self.confidence()
        j = info["index"]
        s = int(np.argmax(self.scores[j]))
        key = key_from_parts(self.rotors, self.rings, self.positions[j], self.refl,
                             plug=self.plugs[j, s])
        info["position"] = self.positions[j].copy()
        info["rounds"] = self.rounds
        info["evals"] = self.evals
        return key, info

    def run(self, workers: int = 1, log=None) -> dict:
        """Rounds until a confident winner or ``max_rounds`` total rounds.

        ``max_rounds`` counts round 0, so ``max_rounds=1`` stops after the
        initial pool.
        """
        self.round0(workers)
        while not self.confidence()["confident"] and self.rounds < self.cfg.max_rounds:
            if log:
                log(self.confidence())
            self.kick(workers)
        key, info = self.winner()
        if log:
            log(info)
        return {"key": key, **info}
