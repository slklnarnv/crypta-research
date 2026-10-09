"""Solver workspace: shared state that every strategy and controller acts on.

A cryptanalysis run is a sequence of *actions* (macro-operators). Each action
spends evaluations and updates the workspace:

==========  ==============================================================
action      effect
==========  ==============================================================
SCREEN      exhaustively score all 26^3 start positions of the next rotor
            order by IoC with an empty plugboard; best go into the pool
PROBE       short IoC hill climb on the next batch of unprobed candidates;
            re-prioritises the pool (raw IoC ranks the true setting poorly
            once 10 plugs are in, a 600-evaluation climb fixes most of it)
HC          plugboard hill climbing (IoC -> bigram -> trigram stages) on
            the highest-priority pool candidate
SA          plugboard simulated annealing (trigram) on that candidate
GA          plugboard genetic algorithm (trigram) on that candidate
RING        search right/middle ring settings of the incumbent key, then
            re-polish its plugboard
POLISH      low-temperature annealing + hill climbing continuing from the
            incumbent's plugboard
==========  ==============================================================

The workspace never sees the plaintext. An optional *oracle* (character
accuracy against the true plaintext) is evaluated after every action purely
for measurement: it lets benchmarks record the evaluation count at which the
run first became correct.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..enigma.kernels import decrypt_direct, scrambler_table
from ..enigma.machine import I_PLUG, I_POS, I_REFL, I_RING, I_ROT, KEY_LEN, EnigmaKey
from ..scoring.ngram import BI, IOC, TRI, NgramModel, default_model, score_ints
from . import ops

SCREEN, PROBE, HC, SA, GA, RING, POLISH = range(7)
ACTIONS = ("SCREEN", "PROBE", "HC", "SA", "GA", "RING", "POLISH")
N_ACTIONS = len(ACTIONS)

ALL_ORDERS = [(a, b, c) for a in range(5) for b in range(5) for c in range(5) if len({a, b, c}) == 3]

SOLVED_ACCURACY = 0.9  # oracle threshold for "message recovered"


@dataclass
class Problem:
    """Ciphertext plus whatever parts of the key the analyst already knows."""

    ciphertext: np.ndarray
    rotors: tuple[int, int, int] | None = None
    rings: tuple[int, int, int] | None = None
    positions: tuple[int, int, int] | None = None
    reflector: int = 0
    max_pairs: int = 10

    @property
    def tier(self) -> int:
        if self.positions is not None:
            return 1
        if self.rotors is not None:
            return 2
        return 3


@dataclass
class Params:
    """Operator hyper-parameters (tuned once in pilots, then frozen)."""

    pool_size: int = 20_000
    keep_per_order: int = 10_000  # with 10 plugs the true setting's raw-IoC rank reaches ~8.5k
    probe_batch: int = 100
    probe_evals: int = 600
    hc_max_evals: int = 30_000
    sa_evals: int = 20_000
    sa_t0: float = 6.0
    sa_t1: float = 0.2
    ga_evals: int = 20_000
    ga_pop: int = 60
    ga_pmut: float = 0.6
    polish_evals: int = 10_000
    polish_t0: float = 1.5
    polish_t1: float = 0.1
    full_slice: int = 25_000  # slice length of the unstructured baselines


@dataclass
class Candidate:
    key: np.ndarray  # rotor part set, plugboard identity until refined
    screen: float  # IoC with empty plugboard (nan if never screened)
    refines: int = 0
    probe: float = float("nan")  # IoC after the PROBE climb
    plug: np.ndarray | None = None  # plugboard found by PROBE

    @property
    def priority(self) -> float:
        s = self.probe if not np.isnan(self.probe) else self.screen
        return -np.inf if np.isnan(s) else s


@dataclass
class StepRecord:
    action: str
    evals: int  # cumulative
    seconds: float  # cumulative
    best_score: float
    englishness: float
    accuracy: float  # oracle, nan when no oracle
    scale: float = 1.0  # budget multiplier applied to this refinement slice


class Workspace:
    def __init__(
        self,
        problem: Problem,
        budget: int,
        seed: int = 0,
        model: NgramModel | None = None,
        params: Params | None = None,
        oracle: Callable[[np.ndarray], float] | None = None,
    ):
        self.problem = problem
        self.ct = np.ascontiguousarray(problem.ciphertext, dtype=np.int64)
        self.n = int(self.ct.shape[0])
        self.budget = budget
        self.model = model or default_model()
        self.tabs = self.model.tabs
        self.params = params or Params()
        self.oracle = oracle
        self.rng = np.random.default_rng(seed)
        ops.seed(seed)

        self.evals = 0
        self.seconds = 0.0
        self.best_key = self._template()
        self.best_score = -np.inf
        self.best_eng = 0.0
        self.best_accuracy = float("nan")
        self.solved_at: int | None = None
        self.since_improve = 0
        self.ring_tuned = False
        self.last_action = -1
        self.last_gain = 0.0
        self.history: list[StepRecord] = []
        self.action_counts = np.zeros(N_ACTIONS, dtype=np.int64)

        # rotor-screening state
        self.pool: list[Candidate] = []
        self.screen_sum = 0.0
        self.screen_sq = 0.0
        self.screen_count = 0
        if problem.rotors is None:
            self.orders = [ALL_ORDERS[i] for i in self.rng.permutation(len(ALL_ORDERS))]
        elif problem.positions is None:
            self.orders = [problem.rotors]
        else:
            self.orders = []
            self.pool.append(Candidate(self._template(), float("nan")))
        self.orders_total = max(len(self.orders), 1)
        self.order_cursor = 0
        self.brute_cursor = 0
        self.baseline_done = False  # brute force has enumerated its whole space

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _template(self) -> np.ndarray:
        p = self.problem
        k = np.zeros(KEY_LEN, dtype=np.int64)
        if p.rotors is not None:
            k[I_ROT:I_ROT + 3] = p.rotors
        else:
            k[I_ROT:I_ROT + 3] = (0, 1, 2)
        if p.rings is not None:
            k[I_RING:I_RING + 3] = p.rings
        if p.positions is not None:
            k[I_POS:I_POS + 3] = p.positions
        k[I_REFL] = p.reflector
        k[I_PLUG:] = np.arange(26)
        return k

    @property
    def free(self) -> tuple[bool, bool, bool]:
        p = self.problem
        return p.rotors is None, p.rings is None, p.positions is None

    @property
    def screen_fraction(self) -> float:
        return self.order_cursor / self.orders_total if self.orders else 1.0

    @property
    def exhausted(self) -> bool:
        return self.evals >= self.budget

    @property
    def solved(self) -> bool:
        return self.solved_at is not None

    def decrypt_best(self) -> np.ndarray:
        out = np.empty_like(self.ct)
        decrypt_direct(self.best_key, self.ct, out)
        return out

    def screen_z(self, c: Candidate) -> float:
        if self.screen_count < 2 or np.isnan(c.screen):
            return 0.0
        mean = self.screen_sum / self.screen_count
        var = max(self.screen_sq / self.screen_count - mean * mean, 1e-18)
        return float((c.screen - mean) / np.sqrt(var))

    def next_candidate(self) -> Candidate | None:
        """Least-refined candidate; ties: probed first, then by priority."""
        if not self.pool:
            return None
        m = min(c.refines for c in self.pool)
        tier = [c for c in self.pool if c.refines == m]
        return max(tier, key=lambda c: (not np.isnan(c.probe), c.priority))

    def _unprobed(self) -> list[Candidate]:
        return [c for c in self.pool if c.refines == 0 and np.isnan(c.probe) and not np.isnan(c.screen)]

    def valid_actions(self) -> np.ndarray:
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[SCREEN] = self.order_cursor < len(self.orders)
        mask[PROBE] = bool(self._unprobed())
        has_pool = bool(self.pool)
        mask[HC] = mask[SA] = mask[GA] = has_pool
        has_inc = np.isfinite(self.best_score)
        mask[RING] = has_inc and self.problem.rings is None and not self.ring_tuned
        mask[POLISH] = has_inc
        return mask

    def _offer(self, key: np.ndarray, score: float) -> None:
        if score > self.best_score + 1e-9:
            self.last_gain = score - (self.best_score if np.isfinite(self.best_score) else score)
            self.best_score = score
            self.best_key = key.copy()
            self.best_eng = self.model.englishness(score, TRI)
            self.since_improve = 0
            self.ring_tuned = False

    # ------------------------------------------------------------------
    # actions
    # ------------------------------------------------------------------
    def step(self, action: int, scale: float = 1.0) -> StepRecord:
        """Run one action. ``scale`` multiplies the refinement budget (HC/SA/GA/
        POLISH/RING only) - the hook for confidence-weighted allocation."""
        if not self.valid_actions()[action]:
            raise ValueError(f"action {ACTIONS[action]} not valid in this state")
        t0 = time.perf_counter()
        prev_best = self.best_score
        self.last_gain = 0.0
        fns = [self._screen, self._probe, self._hc, self._sa, self._ga, self._ring, self._polish]
        if action == SCREEN:
            used = fns[SCREEN]()
        elif action == PROBE:
            used = fns[PROBE]()
        else:
            used = fns[action](scale)
        self.evals += int(used)
        self.seconds += time.perf_counter() - t0
        if action in (HC, SA, GA, RING, POLISH) and self.best_score <= prev_best:
            self.since_improve += 1  # stall counts refinement effort only
        self.last_action = action
        self.action_counts[action] += 1
        if self.oracle is not None and np.isfinite(self.best_score):
            self.best_accuracy = float(self.oracle(self.decrypt_best()))
            if self.solved_at is None and self.best_accuracy >= SOLVED_ACCURACY:
                self.solved_at = self.evals
        rec = StepRecord(ACTIONS[action], self.evals, self.seconds, float(self.best_score), self.best_eng, self.best_accuracy)
        rec.scale = round(scale, 2)
        self.history.append(rec)
        return rec

    def _screen(self) -> int:
        order = np.array(self.orders[self.order_cursor], dtype=np.int64)
        self.order_cursor += 1
        tmpl = self._template()
        ring = tmpl[I_RING:I_RING + 3].copy()
        k = self.params.keep_per_order
        top_s = np.empty(k)
        top_p = np.empty((k, 3), dtype=np.int64)
        s1, s2 = ops.screen_order(order, ring, self.problem.reflector, self.ct, k, top_s, top_p)
        self.screen_sum += s1
        self.screen_sq += s2
        self.screen_count += 26 ** 3
        for s, p in zip(top_s, top_p):
            key = tmpl.copy()
            key[I_ROT:I_ROT + 3] = order
            key[I_POS:I_POS + 3] = p
            self.pool.append(Candidate(key, float(s)))
        if len(self.pool) > self.params.pool_size:
            # keep refined candidates, then the best by (probe or screen) priority
            self.pool.sort(key=lambda c: (c.refines > 0, c.priority), reverse=True)
            del self.pool[self.params.pool_size:]
        return 26 ** 3

    def _probe(self) -> int:
        batch = sorted(self._unprobed(), key=lambda c: c.screen, reverse=True)[: self.params.probe_batch]
        used = 0
        for c in batch:
            table = self._table_for(c.key)
            plug = np.arange(26, dtype=np.int64)
            s, e = ops.hc_plug(table, self.ct, plug, IOC, self.tabs, self.problem.max_pairs, self.params.probe_evals)
            c.probe, c.plug = float(s), plug
            used += e
        return used

    def _table_for(self, key: np.ndarray) -> np.ndarray:
        table = np.empty((self.n, 26), dtype=np.int64)
        scrambler_table(key, self.n, table)
        return table

    def _start_plug(self, c: Candidate) -> np.ndarray:
        if c.refines > 0:  # restarts begin from a random plugboard
            plug = np.arange(26, dtype=np.int64)
            ops.random_plug(plug, int(self.rng.integers(0, self.problem.max_pairs + 1)))
            return plug
        if c.plug is not None:  # continue from the PROBE climb
            return c.plug.copy()
        return np.arange(26, dtype=np.int64)

    def _finish(self, c: Candidate, plug: np.ndarray, table: np.ndarray) -> float:
        key = c.key.copy()
        key[I_PLUG:] = plug
        buf = np.empty_like(self.ct)
        buf[:] = plug[table[np.arange(self.n), plug[self.ct]]]
        score = float(score_ints(buf, TRI, self.tabs))
        c.refines += 1
        self._offer(key, score)
        return score

    def _hc(self, scale: float = 1.0) -> int:
        c = self.next_candidate()
        table = self._table_for(c.key)
        plug = self._start_plug(c)
        P, mp = self.params, self.problem.max_pairs
        evals = 0
        for kind in (IOC, BI, TRI):
            _, e = ops.hc_plug(table, self.ct, plug, kind, self.tabs, mp, max(int(P.hc_max_evals // 3 * scale), 100))
            evals += e
        self._finish(c, plug, table)
        return evals

    def _sa(self, scale: float = 1.0) -> int:
        c = self.next_candidate()
        table = self._table_for(c.key)
        plug = self._start_plug(c)
        P = self.params
        _, e = ops.sa_plug(table, self.ct, plug, TRI, self.tabs, self.problem.max_pairs,
                           max(int(P.sa_evals * scale), 100), P.sa_t0, P.sa_t1)
        self._finish(c, plug, table)
        return e

    def _ga(self, scale: float = 1.0) -> int:
        c = self.next_candidate()
        table = self._table_for(c.key)
        plug = self._start_plug(c)
        P = self.params
        _, e = ops.ga_plug(table, self.ct, plug, TRI, self.tabs, self.problem.max_pairs,
                           max(int(P.ga_evals * scale), P.ga_pop), P.ga_pop, P.ga_pmut)
        self._finish(c, plug, table)
        return e

    def _polish_key(self, key: np.ndarray, budget: int) -> tuple[np.ndarray, float, int]:
        table = self._table_for(key)
        plug = key[I_PLUG:].copy()
        P, mp = self.params, self.problem.max_pairs
        _, e1 = ops.sa_plug(table, self.ct, plug, TRI, self.tabs, mp, budget, P.polish_t0, P.polish_t1)
        s, e2 = ops.hc_plug(table, self.ct, plug, TRI, self.tabs, mp, budget)
        out = key.copy()
        out[I_PLUG:] = plug
        return out, float(s), e1 + e2

    def _ring(self, scale: float = 1.0) -> int:
        key = self.best_key.copy()
        tune_middle = self.n > 26  # the left rotor can only step on longer messages
        _, e1 = ops.ring_search(key, self.ct, TRI, self.tabs, tune_middle)
        key, s, e2 = self._polish_key(key, max(int(self.params.polish_evals // 2 * scale), 100))
        self._offer(key, s)
        self.ring_tuned = True
        return e1 + e2

    def _polish(self, scale: float = 1.0) -> int:
        key, s, e = self._polish_key(self.best_key, max(int(self.params.polish_evals * scale), 100))
        self._offer(key, s)
        return e

    # ------------------------------------------------------------------
    # unstructured full-key baselines (not part of the controller action set)
    # ------------------------------------------------------------------
    def baseline_slice(self, method: str) -> StepRecord:
        t0 = time.perf_counter()
        P, mp = self.params, self.problem.max_pairs
        fo, fr, fp = self.free
        if method == "brute":
            used = self._brute_slice()
            self.evals += used
        else:
            key = self._template()
            if method == "random":
                s, e = ops.random_search(key, self.ct, TRI, self.tabs, mp, P.full_slice, fo, fr, fp)
            elif method == "sa_full":
                s, e = ops.sa_full(key, self.ct, TRI, self.tabs, mp, P.full_slice, P.sa_t0, P.sa_t1, 0.2, fo, fr, fp)
            elif method == "ga_full":
                s, e = ops.ga_full(key, self.ct, TRI, self.tabs, mp, P.full_slice, P.ga_pop, P.ga_pmut, fo, fr, fp)
            else:
                raise ValueError(method)
            self.evals += int(e)
            self._offer(key, float(s))
        self.seconds += time.perf_counter() - t0
        if self.oracle is not None:
            self.best_accuracy = float(self.oracle(self.decrypt_best()))
            if self.solved_at is None and self.best_accuracy >= SOLVED_ACCURACY:
                self.solved_at = self.evals
        rec = StepRecord(method, self.evals, self.seconds, float(self.best_score), self.best_eng, self.best_accuracy)
        self.history.append(rec)
        return rec

    def _brute_slice(self) -> int:
        P = self.params
        fo, fr, fp = self.free
        key = self._template()
        orders = np.array(ALL_ORDERS, dtype=np.int64)
        s, e, space = ops.brute_range(key, self.ct, TRI, self.tabs, orders, self.brute_cursor, P.full_slice, fo, fr, fp)
        self.brute_cursor += int(e)
        self.baseline_done = self.brute_cursor >= space
        if e:
            self._offer(key, float(s))
        return int(e)

    def best_key_obj(self) -> EnigmaKey:
        return EnigmaKey.from_array(self.best_key)
