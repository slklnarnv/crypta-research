"""Compiled search operators.

Every operator is a Numba kernel that spends a bounded number of *evaluations*
(one evaluation = decrypt the whole message under one candidate key and score
it). Evaluation counts are the hardware-independent cost metric used in every
experiment; wall-clock time is reported alongside.

Plugboard neighbourhood
-----------------------
For a letter pair (a, b) the moves follow Weierud & Sullivan / Ostwald &
Weierud: connect two free letters, disconnect a pair, re-route one end of an
existing pair, or swap partners between two pairs. :func:`_apply` encodes the
up-to-two alternatives (``opt`` 0/1) for any (a, b).
"""

from __future__ import annotations

import numpy as np
from numba import njit

from ..enigma.kernels import decrypt_direct, decrypt_noplug
from ..enigma.machine import I_PLUG, I_POS, I_RING, I_ROT
from ..scoring.ngram import IOC, score_ints

N_PAIRS = 325  # 26 choose 2


@njit(cache=True, nogil=True)
def seed(s):
    np.random.seed(s)


@njit(cache=True, nogil=True)
def _all_pairs():
    A = np.empty(N_PAIRS, dtype=np.int64)
    B = np.empty(N_PAIRS, dtype=np.int64)
    t = 0
    for a in range(26):
        for b in range(a + 1, 26):
            A[t] = a
            B[t] = b
            t += 1
    return A, B


@njit(cache=True, nogil=True, inline="always")
def _npairs(plug):
    c = 0
    for a in range(26):
        if plug[a] > a:
            c += 1
    return c


@njit(cache=True, nogil=True)
def _apply(plug, tmp, a, b, opt, max_pairs):
    """Write neighbour ``opt`` of ``plug`` for letters (a, b) into ``tmp``. False if invalid."""
    tmp[:] = plug
    pa = plug[a]
    pb = plug[b]
    if pa == b:  # a-b connected -> disconnect
        if opt:
            return False
        tmp[a] = a
        tmp[b] = b
        return True
    if pa == a and pb == b:  # both free -> connect
        if opt or _npairs(plug) >= max_pairs:
            return False
        tmp[a] = b
        tmp[b] = a
        return True
    if pb == b:  # a-x, b free
        x = pa
        if opt == 0:  # a-b, x free
            tmp[x] = x
            tmp[a] = b
            tmp[b] = a
        else:  # x-b, a free
            tmp[a] = a
            tmp[x] = b
            tmp[b] = x
        return True
    if pa == a:  # a free, b-y
        y = pb
        if opt == 0:
            tmp[y] = y
            tmp[a] = b
            tmp[b] = a
        else:
            tmp[b] = b
            tmp[y] = a
            tmp[a] = y
        return True
    x = pa  # a-x, b-y
    y = pb
    if opt == 0:
        tmp[a] = b
        tmp[b] = a
        tmp[x] = y
        tmp[y] = x
    else:
        tmp[a] = y
        tmp[y] = a
        tmp[b] = x
        tmp[x] = b
    return True


@njit(cache=True, nogil=True, inline="always")
def _eval_plug(table, plug, ct, buf, kind, tabs):
    for i in range(ct.shape[0]):
        buf[i] = plug[table[i, plug[ct[i]]]]
    return score_ints(buf, kind, tabs)


@njit(cache=True, nogil=True)
def random_plug(plug, k):
    for a in range(26):
        plug[a] = a
    perm = np.random.permutation(26)
    for j in range(k):
        a = perm[2 * j]
        b = perm[2 * j + 1]
        plug[a] = b
        plug[b] = a


# --------------------------------------------------------------------------
# Plugboard optimisers (rotor setting fixed -> scrambler table)
# --------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def hc_plug(table, ct, plug, kind, tabs, max_pairs, max_evals):
    """First-improvement hill climbing over the full pair neighbourhood.

    Sweeps all 325 pairs in random order until a sweep yields no improvement.
    Returns (fitness, evaluations).
    """
    buf = np.empty_like(ct)
    tmp = np.empty(26, dtype=np.int64)
    cand = np.empty(26, dtype=np.int64)
    A, B = _all_pairs()
    best = _eval_plug(table, plug, ct, buf, kind, tabs)
    evals = 1
    improved = True
    while improved and evals < max_evals:
        improved = False
        for t in np.random.permutation(N_PAIRS):
            a = A[t]
            b = B[t]
            local = best
            found = False
            for opt in range(2):
                if _apply(plug, tmp, a, b, opt, max_pairs):
                    s = _eval_plug(table, tmp, ct, buf, kind, tabs)
                    evals += 1
                    if s > local + 1e-12:
                        local = s
                        cand[:] = tmp
                        found = True
            if found:
                plug[:] = cand
                best = local
                improved = True
            if evals >= max_evals:
                break
    return best, evals


@njit(cache=True, nogil=True)
def sa_plug(table, ct, plug, kind, tabs, max_pairs, n_evals, t0, t1):
    """Simulated annealing with geometric cooling; ``plug`` returns the best state.

    Temperatures are in units of *total* log10-probability so the acceptance
    rule behaves the same across message lengths.
    """
    buf = np.empty_like(ct)
    tmp = np.empty(26, dtype=np.int64)
    best_plug = plug.copy()
    n = ct.shape[0]
    cur = _eval_plug(table, plug, ct, buf, kind, tabs)
    best = cur
    evals = 1
    guard = 0
    while evals < n_evals and guard < 4 * n_evals:
        guard += 1
        a = np.random.randint(26)
        b = np.random.randint(25)
        if b >= a:
            b += 1
        if not _apply(plug, tmp, a, b, np.random.randint(2), max_pairs):
            continue
        s = _eval_plug(table, tmp, ct, buf, kind, tabs)
        evals += 1
        temp = t0 * (t1 / t0) ** (evals / n_evals)
        d = (s - cur) * n
        if d >= 0.0 or np.random.random() < np.exp(d / temp):
            plug[:] = tmp
            cur = s
            if s > best:
                best = s
                best_plug[:] = plug
    plug[:] = best_plug
    return best, evals


@njit(cache=True, nogil=True)
def _crossover(pa, pb, child, max_pairs):
    for a in range(26):
        child[a] = a
    k = 0
    for a in np.random.permutation(26):  # ~half of parent A's pairs
        b = pa[a]
        if b > a and np.random.random() < 0.5 and k < max_pairs:
            child[a] = b
            child[b] = a
            k += 1
    for a in np.random.permutation(26):  # fill consistently from parent B
        b = pb[a]
        if b != a and child[a] == a and child[b] == b and k < max_pairs:
            child[a] = b
            child[b] = a
            k += 1


@njit(cache=True, nogil=True)
def _mutate(plug, tmp, max_pairs):
    for _ in range(20):
        a = np.random.randint(26)
        b = np.random.randint(25)
        if b >= a:
            b += 1
        if _apply(plug, tmp, a, b, np.random.randint(2), max_pairs):
            plug[:] = tmp
            return


@njit(cache=True, nogil=True)
def ga_plug(table, ct, plug, kind, tabs, max_pairs, n_evals, pop_size, p_mut):
    """Generational GA, tournament(3) selection, pair-preserving crossover, elitism 2."""
    buf = np.empty_like(ct)
    tmp = np.empty(26, dtype=np.int64)
    pop = np.empty((pop_size, 26), dtype=np.int64)
    nxt = np.empty((pop_size, 26), dtype=np.int64)
    fit = np.empty(pop_size)
    nfit = np.empty(pop_size)
    pop[0] = plug
    for i in range(1, pop_size):
        random_plug(pop[i], np.random.randint(max_pairs + 1))
    for i in range(pop_size):
        fit[i] = _eval_plug(table, pop[i], ct, buf, kind, tabs)
    evals = pop_size
    while evals + pop_size <= n_evals:
        order = np.argsort(-fit)
        nxt[0] = pop[order[0]]
        nxt[1] = pop[order[1]]
        nfit[0] = fit[order[0]]
        nfit[1] = fit[order[1]]
        for i in range(2, pop_size):
            w = [0, 0]
            for side in range(2):
                bi = np.random.randint(pop_size)
                for _ in range(2):
                    c = np.random.randint(pop_size)
                    if fit[c] > fit[bi]:
                        bi = c
                w[side] = bi
            _crossover(pop[w[0]], pop[w[1]], nxt[i], max_pairs)
            while np.random.random() < p_mut:
                _mutate(nxt[i], tmp, max_pairs)
            nfit[i] = _eval_plug(table, nxt[i], ct, buf, kind, tabs)
        evals += pop_size - 2
        pop, nxt = nxt, pop
        fit, nfit = nfit, fit
    b = np.argmax(fit)
    plug[:] = pop[b]
    return fit[b], evals


# --------------------------------------------------------------------------
# Rotor-level operators
# --------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def screen_order(rot, ring, refl, ct, k, top_s, top_p):
    """Score all 26^3 start positions of one rotor order by IoC (empty plugboard).

    Keeps the ``k`` best in ``top_s``/``top_p``. Returns (sum, sum of squares)
    of all scores so the caller can z-normalise candidates.
    """
    buf = np.empty_like(ct)
    pos = np.empty(3, dtype=np.int64)
    top_s[:] = -1.0
    j = 0  # slot of the current minimum; only recomputed after a replacement
    s1 = 0.0
    s2 = 0.0
    tabs_dummy = (np.empty(1, np.float32), np.empty(1, np.float32), np.empty(1, np.float32), np.empty(1, np.float32))
    for pL in range(26):
        for pM in range(26):
            for pR in range(26):
                pos[0] = pL
                pos[1] = pM
                pos[2] = pR
                decrypt_noplug(rot, ring, pos, refl, ct, buf)
                s = score_ints(buf, IOC, tabs_dummy)
                s1 += s
                s2 += s * s
                if s > top_s[j]:
                    top_s[j] = s
                    top_p[j, 0] = pL
                    top_p[j, 1] = pM
                    top_p[j, 2] = pR
                    j = np.argmin(top_s)
    return s1, s2


@njit(cache=True, nogil=True)
def ring_search(key, ct, kind, tabs, tune_middle):
    """Try every turnover point of the right (and optionally middle) rotor.

    Ring and position move together so the wiring offset at the first letter
    is unchanged; only *when* the neighbouring rotor steps differs.
    """
    buf = np.empty_like(ct)
    trial = key.copy()
    best_key = key.copy()
    decrypt_direct(key, ct, buf)
    best = score_ints(buf, kind, tabs)
    evals = 1
    m_range = 26 if tune_middle else 1
    for dM in range(m_range):
        for dR in range(26):
            if dM == 0 and dR == 0:
                continue
            trial[:] = key
            trial[I_RING + 1] = (key[I_RING + 1] + dM) % 26
            trial[I_POS + 1] = (key[I_POS + 1] + dM) % 26
            trial[I_RING + 2] = (key[I_RING + 2] + dR) % 26
            trial[I_POS + 2] = (key[I_POS + 2] + dR) % 26
            decrypt_direct(trial, ct, buf)
            s = score_ints(buf, kind, tabs)
            evals += 1
            if s > best:
                best = s
                best_key[:] = trial
    key[:] = best_key
    return best, evals


# --------------------------------------------------------------------------
# Unstructured full-key baselines (direct decryption, no decomposition)
# --------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def _random_rotor_part(key, free_order, free_ring, free_pos):
    if free_order:
        perm = np.random.permutation(5)
        key[I_ROT:I_ROT + 3] = perm[:3]
    if free_ring:
        key[I_RING + 1] = np.random.randint(26)
        key[I_RING + 2] = np.random.randint(26)
    if free_pos:
        for j in range(3):
            key[I_POS + j] = np.random.randint(26)


@njit(cache=True, nogil=True)
def _mutate_rotor(key, free_order, free_ring, free_pos):
    choices = np.empty(3, dtype=np.int64)
    m = 0
    if free_order:
        choices[m] = 0
        m += 1
    if free_ring:
        choices[m] = 1
        m += 1
    if free_pos:
        choices[m] = 2
        m += 1
    c = choices[np.random.randint(m)]
    if c == 0:
        j = np.random.randint(3)
        if np.random.random() < 0.5:  # swap two slots
            k = (j + 1 + np.random.randint(2)) % 3
            t = key[I_ROT + j]
            key[I_ROT + j] = key[I_ROT + k]
            key[I_ROT + k] = t
        else:  # replace with an unused wheel
            while True:
                w = np.random.randint(5)
                if w != key[I_ROT] and w != key[I_ROT + 1] and w != key[I_ROT + 2]:
                    key[I_ROT + j] = w
                    break
    elif c == 1:
        key[I_RING + 1 + np.random.randint(2)] = np.random.randint(26)
    else:
        key[I_POS + np.random.randint(3)] = np.random.randint(26)


@njit(cache=True, nogil=True)
def random_search(key, ct, kind, tabs, max_pairs, n_evals, free_order, free_ring, free_pos):
    """Uniform random keys over the unknown components; ``key`` returns the best."""
    buf = np.empty_like(ct)
    trial = key.copy()
    best = -1e9
    best_key = key.copy()
    for _ in range(n_evals):
        _random_rotor_part(trial, free_order, free_ring, free_pos)
        random_plug(trial[I_PLUG:], np.random.randint(max_pairs + 1))
        decrypt_direct(trial, ct, buf)
        s = score_ints(buf, kind, tabs)
        if s > best:
            best = s
            best_key[:] = trial
    key[:] = best_key
    return best, n_evals


@njit(cache=True, nogil=True)
def sa_full(key, ct, kind, tabs, max_pairs, n_evals, t0, t1, p_rotor, free_order, free_ring, free_pos):
    """Simulated annealing over the whole key from a random start."""
    buf = np.empty_like(ct)
    tmp = np.empty(26, dtype=np.int64)
    n = ct.shape[0]
    any_free = free_order or free_ring or free_pos
    _random_rotor_part(key, free_order, free_ring, free_pos)
    random_plug(key[I_PLUG:], np.random.randint(max_pairs + 1))
    decrypt_direct(key, ct, buf)
    cur = score_ints(buf, kind, tabs)
    best = cur
    best_key = key.copy()
    trial = key.copy()
    evals = 1
    while evals < n_evals:
        trial[:] = key
        if any_free and np.random.random() < p_rotor:
            _mutate_rotor(trial, free_order, free_ring, free_pos)
        else:
            _mutate(trial[I_PLUG:], tmp, max_pairs)
        decrypt_direct(trial, ct, buf)
        s = score_ints(buf, kind, tabs)
        evals += 1
        temp = t0 * (t1 / t0) ** (evals / n_evals)
        d = (s - cur) * n
        if d >= 0.0 or np.random.random() < np.exp(d / temp):
            key[:] = trial
            cur = s
            if s > best:
                best = s
                best_key[:] = key
    key[:] = best_key
    return best, evals


@njit(cache=True, nogil=True)
def ga_full(key, ct, kind, tabs, max_pairs, n_evals, pop_size, p_mut, free_order, free_ring, free_pos):
    """Generational GA over whole keys; rotor part inherited per field."""
    buf = np.empty_like(ct)
    tmp = np.empty(26, dtype=np.int64)
    L = key.shape[0]
    pop = np.empty((pop_size, L), dtype=np.int64)
    nxt = np.empty((pop_size, L), dtype=np.int64)
    fit = np.empty(pop_size)
    nfit = np.empty(pop_size)
    any_free = free_order or free_ring or free_pos
    for i in range(pop_size):
        pop[i] = key
        _random_rotor_part(pop[i], free_order, free_ring, free_pos)
        random_plug(pop[i, I_PLUG:], np.random.randint(max_pairs + 1))
        decrypt_direct(pop[i], ct, buf)
        fit[i] = score_ints(buf, kind, tabs)
    evals = pop_size
    while evals + pop_size <= n_evals:
        order = np.argsort(-fit)
        nxt[0] = pop[order[0]]
        nxt[1] = pop[order[1]]
        nfit[0] = fit[order[0]]
        nfit[1] = fit[order[1]]
        for i in range(2, pop_size):
            w = [0, 0]
            for side in range(2):
                bi = np.random.randint(pop_size)
                for _ in range(2):
                    c = np.random.randint(pop_size)
                    if fit[c] > fit[bi]:
                        bi = c
                w[side] = bi
            pa = pop[w[0]]
            pb = pop[w[1]]
            nxt[i, :I_PLUG] = pa[:I_PLUG]
            if np.random.random() < 0.5:  # rotor order travels as a unit
                nxt[i, I_ROT:I_ROT + 3] = pb[I_ROT:I_ROT + 3]
            for j in range(I_RING, I_PLUG):
                if np.random.random() < 0.5:
                    nxt[i, j] = pb[j]
            _crossover(pa[I_PLUG:], pb[I_PLUG:], nxt[i, I_PLUG:], max_pairs)
            while np.random.random() < p_mut:
                if any_free and np.random.random() < 0.3:
                    _mutate_rotor(nxt[i], free_order, free_ring, free_pos)
                else:
                    _mutate(nxt[i, I_PLUG:], tmp, max_pairs)
            decrypt_direct(nxt[i], ct, buf)
            nfit[i] = score_ints(buf, kind, tabs)
        evals += pop_size - 2
        pop, nxt = nxt, pop
        fit, nfit = nfit, fit
    b = np.argmax(fit)
    key[:] = pop[b]
    return fit[b], evals


@njit(cache=True, nogil=True)
def brute_range(key, ct, kind, tabs, orders, start, count, free_order, free_ring, free_pos):
    """Exhaustively score rotor settings ``start .. start+count`` with an empty plugboard.

    Index layout (least significant first): start position (26^3 if free),
    middle+right ring (26^2 if free), rotor order (60 if free). The plugboard
    is never searched: 1.5e14 pairings per setting is exactly why brute force
    is the uninformed reference point. ``key`` returns the best setting.
    Returns (best fitness, evaluations, space size).
    """
    n_pos = 17576 if free_pos else 1
    n_ring = 676 if free_ring else 1
    n_ord = orders.shape[0] if free_order else 1
    space = n_pos * n_ring * n_ord
    buf = np.empty_like(ct)
    trial = key.copy()
    best_key = key.copy()
    best = -1e9
    end = min(start + count, space)
    for idx in range(start, end):
        r = idx
        if free_pos:
            p = r % n_pos
            trial[I_POS] = p // 676
            trial[I_POS + 1] = (p // 26) % 26
            trial[I_POS + 2] = p % 26
        r //= n_pos
        if free_ring:
            g = r % n_ring
            trial[I_RING + 1] = g // 26
            trial[I_RING + 2] = g % 26
        r //= n_ring
        if free_order:
            trial[I_ROT:I_ROT + 3] = orders[r]
        decrypt_direct(trial, ct, buf)
        s = score_ints(buf, kind, tabs)
        if s > best:
            best = s
            best_key[:] = trial
    key[:] = best_key
    return best, end - start, space
