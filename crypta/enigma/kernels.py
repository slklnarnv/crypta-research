"""Numba-compiled Enigma kernels — the hot loop of every attack.

Two decryption paths exist because attacks change keys in two very different
ways:

* ``decrypt_direct`` walks the full signal path for every letter. Used when the
  *rotor* part of the key changes (order, rings, positions).
* ``scrambler_table`` precomputes, for one rotor setting, the 26-letter
  permutation ``S_i`` the rotors + reflector implement at every message index
  ``i``. A plaintext is then ``p_i = P[S_i[P[c_i]]]`` for plugboard ``P``,
  i.e. three lookups per letter. Plugboard search (thousands of evaluations
  per rotor setting) runs entirely on this table.

All kernels are ``nogil`` so the API can race several solvers on threads.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .machine import I_PLUG, I_POS, I_REFL, I_RING, I_ROT
from .wiring import BWDS, FWDS, NOTCH, REFL


@njit(cache=True, nogil=True, inline="always")
def _step(pL, pM, pR, nM, nR):
    if pM == nM:  # double step
        pL = (pL + 1) % 26
        pM = (pM + 1) % 26
    elif pR == nR:
        pM = (pM + 1) % 26
    pR = (pR + 1) % 26
    return pL, pM, pR


@njit(cache=True, nogil=True)
def decrypt_direct(key, ct, out):
    """Decrypt ``ct`` (int64[n]) under full ``key`` into ``out``."""
    rL, rM, rR = key[I_ROT], key[I_ROT + 1], key[I_ROT + 2]
    gL, gM, gR = key[I_RING], key[I_RING + 1], key[I_RING + 2]
    pL, pM, pR = key[I_POS], key[I_POS + 1], key[I_POS + 2]
    refl = REFL[key[I_REFL]]
    nM, nR = NOTCH[rM], NOTCH[rR]
    for i in range(ct.shape[0]):
        pL, pM, pR = _step(pL, pM, pR, nM, nR)
        sL = (pL - gL + 26) % 26
        sM = (pM - gM + 26) % 26
        sR = (pR - gR + 26) % 26
        c = key[I_PLUG + ct[i]]
        c = FWDS[rR, sR, c]
        c = FWDS[rM, sM, c]
        c = FWDS[rL, sL, c]
        c = refl[c]
        c = BWDS[rL, sL, c]
        c = BWDS[rM, sM, c]
        c = BWDS[rR, sR, c]
        out[i] = key[I_PLUG + c]


@njit(cache=True, nogil=True)
def decrypt_noplug(rot, ring, pos, refl_idx, ct, out):
    """Decrypt with an empty plugboard — the rotor-screening primitive."""
    rL, rM, rR = rot[0], rot[1], rot[2]
    gL, gM, gR = ring[0], ring[1], ring[2]
    pL, pM, pR = pos[0], pos[1], pos[2]
    refl = REFL[refl_idx]
    nM, nR = NOTCH[rM], NOTCH[rR]
    for i in range(ct.shape[0]):
        pL, pM, pR = _step(pL, pM, pR, nM, nR)
        sL = (pL - gL + 26) % 26
        sM = (pM - gM + 26) % 26
        sR = (pR - gR + 26) % 26
        c = FWDS[rR, sR, ct[i]]
        c = FWDS[rM, sM, c]
        c = FWDS[rL, sL, c]
        c = refl[c]
        c = BWDS[rL, sL, c]
        c = BWDS[rM, sM, c]
        out[i] = BWDS[rR, sR, c]


@njit(cache=True, nogil=True)
def scrambler_table(key, n, table):
    """Fill ``table[i, x]`` = rotor/reflector image of ``x`` at index ``i``."""
    rL, rM, rR = key[I_ROT], key[I_ROT + 1], key[I_ROT + 2]
    gL, gM, gR = key[I_RING], key[I_RING + 1], key[I_RING + 2]
    pL, pM, pR = key[I_POS], key[I_POS + 1], key[I_POS + 2]
    refl = REFL[key[I_REFL]]
    nM, nR = NOTCH[rM], NOTCH[rR]
    for i in range(n):
        pL, pM, pR = _step(pL, pM, pR, nM, nR)
        sL = (pL - gL + 26) % 26
        sM = (pM - gM + 26) % 26
        sR = (pR - gR + 26) % 26
        for x in range(26):
            c = FWDS[rR, sR, x]
            c = FWDS[rM, sM, c]
            c = FWDS[rL, sL, c]
            c = refl[c]
            c = BWDS[rL, sL, c]
            c = BWDS[rM, sM, c]
            table[i, x] = BWDS[rR, sR, c]


@njit(cache=True, nogil=True, inline="always")
def decrypt_table(table, plug, ct, out):
    for i in range(ct.shape[0]):
        out[i] = plug[table[i, plug[ct[i]]]]


def decrypt(key: np.ndarray, ct: np.ndarray) -> np.ndarray:
    out = np.empty_like(ct)
    decrypt_direct(key, ct, out)
    return out
