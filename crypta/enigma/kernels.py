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


# --------------------------------------------------------------------------
# Enigma M4 kernels (see crypta/enigma/m4.py for the 48-int key layout)
# --------------------------------------------------------------------------


@njit(cache=True, nogil=True, inline="always")
def _step4(pG, pL, pM, pR, nL, nM):
    # Greek wheel pG never steps; pL/pM/pR = slow/middle/fast. Moving wheels
    # VI-VIII carry two notches each (rows of NOTCH_MOV in m4.py), passed in
    # as nL = notches of the slow wheel, nM = notches of the middle wheel.
    if pM == nL[0] or pM == nL[1]:  # double step
        pL = (pL + 1) % 26
        pM = (pM + 1) % 26
    elif pR == nM[0] or pR == nM[1]:
        pM = (pM + 1) % 26
    pR = (pR + 1) % 26
    return pG, pL, pM, pR


@njit(cache=True, nogil=True)
def decrypt_direct_m4(key, ct, out):
    """Decrypt M4 ``ct`` (int64[n]) under the 48-int ``key`` into ``out``."""
    rG = key[0]
    rL, rM, rR = key[1], key[2], key[3]
    gG, gL, gM, gR = key[4], key[5], key[6], key[7]
    pG, pL, pM, pR = key[8], key[9], key[10], key[11]
    refl = REFL_M4[key[12]]
    nL = NOTCH_MOV[rL]
    nM = NOTCH_MOV[rM]
    for i in range(ct.shape[0]):
        pG, pL, pM, pR = _step4(pG, pL, pM, pR, nL, nM)
        sG = (pG - gG + 26) % 26
        sL = (pL - gL + 26) % 26
        sM = (pM - gM + 26) % 26
        sR = (pR - gR + 26) % 26
        c = key[16 + ct[i]]
        c = FWDS_M4[rR, sR, c]
        c = FWDS_M4[rM, sM, c]
        c = FWDS_M4[rL, sL, c]
        c = FWDS_M4[rG, sG, c]
        c = refl[c]
        c = BWDS_M4[rG, sG, c]
        c = BWDS_M4[rL, sL, c]
        c = BWDS_M4[rM, sM, c]
        c = BWDS_M4[rR, sR, c]
        out[i] = key[16 + c]
    return pG, pL, pM, pR


@njit(cache=True, nogil=True)
def scrambler_table_m4(key, n, table):
    """Fill ``table[i, x]`` with the four-wheel scrambler image of ``x`` at index i."""
    rG = key[0]
    rL, rM, rR = key[1], key[2], key[3]
    gG, gL, gM, gR = key[4], key[5], key[6], key[7]
    pG, pL, pM, pR = key[8], key[9], key[10], key[11]
    refl = REFL_M4[key[12]]
    nL = NOTCH_MOV[rL]
    nM = NOTCH_MOV[rM]
    for i in range(n):
        pG, pL, pM, pR = _step4(pG, pL, pM, pR, nL, nM)
        sG = (pG - gG + 26) % 26
        sL = (pL - gL + 26) % 26
        sM = (pM - gM + 26) % 26
        sR = (pR - gR + 26) % 26
        for x in range(26):
            c = FWDS_M4[rR, sR, x]
            c = FWDS_M4[rM, sM, c]
            c = FWDS_M4[rL, sL, c]
            c = FWDS_M4[rG, sG, c]
            c = refl[c]
            c = BWDS_M4[rG, sG, c]
            c = BWDS_M4[rL, sL, c]
            c = BWDS_M4[rM, sM, c]
            table[i, x] = BWDS_M4[rR, sR, c]
    return pG, pL, pM, pR
