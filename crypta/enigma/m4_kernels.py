"""Compiled Enigma M4 kernels (48-int key layout - see crypta/enigma/m4.py)."""

from __future__ import annotations

import numpy as np
from numba import njit

from .m4 import NOTCH_MOV, BWDS_GREEK, BWDS_MOV, FWDS_GREEK, FWDS_MOV
from .wiring import REFL_M4


@njit(cache=True, nogil=True, inline='always')
def _step4(pG, pL, pM, pR, nM, nF):
    # Greek wheel pG never steps; pL/pM/pR = slow/middle/fast. nM = notch
    # row of the middle wheel (double step), nF = notch row of the fast
    # wheel (middle step). Wheels VI-VIII notch at both M and Z.
    if pM == nM[0] or pM == nM[1]:  # double step
        pL = (pL + 1) % 26
        pM = (pM + 1) % 26
    elif pR == nF[0] or pR == nF[1]:
        pM = (pM + 1) % 26
    pR = (pR + 1) % 26
    return pG, pL, pM, pR


@njit(cache=True, nogil=True)
def decrypt_direct_m4(key, ct, out):
    """Decrypt M4 ct (int64[n]) under the 48-int key into out."""
    rG = key[0]
    rG = key[0]
    rL, rM, rR = key[1], key[2], key[3]
    gG, gL, gM, gR = key[4], key[5], key[6], key[7]
    pG, pL, pM, pR = key[8], key[9], key[10], key[11]
    refl = REFL_M4[key[12]]
    nM = NOTCH_MOV[rM]
    nF = NOTCH_MOV[rR]
    for i in range(ct.shape[0]):
        pG, pL, pM, pR = _step4(pG, pL, pM, pR, nM, nF)
        sR = (pR - gR + 26) % 26
        sM = (pM - gM + 26) % 26
        sL = (pL - gL + 26) % 26
        sG = (pG - gG + 26) % 26
        c = key[16 + ct[i]]
        c = FWDS_MOV[rR, sR, c]
        c = FWDS_MOV[rM, sM, c]
        c = FWDS_MOV[rL, sL, c]
        c = FWDS_GREEK[rG, sG, c]
        c = refl[c]
        c = BWDS_GREEK[rG, sG, c]
        c = BWDS_MOV[rL, sL, c]
        c = BWDS_MOV[rM, sM, c]
        c = BWDS_MOV[rR, sR, c]
        out[i] = key[16 + c]


@njit(cache=True, nogil=True)
def scrambler_table_m4(key, n, table):
    """Fill table[i, x] with the four-wheel scrambler image of x at index i."""
    rG = key[0]
    rG = key[0]
    rL, rM, rR = key[1], key[2], key[3]
    gG, gL, gM, gR = key[4], key[5], key[6], key[7]
    pG, pL, pM, pR = key[8], key[9], key[10], key[11]
    refl = REFL_M4[key[12]]
    nM = NOTCH_MOV[rM]
    nF = NOTCH_MOV[rR]
    for i in range(n):
        pG, pL, pM, pR = _step4(pG, pL, pM, pR, nM, nF)
        sR = (pR - gR + 26) % 26
        sM = (pM - gM + 26) % 26
        sL = (pL - gL + 26) % 26
        sG = (pG - gG + 26) % 26
        for x in range(26):
            c = x
            c = FWDS_MOV[rR, sR, c]
            c = FWDS_MOV[rM, sM, c]
            c = FWDS_MOV[rL, sL, c]
            c = FWDS_GREEK[rG, sG, c]
            c = refl[c]
            c = BWDS_GREEK[rG, sG, c]
            c = BWDS_MOV[rL, sL, c]
            c = BWDS_MOV[rM, sM, c]
            c = BWDS_MOV[rR, sR, c]
            table[i, x] = c
