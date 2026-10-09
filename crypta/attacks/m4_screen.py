"""M4 ciphertext-only screening: IoC over all rotor windows per config.

Rings stay explicit: turnover checks compare window letters against notch
letters (ring-independent), while wiring offsets are window - ring. The
Greek offset sG folds Greek ring + Greek position (that wheel never steps).
"""

from __future__ import annotations

import numpy as np
from numba import njit

from ..enigma.m4 import NOTCH_MOV, BWDS_GREEK, BWDS_MOV, FWDS_GREEK, FWDS_MOV
from ..enigma.wiring import REFL_M4


@njit(cache=True, nogil=True)
def screen_config_kernel(rG, rL, rM, rR, sG, gL, gM, gR, refl_idx, ct, k):
    """IoC-screen all 26^3 start windows of one config; keep top k.

    rL/rM/rR wiring rows (0=I ... 7=VIII); rG Greek wheel (0=Beta, 1=Gamma);
    sG folded Greek offset; gL/gM/gR rings of the moving wheels.
    """
    n = ct.shape[0]
    counts = np.zeros(26, dtype=np.int64)
    nL = NOTCH_MOV[rL]
    nM = NOTCH_MOV[rM]
    nF = NOTCH_MOV[rR]
    top_s = np.full(k, -1.0)
    top_p = np.zeros((k, 3), dtype=np.int64)
    for pL in range(26):
        sL = (pL - gL + 26) % 26
        for pM in range(26):
            sM = (pM - gM + 26) % 26
            for pR in range(26):
                sR = (pR - gR + 26) % 26
                q1 = pL
                q2 = pM
                q3 = pR
                for t in range(n):
                    c = ct[t]
                    c = FWDS_MOV[rR, sR, c]
                    c = FWDS_MOV[rM, sM, c]
                    c = FWDS_MOV[rL, sL, c]
                    c = FWDS_GREEK[rG, sG, c]
                    c = REFL_M4[refl_idx, c]
                    c = BWDS_GREEK[rG, sG, c]
                    c = BWDS_MOV[rL, sL, c]
                    c = BWDS_MOV[rM, sM, c]
                    c = BWDS_MOV[rR, sR, c]
                    counts[c] += 1
                    if q2 == nM[0] or q2 == nM[1]:
                        q1 = (q1 + 1) % 26
                        q2 = (q2 + 1) % 26
                        sL = (q1 - gL + 26) % 26
                        sM = (q2 - gM + 26) % 26
                    elif q3 == nF[0] or q3 == nF[1]:
                        q2 = (q2 + 1) % 26
                        sM = (q2 - gM + 26) % 26
                    q3 = (q3 + 1) % 26
                    sR = (q3 - gR + 26) % 26
                s_tot = 0
                for a in range(26):
                    s_tot += counts[a] * (counts[a] - 1)
                ioc = s_tot / (n * (n - 1.0))
                j = 0
                for t2 in range(k):
                    if top_s[t2] < top_s[j]:
                        j = t2
                if ioc > top_s[j]:
                    top_s[j] = ioc
                    top_p[j, 0] = pL
                    top_p[j, 1] = pM
                    top_p[j, 2] = pR
                for a in range(26):
                    counts[a] = 0
    return top_s, top_p


def screen_config(greek, gring, order, ct, refl_idx, rings=(0, 0, 0), k=3000):
    """order = (slow, middle, fast) wiring rows; rings = their ring settings.

    gring folds the Greek ring + position offset (the Greek wheel never
    steps, so only its offset matters). Returns (top_s, top_windows).
    """
    return screen_config_kernel(greek, order[0], order[1], order[2], gring,
                                rings[0], rings[1], rings[2], refl_idx,
                                np.ascontiguousarray(ct), k)
