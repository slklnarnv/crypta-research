"""Bounded ciphertext-only attack on U-534 message P1030680 (Thetis net).

Demonstration scale: samples random rotor configurations (wheel order,
Greek wheel + offset, fast ring, start windows) and hill-climbs the
plugboard with German trigram fitness. The full space is ~8.1e9 configs;
this script covers a seeded sample. Seeded and resumable via --trials.

Usage:
    python -m crypta.attacks.p1030680 --trials 20000
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from ..enigma.m4 import (
    BWDS_GREEK,
    BWDS_MOV,
    FWDS_GREEK,
    FWDS_MOV,
    NOTCH_MOV,
)
from ..enigma.wiring import REFL_M4, to_ints, to_text
from ..scoring.german import build_german_tables
from ..scoring.ngram import score_ints

CT = ("JCRSAJTGSJEYEXYKKZZSHVUOCTRFRCRPFVYPLKPPLGRHVVBBTBRSXSWXGGTYTVKQNGSCHVGF")
ORDERS = [(a, b, c) for a in range(8) for b in range(8) for c in range(8)
          if len({a, b, c}) == 3]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20000)
    ap.add_argument("--steps", type=int, default=8, help="HC mutation steps per config")
    ap.add_argument("--seed", type=int, default=19450501)
    args = ap.parse_args(argv)

    tabs, eng, rnd = build_german_tables()
    ct = to_ints(CT)
    n = ct.shape[0]
    print(f"P1030680: {n} letters | German trigram anchor {eng[3]:.3f}, random {rnd[3]:.3f}")
    rng = np.random.default_rng(args.seed)
    plug_ident = np.arange(26)
    best = (-99.0, "")

    t0 = time.perf_counter()
    for trial in range(args.trials):
        order = ORDERS[rng.integers(336)]
        greek = int(rng.integers(2))
        gring = int(rng.integers(26))
        rring = int(rng.integers(26))
        pL, pM, pR = (int(rng.integers(26)) for _ in range(3))
        sL, sM, sR = pL % 26, pM % 26, (pR - rring) % 26
        q1, q2, q3 = pL, pM, pR
        nL, nM, nF = NOTCH_MOV[order[0]], NOTCH_MOV[order[1]], NOTCH_MOV[order[2]]

        plug = np.arange(26)
        buf = np.empty(n, dtype=np.int64)

        def dec_score(pl):
            qq1, qq2, qq3, ssl, ssm, ssr = q1, q2, q3, sL, sM, sR
            for t in range(n):
                c = int(ct[t])
                c = int(FWDS_MOV[order[2], ssr, c])
                c = int(FWDS_MOV[order[1], ssm, c])
                c = int(FWDS_MOV[order[0], ssl, c])
                c = int(FWDS_GREEK[greek, gring, c])
                c = int(REFL_M4[0, c])
                c = int(BWDS_GREEK[greek, gring, c])
                c = int(BWDS_MOV[order[0], ssl, c])
                c = int(BWDS_MOV[order[1], ssm, c])
                c = int(BWDS_MOV[order[2], ssr, c])
                buf[t] = pl[c]
                if qq2 == nM[0] or qq2 == nM[1]:
                    qq1 = (qq1 + 1) % 26
                    qq2 = (qq2 + 1) % 26
                    ssl = qq1 % 26
                    ssm = qq2 % 26
                elif qq3 == nF[0] or qq3 == nF[1]:
                    qq2 = (qq2 + 1) % 26
                    ssm = qq2 % 26
                qq3 = (qq3 + 1) % 26
                ssr = qq3 % 26
            return float(score_ints(buf, 3, tabs)), buf

        s, buf = dec_score(plug)
        for _ in range(args.steps):
            a = int(rng.integers(26))
            b = int(rng.integers(26))
            if a == b:
                continue
            tmp = plug.copy()
            tmp[a], tmp[b] = plug[b], plug[a]
            s2, buf2 = dec_score(tmp)
            if s2 > s:
                s, buf, plug = s2, buf2, tmp
        if s > best[0]:
            best = (s, to_text(buf))
            print(f"[{trial + 1}] new best {s:.3f}: {best[1][:48]}")
        if (trial + 1) % 5000 == 0:
            el = time.perf_counter() - t0
            print(f"[{trial + 1}/{args.trials}] {el:.0f}s | best {best[0]:.3f}")

    el = time.perf_counter() - t0
    print(f"done: {args.trials} configs in {el:.0f}s | best {best[0]:.3f}")
    print(f"best candidate: {best[1]}")
    print(f"verdict: {'possible German' if best[0] > eng[3] - 0.15 else 'no break (expected - see docs)'}")


if __name__ == "__main__":
    main()
