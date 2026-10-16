"""Diagnostic studies for the v2 attack engine.

``phase_study`` quantifies the failure modes of the v1 screening stage on
seeded tier-2 instances (rotor order and rings known, start positions and
plugboard unknown). The v1 pool keeps candidates on the *window* triple; the
decryption is determined by the *offset* triple ``s_i = (pos_i - ring_i) mod
26``, and the true key's offset-equivalent (rings pinned to A) is what
refinement actually needs. The study measures:

1. **Raw IoC rank** of the offset-equivalent candidate c* in the 17,576-way
   ranking (v1 screening uses the full-message empty-plug IoC).
2. **Turnover seams**: c* decrypts with the true first-letter wiring but the
   wrong *phase* (when the middle rotor steps); accuracy under the true
   plugboard measures the damage, and the 26-way right / 676-way right-middle
   phase scan measures the repair.
3. **Deep ranking**: rank of c* after a staged (IoC -> bigram) plugboard climb
   on the message prefix (``crypta.search.deep``), plus end-to-end accuracy of
   the deep operator (prefix climb -> phase scan -> staged trigram reclimb)
   on the top candidates.

Output: ``results/phase_study.json`` + a printed summary.

Usage:
    python -m crypta.bench.diagnose --lengths 150 250 400 --seeds 6
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from ..enigma.kernels import decrypt
from ..scoring.ngram import BI, IOC, TRI, default_model
from ..search import deep, ops
from .instances import make_instance
from .runner import RESULTS_DIR


def _flat(pos) -> int:
    return int((pos[0] * 26 + pos[1]) * 26 + pos[2])


def _all_positions() -> np.ndarray:
    idx = np.arange(26 ** 3, dtype=np.int64)
    return np.stack([idx // 676, (idx // 26) % 26, idx % 26], axis=1)


def _key_with_plug(key36: np.ndarray, plug: np.ndarray) -> np.ndarray:
    k = key36.copy()
    k[10:] = plug
    return k


def _staged_full_climb(rot, ring, refl, ct, pos, plug, tabs, max_pairs, budget,
                       kinds=(IOC, BI, TRI)) -> tuple[float, np.ndarray, int]:
    """Staged hill climb on the full message for one candidate setting."""
    key = deep.key_from_parts(rot, ring, pos)
    table = np.empty((ct.shape[0], 26), dtype=np.int64)
    from ..enigma.kernels import scrambler_table

    scrambler_table(key, ct.shape[0], table)
    share = max(budget // len(kinds), 1)
    total = 0
    score = None
    for k in kinds:
        score, e = ops.hc_plug(table, ct, plug, k, tabs, max_pairs, share)
        total += e
    return float(score), plug, total


def study_instance(length: int, plugs: int, seed: int, prefix: int = 128,
                   probe_evals: int = 400, stage3_top: int = 60,
                   reclimb: int = 8_000) -> dict:
    inst = make_instance("test", 2, length, plugs, seed)
    key = inst.key
    rot = key[:3].copy()
    ring_true = key[3:6].copy()
    pos_true = key[6:9].copy()
    ct = inst.ciphertext
    pt = inst.plaintext
    n = int(ct.shape[0])
    model = default_model()
    tabs = model.tabs
    ring0 = np.zeros(3, dtype=np.int64)
    plug_true = key[10:].copy()

    # offset-equivalent candidate: rings pinned to A, offsets as positions
    offsets = (pos_true - ring_true) % 26
    c_star_pos = offsets.copy()
    idx_true = _flat(pos_true)
    idx_cstar = _flat(c_star_pos)

    t0 = time.perf_counter()

    # ---- 1. raw IoC screen (v1 stage) --------------------------------------
    raw = np.empty(26 ** 3, dtype=np.float64)
    deep.screen_all(rot, ring0, 0, ct, IOC, tabs, raw)
    raw_rank_cstar = int((raw > raw[idx_cstar]).sum())
    raw_rank_true = int((raw > raw[idx_true]).sum())

    # ---- 2. seam damage of the offset-equivalent candidate ------------------
    k_cstar_trueplug = deep.key_from_parts(rot, ring0, c_star_pos, plug=plug_true)
    acc_cstar = float(np.mean(decrypt(k_cstar_trueplug, ct) == pt))

    # ---- 3. deep probe of every position on the prefix ----------------------
    positions = _all_positions()
    m = positions.shape[0]
    out_s = np.empty(m)
    out_plug = np.empty((m, 26), dtype=np.int64)
    out_e = np.empty(m, dtype=np.int64)
    ops.seed(seed)
    t1 = time.perf_counter()
    e1 = probe_evals // 3
    deep.probe_positions(rot, ring0, 0, ct, positions, min(n, prefix), plugs, tabs,
                         IOC, e1, BI, probe_evals - e1, 0, 0, 0,
                         out_s, out_plug, out_e)
    deep_seconds = time.perf_counter() - t1
    deep_rank_cstar = int((out_s > out_s[idx_cstar]).sum())
    deep_rank_true = int((out_s > out_s[idx_true]).sum())

    # ---- 4. the deep operator on the stage-2 leaders ------------------------
    top = np.argsort(-out_s)[:stage3_top]
    staged: list[dict] = []
    for rank, idx in enumerate(top):
        pos = np.array([idx // 676, (idx // 26) % 26, idx % 26], dtype=np.int64)
        plug = np.arange(26, dtype=np.int64)
        k_out = np.empty(36, dtype=np.int64)
        score = np.empty(1)
        evals = np.empty(1, dtype=np.int64)
        deep.deep_score_key(rot, ring0, 0, ct, pos, plugs, tabs, min(n, prefix),
                            False, probe_evals, reclimb, plug, k_out, score, evals)
        acc = float(np.mean(decrypt(_key_with_plug(k_out, plug), ct) == pt))
        staged.append({"rank2": rank, "pos": pos.tolist(), "score": float(score[0]),
                       "acc": acc, "evals": int(evals[0])})
    order3 = sorted(range(len(staged)), key=lambda j: -staged[j]["score"])
    cstar_stage3 = None
    for j in order3:
        if _flat(staged[j]["pos"]) == idx_cstar:
            cstar_stage3 = {"rank3": int(order3.index(j)), "score": staged[j]["score"],
                            "acc": staged[j]["acc"], "evals": staged[j]["evals"]}

    # ---- 5. controls --------------------------------------------------------
    # (i) c* with a staged full climb but no phase scan
    plug = out_plug[idx_cstar].copy()
    s_no_scan, plug_ns, _ = _staged_full_climb(rot, ring0, 0, ct, c_star_pos, plug,
                                               tabs, plugs, reclimb)
    acc_no_scan = float(np.mean(decrypt(_key_with_plug(
        deep.key_from_parts(rot, ring0, c_star_pos), plug), ct) == pt))

    # (ii) c* with the full deep operator (phase scan right only / both)
    acc_scan = {}
    for warp in (False, True):
        plug = np.arange(26, dtype=np.int64)
        k_out = np.empty(36, dtype=np.int64)
        score = np.empty(1)
        evals = np.empty(1, dtype=np.int64)
        deep.deep_score_key(rot, ring0, 0, ct, c_star_pos, plugs, tabs, min(n, prefix),
                            warp, probe_evals, reclimb, plug, k_out, score, evals)
        acc_scan["both" if warp else "right"] = float(np.mean(decrypt(_key_with_plug(k_out, plug), ct) == pt))

    # (iii) ceiling: staged full climb on the exact true key from empty
    plug = np.arange(26, dtype=np.int64)
    _, plug_ceiling, _ = _staged_full_climb(rot, ring_true, 0, ct, pos_true, plug,
                                            tabs, plugs, reclimb)
    acc_ceiling = float(np.mean(decrypt(_key_with_plug(
        deep.key_from_parts(rot, ring_true, pos_true), plug_ceiling), ct) == pt))

    return {
        "length": length, "plugs": plugs, "seed": seed,
        "raw_rank_cstar": raw_rank_cstar, "raw_rank_true": raw_rank_true,
        "acc_cstar_trueplug": round(acc_cstar, 4),
        "deep_rank_cstar": deep_rank_cstar, "deep_rank_true": deep_rank_true,
        "deep_evals_cstar": int(out_e[idx_cstar]),
        "stage3_top_solved": int(sum(1 for e in staged if e["acc"] >= 0.9)),
        "stage3_best_acc": float(max((e["acc"] for e in staged), default=0.0)),
        "stage3_cstar": cstar_stage3,
        "acc_cstar_no_scan": round(acc_no_scan, 4),
        "acc_cstar_scan_right": round(acc_scan["right"], 4),
        "acc_cstar_scan_both": round(acc_scan["both"], 4),
        "acc_ceiling": round(acc_ceiling, 4),
        "probe_seconds": round(deep_seconds, 2), "seconds": round(time.perf_counter() - t0, 2),
    }


def phase_study(lengths=(150, 250, 400), plugs=10, seeds=6, jobs=8, logs=print) -> list[dict]:
    from ..parallel import process_pool

    tasks = [(n, plugs, s) for n in lengths for s in range(seeds)]
    rows: list[dict] = []
    with process_pool(jobs) as pool:
        futs = [pool.submit(study_instance, *t) for t in tasks]
        for fut in futs:
            row = fut.result()
            rows.append(row)
            cs = row["stage3_cstar"]
            logs(f"[{len(rows)}/{len(tasks)}] n={row['length']} s={row['seed']}: "
                 f"raw c*={row['raw_rank_cstar']:>6,} deep c*={row['deep_rank_cstar']:>6,} "
                 f"| seam {row['acc_cstar_trueplug']:.2f} scanR {row['acc_cstar_scan_right']:.2f} "
                 f"| top60 best {row['stage3_best_acc']:.2f} | c* rank3 {cs['rank3'] if cs else None}")
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "phase_study.json").write_text(json.dumps(rows, indent=1))

    logs("\n=== median summary ===")
    for n in lengths:
        sel = [r for r in rows if r["length"] == n]
        if not sel:
            continue
        med = lambda key: float(np.median([r[key] for r in sel]))  # noqa: E731
        n_solved = sum(r["stage3_top_solved"] > 0 for r in sel)
        logs(f"n={n}: raw c* med {med('raw_rank_cstar'):>6.0f} | deep c* med {med('deep_rank_cstar'):>6.0f} "
             f"| seam {med('acc_cstar_trueplug'):.2f} | no-scan {med('acc_cstar_no_scan'):.2f} "
             f"| scanR {med('acc_cstar_scan_right'):.2f} | thr {med('acc_ceiling'):.2f} "
             f"| instances solved by top-60: {n_solved}/{len(sel)}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lengths", type=int, nargs="+", default=[150, 250, 400])
    ap.add_argument("--plugs", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args(argv)
    phase_study(tuple(args.lengths), args.plugs, args.seeds, args.jobs)


if __name__ == "__main__":
    main()
