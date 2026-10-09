"""High-level solve entry point used by the CLI and the API."""

from __future__ import annotations

import time

from ..enigma.machine import EnigmaKey, to_ints, to_text
from ..enigma.wiring import REFLECTOR_NAMES, ROTOR_NAMES
from .strategies import run
from .workspace import ACTIONS, Problem, Workspace


def _rotors(s: str | None) -> tuple[int, int, int] | None:
    """``"II IV V"`` -> rotor indices; ``None`` passes through."""
    return tuple(ROTOR_NAMES.index(r) for r in s.upper().split()) if s else None  # type: ignore[return-value]


def _opt(s: str | None) -> tuple[int, int, int] | None:
    return tuple(ord(c) - 65 for c in s.upper()) if s else None  # type: ignore[return-value]


def solve(
    ciphertext: str,
    budget: int = 8_000_000,
    policy: str = "rules",
    rotors: str | None = None,
    rings: str | None = None,
    positions: str | None = None,
    reflector: str = "B",
    max_pairs: int = 10,
    seed: int = 0,
) -> dict:
    """Recover the key of ``ciphertext`` with the chosen strategy.

    ``rotors``/``rings``/``positions`` ("II IV V" style) are the key parts the
    analyst already knows; omit them to leave them to the solver.
    """
    from ..bench.runner import make_policy

    problem = Problem(
        ciphertext=to_ints(ciphertext),
        rotors=_rotors(rotors),
        rings=_opt(rings),
        positions=_opt(positions),
        reflector=REFLECTOR_NAMES.index(reflector.upper()),
        max_pairs=max_pairs,
    )
    ws = Workspace(problem, budget=budget, seed=seed)
    t0 = time.perf_counter()
    run(make_policy(policy), ws, stop_when_solved=False)  # no oracle here: run the full budget
    plaintext = to_text(ws.decrypt_best())
    confidence = None
    try:
        from ..scoring.neural import load as load_scorer, predict_accuracy

        confidence = round(predict_accuracy(load_scorer(), ws.decrypt_best()), 4)
    except FileNotFoundError:
        pass
    return {
        "policy": policy,
        "key": ws.best_key_obj().describe(),
        "plaintext": plaintext,
        "englishness": round(float(ws.best_eng), 4),
        "confidence": confidence,
        "evals": int(ws.evals),
        "seconds": round(time.perf_counter() - t0, 2),
        "actions": {a: int(c) for a, c in zip(ACTIONS, ws.action_counts)},
        "trajectory": [[r.evals, round(r.englishness, 4)] for r in ws.history[-200:]],
        "solved_heuristic": bool(ws.best_eng >= 0.9),
    }
