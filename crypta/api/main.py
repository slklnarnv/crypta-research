"""CRYPTA HTTP API — implements docs/api.md.

Local research/demo server: binds to localhost, no authentication. Heavy
imports (torch, the trained models) are lazy so lightweight endpoints never
pay for them.
"""

from __future__ import annotations

import threading
import time
import uuid

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..bench.runner import RESULTS_DIR
from ..enigma import EnigmaKey, to_text
from ..enigma.machine import EnigmaMachine
from ..enigma.wiring import ALPHABET, to_ints
from ..search.workspace import ACTIONS, FIELD, Problem, Workspace

ROOT = RESULTS_DIR.parent
FRONTEND_DIST = ROOT / "frontend" / "dist"
FIG_DIR = RESULTS_DIR / "figures"

app = FastAPI(title="CRYPTA", version="0.1.0", docs_url="/docs")

_lock = threading.Lock()
_challenges: dict[str, dict] = {}
_races: dict[str, "Race"] = {}
_current_race: str | None = None
KNOWN_POLICIES = ("random", "brute", "sa_full", "ga_full", "hc", "sa", "ga", "hybrid", "rules", "rules-b", "learned", "field")


# --------------------------------------------------------------------------
# request models
# --------------------------------------------------------------------------


class KeyIn(BaseModel):
    reflector: str = "B"
    rotors: str = "I II III"
    rings: str = "AAA"
    positions: str = "AAA"
    plugboard: str = ""


class EncryptIn(BaseModel):
    text: str
    key: KeyIn | None = None
    trace: bool = False


class ChallengeIn(BaseModel):
    tier: int = Field(2, ge=1, le=3)
    length: int = Field(250, ge=20, le=100_000)
    plugs: int = Field(10, ge=0, le=13)
    seed: int | None = None
    split: str = "test"


class KnownIn(BaseModel):
    reflector: str | None = "B"
    rotors: str | None = None
    rings: str | None = None
    positions: str | None = None


class RaceIn(BaseModel):
    challenge_id: str | None = None
    ciphertext: str | None = None
    known: KnownIn | None = None
    policies: list[str] = Field(default_factory=lambda: ["rules", "hc"])
    budget: int = Field(8_000_000, ge=1_000, le=500_000_000)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _key_dict(k: EnigmaKey) -> dict:
    return k.describe()


def _letters(s: str | None):
    return tuple(ord(c) - 65 for c in s.upper()) if s else None


def _problem_from_known(known: KnownIn | None, ciphertext: str) -> Problem:
    known = known or KnownIn()
    refl = known.reflector or "B"
    return Problem(
        ciphertext=to_ints(ciphertext),
        rotors=_letters(known.rotors),
        rings=_letters(known.rings),
        positions=_letters(known.positions),
        reflector=0 if refl.upper() == "B" else 1,
    )


def _scorer():
    """Neural confidence function, or None when the model is not trained."""
    try:
        from ..scoring.neural import load, predict_accuracy

        net = load()
        return lambda text: round(predict_accuracy(net, text), 4)
    except FileNotFoundError:
        return None


def _random_key() -> EnigmaKey:
    from ..bench.instances import random_key

    rng = np.random.default_rng()
    return random_key(rng, int(rng.integers(0, 11)))


def _trace(m: EnigmaMachine, text: str) -> list[dict]:
    """Per-letter signal path (capped at 200 letters), using the machine's own state."""
    from ..enigma.machine import I_REFL, I_RING, I_ROT
    from ..enigma.wiring import BWDS, FWDS, REFL

    k = m.key.to_array()
    rL, rM, rR = (int(k[I_ROT + i]) for i in range(3))
    gL, gM, gR = (int(k[I_RING + i]) for i in range(3))
    refl = REFL[int(k[I_REFL])]
    trace = []
    m.reset()
    for c in to_ints(text)[:200]:
        m._step()
        sL, sM, sR = ((m.pos[i] - (gL, gM, gR)[i]) % 26 for i in range(3))
        x = m.plug[c]
        path = [ALPHABET[x]]
        for tab, s in ((FWDS[rR], sR), (FWDS[rM], sM), (FWDS[rL], sL)):
            x = int(tab[s, x])
            path.append(ALPHABET[x])
        x = int(refl[x])
        path.append(ALPHABET[x])
        for tab, s in ((BWDS[rL], sL), (BWDS[rM], sM), (BWDS[rR], sR)):
            x = int(tab[s, x])
            path.append(ALPHABET[x])
        x = m.plug[x]
        path.append(ALPHABET[x])
        trace.append({
            "input": ALPHABET[c],
            "output": path[-1],
            "positions": "".join(ALPHABET[p] for p in m.pos),
            "path": path,
        })
    return trace


# --------------------------------------------------------------------------
# race machinery
# --------------------------------------------------------------------------


class RunState:
    def __init__(self, policy: str):
        self.policy = policy
        self.status = "queued"
        self.evals = 0
        self.seconds = 0.0
        self.last_action: str | None = None
        self.actions = {a: 0 for a in ACTIONS}
        self.englishness = 0.0
        self.confidence: float | None = None
        self.accuracy: float | None = None
        self.solved_at: int | None = None
        self.key: dict | None = None
        self.plaintext: str | None = None
        self.correct: str | None = None
        self.trajectory: list[list] = []
        self.field_rounds = 0
        self.field_done = False
        self.field_conf: dict | None = None

    def view(self) -> dict:
        return {
            "policy": self.policy,
            "status": self.status,
            "evals": self.evals,
            "seconds": round(self.seconds, 2),
            "last_action": self.last_action,
            "actions": self.actions,
            "englishness": round(self.englishness, 4),
            "confidence": self.confidence,
            "accuracy": None if self.accuracy is None else round(self.accuracy, 4),
            "solved_at": self.solved_at,
            "key": self.key,
            "plaintext": self.plaintext,
            "correct": self.correct,
            "trajectory": self.trajectory,
            "field_rounds": self.field_rounds,
            "field_done": self.field_done,
            "field_conf": self.field_conf,
        }


class Race:
    """One policy per thread over the same problem; kernels release the GIL."""

    def __init__(self, race_id: str, challenge_id: str | None, problem: Problem,
                 truth: np.ndarray | None, budget: int, policies: list[str]):
        self.id = race_id
        self.challenge_id = challenge_id
        self.ciphertext = to_text(problem.ciphertext)
        self.budget = budget
        self.stop = threading.Event()
        self.status = "running"
        self.runs = {name: RunState(name) for name in policies}
        self._problem = problem
        self._truth = truth
        self._oracle = None if truth is None else (lambda dec: float(np.mean(dec == truth)))
        self._threads = [threading.Thread(target=self._run, args=(n,), daemon=True) for n in policies]

    def start(self) -> None:
        for t in self._threads:
            t.start()

    def cancel(self) -> None:
        self.stop.set()

    def done(self) -> bool:
        return all(not t.is_alive() for t in self._threads)

    def _run(self, name: str) -> None:
        import torch

        from ..bench.runner import make_policy
        from ..search.strategies import Baseline

        torch.set_num_threads(1)
        st = self.runs[name]
        conf = _scorer()
        try:
            ws = Workspace(self._problem, budget=self.budget, seed=0, oracle=self._oracle)
            pol = make_policy(name)
            if not isinstance(pol, Baseline):
                pol.reset(ws)
            st.status = "running"
            t0 = time.perf_counter()
            while not ws.exhausted and not ws.solved and not self.stop.is_set():
                if isinstance(pol, Baseline):
                    ws.baseline_slice(pol.method)
                else:
                    out = pol.act(ws)
                    if out == FIELD:  # extension action: one whole-field round
                        ws.field_step()
                    elif isinstance(out, tuple):
                        ws.step(out[0], float(out[1]))
                    else:
                        ws.step(out)
                rec = ws.history[-1]
                st.evals = ws.evals
                st.seconds = time.perf_counter() - t0
                st.last_action = rec.action
                st.actions = {a: int(c) for a, c in zip(ACTIONS, ws.action_counts)}
                st.actions["FIELD"] = int(ws.field_rounds)
                st.field_rounds = int(ws.field_rounds)
                st.field_done = bool(ws.field_done)
                if ws.field_conf is not None:
                    gz = float(ws.field_conf["gap_z"])
                    st.field_conf = {
                        "englishness": round(float(ws.field_conf["englishness"]), 3),
                        "gap_z": round(gz, 2) if np.isfinite(gz) else 99.99,
                        "confident": bool(ws.field_conf["confident"]),
                    }
                st.englishness = rec.englishness
                st.accuracy = None if np.isnan(rec.accuracy) else float(rec.accuracy)
                st.solved_at = ws.solved_at
                st.key = _key_dict(ws.best_key_obj())
                dec = ws.decrypt_best()
                st.plaintext = to_text(dec)
                if conf is not None and len(dec) >= 30:
                    st.confidence = conf(dec)
                if self._truth is not None:
                    st.correct = "".join("1" if int(d) == int(p) else "0" for d, p in zip(dec, self._truth))
                st.trajectory.append([int(rec.evals), round(rec.englishness, 4), st.accuracy])
                if len(st.trajectory) > 400:
                    st.trajectory = st.trajectory[::2]
            if self.stop.is_set():
                st.status = "cancelled"
            elif ws.solved:
                st.status = "solved"
            else:
                st.status = "exhausted"
        except Exception as e:  # one broken policy must not kill the race
            st.status = "error"
            st.last_action = f"error: {type(e).__name__}: {e}"

    def view(self) -> dict:
        return {
            "race_id": self.id,
            "status": self.status,
            "challenge_id": self.challenge_id,
            "ciphertext": self.ciphertext,
            "budget": self.budget,
            "runs": {name: st.view() for name, st in self.runs.items()},
        }


# --------------------------------------------------------------------------
# endpoints
# --------------------------------------------------------------------------


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "version": app.version,
        "controller": (ROOT / "models" / "controller.pt").exists(),
        "scorer": (ROOT / "models" / "scorer.pt").exists(),
    }


@app.post("/api/encrypt")
def encrypt(body: EncryptIn):
    key = (EnigmaKey.parse(body.key.rotors, body.key.rings, body.key.positions,
                           body.key.plugboard, body.key.reflector)
           if body.key else _random_key())
    m = EnigmaMachine(key)
    ct = m.encrypt(body.text)
    return {
        "ciphertext": ct,
        "key": _key_dict(m.key),
        "trace": _trace(m, body.text) if body.trace else None,
    }


@app.post("/api/challenge")
def challenge(body: ChallengeIn):
    from ..bench.instances import make_instance

    seed = body.seed if body.seed is not None else int(np.random.default_rng().integers(0, 2**31))
    inst = make_instance(body.split, body.tier, body.length, body.plugs, seed)
    cid = f"c_{uuid.uuid4().hex[:6]}"
    k = EnigmaKey.from_array(inst.key)
    d = k.describe()
    known = {
        "reflector": d["reflector"],
        "rotors": d["rotors"] if body.tier <= 2 else None,
        "rings": d["rings"] if body.tier <= 2 else None,
        "positions": d["positions"] if body.tier == 1 else None,
    }
    _challenges[cid] = {"instance": inst}
    return {
        "id": cid, "tier": body.tier, "length": body.length, "plugs": body.plugs,
        "ciphertext": to_text(inst.ciphertext), "known": known,
    }


@app.get("/api/challenge/{cid}/answer")
def challenge_answer(cid: str):
    entry = _challenges.get(cid)
    if entry is None:
        raise HTTPException(404, "unknown challenge id")
    inst = entry["instance"]
    return {"key": _key_dict(EnigmaKey.from_array(inst.key)), "plaintext": to_text(inst.plaintext)}


@app.post("/api/race")
def start_race(body: RaceIn):
    global _current_race
    if body.challenge_id:
        entry = _challenges.get(body.challenge_id)
        if entry is None:
            raise HTTPException(404, "unknown challenge id")
        inst = entry["instance"]
        problem, truth = inst.problem(), inst.plaintext
    elif body.ciphertext:
        problem, truth = _problem_from_known(body.known, body.ciphertext), None
    else:
        raise HTTPException(400, "provide challenge_id or ciphertext")
    bad = [p for p in body.policies if p not in KNOWN_POLICIES]
    if bad:
        raise HTTPException(400, f"unknown policies: {bad}")
    if _current_race is not None:
        _races[_current_race].cancel()
    rid = f"r_{uuid.uuid4().hex[:6]}"
    race = Race(rid, body.challenge_id, problem, truth, body.budget, body.policies)
    with _lock:
        _races[rid] = race
        _current_race = rid
    race.start()
    return {"race_id": rid}


@app.get("/api/race/{rid}")
def race_state(rid: str):
    race = _races.get(rid)
    if race is None:
        raise HTTPException(404, "unknown race id")
    if race.status == "running" and race.done():
        race.status = "done"
    return race.view()


@app.post("/api/race/{rid}/cancel")
def cancel_race(rid: str):
    race = _races.get(rid)
    if race is None:
        raise HTTPException(404, "unknown race id")
    race.cancel()
    return {"status": "cancelled"}


@app.get("/api/results")
def results():
    from ..bench.summary import results_summary

    return results_summary()


# --------------------------------------------------------------------------
# static: figures + built dashboard
# --------------------------------------------------------------------------

FIG_DIR.mkdir(exist_ok=True)
app.mount("/figures", StaticFiles(directory=FIG_DIR), name="figures")
if (FRONTEND_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")


@app.get("/")
def index():
    if (FRONTEND_DIST / "index.html").exists():
        return FileResponse(FRONTEND_DIST / "index.html")
    return JSONResponse({"hint": "dashboard not built; see frontend/ (npm run build)", "api_docs": "/docs"})
