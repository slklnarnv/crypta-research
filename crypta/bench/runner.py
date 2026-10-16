"""Benchmark runner.

Every run is one (policy, instance) pair. Instances come from the *test*
split (never seen by the n-gram model or the learned controller). All policies
on the same instance share the workspace seed (common random numbers), which
makes paired comparisons between policies far less noisy.

Results are appended to ``results/<experiment>.jsonl`` as runs finish, and a
re-launch skips runs already present, so long experiments can be resumed.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

STRUCTURED = ["hc", "sa", "ga", "hybrid", "rules", "learned"]
UNSTRUCTURED = ["random", "brute", "sa_full", "ga_full"]
ALL_POLICIES = UNSTRUCTURED + STRUCTURED


@dataclass(frozen=True)
class Experiment:
    tiers: tuple[int, ...]
    lengths: tuple[int, ...]
    plugs: tuple[int, ...]
    budget: int
    seeds: int
    policies: tuple[str, ...]


EXPERIMENTS: dict[str, Experiment] = {
    # plugboard only: short messages are the hard regime
    "tier1": Experiment((1,), (30, 45, 60, 90), (10,), 400_000, 24, tuple(ALL_POLICIES)),
    # start positions + plugboard: the main experiment
    "tier2": Experiment((2,), (150, 250, 400), (6, 10), 8_000_000, 12, tuple(ALL_POLICIES)),
    # everything but the reflector: an out-of-distribution test for the controllers
    "tier3": Experiment((3,), (400,), (6,), 30_000_000, 4, ("hc", "hybrid", "rules", "learned")),
    # does confidence-weighted budget allocation beat fixed slices? (tier-2 grid)
    "rulesb": Experiment((2,), (150, 250, 400), (6, 10), 8_000_000, 12, ("rules", "rules-b")),
    # v2 field solver (whole-field progressive rounds, no pruning). One FIELD
    # round costs ~100-270M trials, so these are compute-intensive-mode budgets
    # (a step may overshoot the nominal budget by up to one round).
    "tier1f": Experiment((1,), (30, 45, 60, 90), (10,), 400_000, 24, ("field",)),
    "tier2f": Experiment((2,), (150, 250, 400), (6, 10), 1_500_000_000, 12, ("field",)),
}


@dataclass(frozen=True)
class Job:
    experiment: str
    policy: str
    tier: int
    length: int
    plugs: int
    seed: int
    budget: int

    @property
    def id(self) -> str:
        return f"{self.policy}|t{self.tier}|n{self.length}|p{self.plugs}|s{self.seed}"


_POLICY_CACHE: dict = {}


def make_policy(name: str):
    """Fresh policy object by name (the learned network is loaded once per process)."""
    from ..agent.learned import LearnedController, load_net
    from ..agent.rules import RuleController
    from ..search.strategies import fixed_policies

    if name == "rules":
        return RuleController()
    if name == "rules-b":
        from ..agent.rules import RuleControllerBudgeted

        return RuleControllerBudgeted()
    if name == "learned":
        if "net" not in _POLICY_CACHE:
            _POLICY_CACHE["net"] = load_net()
        return LearnedController(_POLICY_CACHE["net"])
    return fixed_policies()[name]


def _subsample(history, k: int = 160) -> list[list[float]]:
    if len(history) > k:
        idx = np.unique(np.linspace(0, len(history) - 1, k).astype(int))
        history = [history[i] for i in idx]
    return [[h.evals, round(h.seconds, 3), round(h.englishness, 4),
             None if np.isnan(h.accuracy) else round(h.accuracy, 4)] for h in history]


def run_job(job: Job) -> dict:
    import torch

    from ..search.strategies import run
    from ..search.workspace import ACTIONS, Workspace
    from .instances import make_instance

    torch.set_num_threads(1)
    inst = make_instance("test", job.tier, job.length, job.plugs, job.seed)
    ws = Workspace(inst.problem(), budget=job.budget, seed=job.seed, oracle=inst.oracle)
    t0 = time.perf_counter()
    run(make_policy(job.policy), ws)
    solved = ws.solved_at is not None and ws.solved_at <= job.budget
    actions = {a: int(c) for a, c in zip(ACTIONS, ws.action_counts)}
    actions["FIELD"] = int(ws.field_rounds)
    field_conf = None
    if ws.field_conf is not None:
        gz = float(ws.field_conf["gap_z"])
        field_conf = {
            "englishness": round(float(ws.field_conf["englishness"]), 4),
            "gap_z": round(gz, 2) if np.isfinite(gz) else None,
            "confident": bool(ws.field_conf["confident"]),
        }
    return {
        **asdict(job),
        "id": job.id,
        "instance": inst.id,
        "solved": bool(solved),
        "solved_at": ws.solved_at if solved else None,
        "evals": int(ws.evals),
        "seconds": round(time.perf_counter() - t0, 3),
        "accuracy": None if np.isnan(ws.best_accuracy) else round(float(ws.best_accuracy), 4),
        "englishness": round(float(ws.best_eng), 4),
        "actions": actions,
        "trajectory": _subsample(ws.history),
        "field_done": bool(ws.field_done),
        "field_conf": field_conf,
    }


def jobs_for(name: str, seeds: int | None = None) -> list[Job]:
    e = EXPERIMENTS[name]
    n_seeds = seeds or e.seeds
    return [
        Job(name, pol, t, n, p, s, e.budget)
        for t in e.tiers for n in e.lengths for p in e.plugs for s in range(n_seeds) for pol in e.policies
    ]


def load_results(name: str) -> list[dict]:
    path = RESULTS_DIR / f"{name}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_experiment(name: str, workers: int | None = None, seeds: int | None = None, log=print) -> None:
    from ..parallel import auto_workers, process_pool

    if name == "screening":
        return screening_study(log=log)
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.jsonl"
    done = {r["id"] for r in load_results(name)}
    todo = [j for j in jobs_for(name, seeds) if j.id not in done]
    # longest jobs (unstructured baselines, long budgets) first for better packing
    todo.sort(key=lambda j: (j.policy not in UNSTRUCTURED, -j.budget, -j.length))
    workers = auto_workers(workers)
    log(f"{name}: {len(todo)} runs to do ({len(done)} already done), {workers} workers")
    t0 = time.perf_counter()
    with process_pool(workers) as pool, path.open("a") as fh:
        futures = {pool.submit(run_job, j): j for j in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            log(f"[{i}/{len(todo)} {time.perf_counter() - t0:6.0f}s] {rec['id']:28s} "
                f"solved={rec['solved']!s:5s} evals={rec['evals']:>10,} ({rec['seconds']:.0f}s)")


# --------------------------------------------------------------------------
# Screening study: why PROBE exists
# --------------------------------------------------------------------------


def screening_study(lengths=(150, 250, 400), plugs=(6, 10), seeds: int = 12, rerank_top: int = 3000, log=print) -> None:
    """Rank of the true start position under raw IoC vs after a 600-eval IoC climb (tier 2)."""
    from ..enigma.kernels import decrypt_noplug, scrambler_table
    from ..enigma.machine import I_POS, I_RING, I_ROT
    from ..scoring.ngram import IOC, default_model, score_ints
    from ..search import ops
    from .instances import make_instance

    m = default_model()
    rows = []
    for n in lengths:
        for p in plugs:
            for s in range(seeds):
                inst = make_instance("test", 2, n, p, s)
                k = inst.key
                rot, ring = k[I_ROT:I_ROT + 3].copy(), k[I_RING:I_RING + 3].copy()
                ct = inst.ciphertext
                buf = np.empty_like(ct)
                pos = np.empty(3, dtype=np.int64)
                raw = np.empty(26 ** 3)
                for idx in range(26 ** 3):
                    pos[:] = (idx // 676, (idx // 26) % 26, idx % 26)
                    decrypt_noplug(rot, ring, pos, 0, ct, buf)
                    raw[idx] = score_ints(buf, IOC, m.tabs)
                tp = k[I_POS:I_POS + 3]
                t = int((tp[0] * 26 + tp[1]) * 26 + tp[2])
                raw_rank = int((raw > raw[t]).sum())
                top = np.argsort(-raw)[:rerank_top]
                probe_rank = None
                if raw_rank < rerank_top:
                    ops.seed(s)
                    key = k.copy()
                    table = np.empty((n, 26), dtype=np.int64)
                    probed = np.empty(top.shape[0])
                    for j, idx in enumerate(top):
                        key[I_POS:I_POS + 3] = (idx // 676, (idx // 26) % 26, idx % 26)
                        scrambler_table(key, n, table)
                        plug = np.arange(26, dtype=np.int64)
                        probed[j], _ = ops.hc_plug(table, ct, plug, IOC, m.tabs, 10, 600)
                    tj = int(np.flatnonzero(top == t)[0])
                    probe_rank = int((probed > probed[tj]).sum())
                rows.append({"length": n, "plugs": p, "seed": s, "raw_rank": raw_rank, "probe_rank": probe_rank})
                log(f"screening n={n} p={p} s={s}: raw={raw_rank} probe={probe_rank}")
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "screening.json").write_text(json.dumps(rows, indent=1))
