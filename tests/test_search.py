"""Search-layer invariants: plugboard moves, instances, baselines, a real solve."""

import numpy as np
import pytest

from crypta.bench.instances import make_instance
from crypta.enigma.wiring import ROTOR_NAMES, to_text
from crypta.search import ops
from crypta.search.solve import solve
from crypta.search.strategies import Baseline, fixed_policies, run
from crypta.search.workspace import Workspace


def _is_involution(plug: np.ndarray) -> bool:
    return bool(np.all(plug[plug] == np.arange(26)))


def test_apply_produces_valid_involutions():
    ops.seed(0)
    plug = np.empty(26, dtype=np.int64)
    tmp = np.empty(26, dtype=np.int64)
    rng = np.random.default_rng(0)
    for _ in range(300):
        ops.random_plug(plug, 10)
        assert _is_involution(plug)
        moves = 0
        for _ in range(40):
            a = int(rng.integers(26))
            b = int(rng.integers(26))
            if a == b:
                continue
            for opt in range(2):
                if ops._apply(plug, tmp, a, b, opt, 10):
                    plug[:] = tmp
                    moves += 1
                    assert _is_involution(plug)
                    assert ops._npairs(plug) <= 10
        assert moves > 0


def test_random_plug_pair_count():
    ops.seed(1)
    plug = np.empty(26, dtype=np.int64)
    for k in (0, 5, 10, 13):
        ops.random_plug(plug, k)
        assert _is_involution(plug)
        assert ops._npairs(plug) == k


def test_instance_determinism():
    a = make_instance("test", 2, 120, 8, 7)
    b = make_instance("test", 2, 120, 8, 7)
    assert np.array_equal(a.key, b.key)
    assert np.array_equal(a.ciphertext, b.ciphertext)
    c = make_instance("test", 2, 120, 8, 8)
    assert not np.array_equal(a.ciphertext, c.ciphertext)
    from crypta.enigma.kernels import decrypt

    assert np.array_equal(decrypt(a.key, a.ciphertext), a.plaintext)


@pytest.mark.parametrize("name", ["random", "brute", "sa_full", "ga_full"])
def test_baseline_policies_terminate(name):
    inst = make_instance("train", 2, 120, 6, 0)
    ws = Workspace(inst.problem(), budget=120_000, seed=0, oracle=inst.oracle)
    run(Baseline(name), ws)
    assert ws.evals <= 200_000
    assert np.isfinite(ws.best_score)


def test_scheduled_policy_solves_plugboard_only():
    inst = make_instance("train", 1, 120, 10, 0)
    ws = Workspace(inst.problem(), budget=300_000, seed=0, oracle=inst.oracle)
    run(fixed_policies()["hc"], ws)
    assert ws.solved, f"accuracy {ws.best_accuracy}"


def test_rules_controller_solves_tier1():
    from crypta.agent.rules import RuleController

    inst = make_instance("train", 1, 150, 10, 1)
    ws = Workspace(inst.problem(), budget=300_000, seed=1, oracle=inst.oracle)
    run(RuleController(), ws)
    assert ws.solved


def test_brute_exhausts_space():
    inst = make_instance("train", 2, 100, 6, 2)  # tier 2: one rotor order = 17,576 settings
    ws = Workspace(inst.problem(), budget=10**9, seed=2, oracle=inst.oracle)
    run(Baseline("brute"), ws)
    assert ws.baseline_done
    assert ws.evals >= 17_576


def test_solve_returns_recovered_key():
    inst = make_instance("train", 1, 120, 10, 3)
    ct = to_text(inst.ciphertext)
    known = " ".join(ROTOR_NAMES[i] for i in inst.key[:3])  # tier 1: order/rings/positions are given
    rings = "".join("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[int(r)] for r in inst.key[3:6])
    pos = "".join("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[int(p)] for p in inst.key[6:9])
    res = solve(ct, budget=300_000, policy="hc", rotors=known, rings=rings, positions=pos, seed=3)
    assert res["key"]["rotors"] == known
    assert res["solved_heuristic"] and res["englishness"] >= 0.8
    plugs = res["key"]["plugboard"].split()
    used = sorted("".join(plugs))
    assert len(used) == len(set(used)) and len(plugs) <= 10


def test_budget_scale_respected():
    from crypta.search.workspace import SA

    inst = make_instance("train", 1, 150, 10, 9)
    ws_half = Workspace(inst.problem(), budget=10**9, seed=9, oracle=inst.oracle)
    rec = ws_half.step(SA, scale=0.5)
    assert rec.scale == 0.5
    assert 8_000 <= ws_half.evals <= 12_500  # SA at half of the 20k slice

    ws_full = Workspace(inst.problem(), budget=10**9, seed=9, oracle=inst.oracle)
    ws_full.step(SA)
    assert 18_000 <= ws_full.evals <= 22_500  # a full SA slice is ~20k evals


def test_budgeted_rule_controller_runs():
    from crypta.agent.rules import RuleControllerBudgeted

    # Hard cell: refinement struggles, so the allocator must actually vary
    # budgets (0.5 on stagnation, 2.0 when a slice pays off).
    inst = make_instance("train", 2, 150, 10, 0)
    ws = Workspace(inst.problem(), budget=3_000_000, seed=0, oracle=inst.oracle)
    run(RuleControllerBudgeted(), ws)
    scales = {r.scale for r in ws.history}
    # a run may overshoot the budget by at most one final action slice
    assert ws.evals <= 3_000_000 + 100_000 and len(ws.history) >= 10
    assert scales <= {0.5, 1.0, 2.0} and len(scales) >= 2


def test_field_policy_solves_tier1():
    from crypta.search.strategies import FieldPolicy

    inst = make_instance("train", 1, 150, 10, 0)
    ws = Workspace(inst.problem(), budget=10**7, seed=0, oracle=inst.oracle)
    ws.params.field_accept_pred = None  # keep the fast suite torch-free
    run(FieldPolicy(), ws)
    assert ws.solved, f"accuracy {ws.best_accuracy}"
    assert ws.field_rounds >= 1


def test_field_policy_deterministic():
    from crypta.search.strategies import FieldPolicy

    inst = make_instance("train", 1, 150, 10, 1)
    outs = []
    for _ in range(2):
        ws = Workspace(inst.problem(), budget=10**7, seed=1, oracle=inst.oracle)
        ws.params.field_accept_pred = None
        run(FieldPolicy(), ws)
        outs.append((int(ws.evals), ws.solved_at, bool(ws.solved), round(ws.best_score, 6)))
    assert outs[0] == outs[1]


def test_field_hunt_kernels_deterministic_and_valid():
    from crypta.search import deep

    inst = make_instance("train", 2, 60, 6, 3)
    k = inst.key
    positions = deep.positions_grid()[:256]  # a mid-grid slice: exercises base offsets
    runs = []
    for _ in range(2):
        fh = deep.FieldHunt(k[:3], k[3:6], 0, inst.ciphertext, positions, seed=11, batch=100)
        fh.round0(workers=1)
        fh.kick(workers=1)
        runs.append(fh)
    assert runs[0].evals == runs[1].evals
    assert np.array_equal(runs[0].scores, runs[1].scores)
    assert np.array_equal(runs[0].plugs, runs[1].plugs)
    plug = runs[0].plugs[5, 3]
    assert _is_involution(plug)  # kicks must keep the plugboard a valid involution
    assert 0 <= runs[0].confidence()["index"] < 256


def test_field_available_requires_known_rotors():
    inst = make_instance("train", 3, 100, 6, 0)
    ws = Workspace(inst.problem(), budget=10**6, seed=0, oracle=inst.oracle)
    assert not ws.field_available()
    with pytest.raises(ValueError):
        ws.field_step()
