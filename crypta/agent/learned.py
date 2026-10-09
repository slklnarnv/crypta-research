"""Learned controller: fitted Monte-Carlo policy iteration over macro-actions.

The controller is an action-value network ``Q(s, a)`` predicting the
*remaining cost* of a run — evaluations still to be spent before the message
is recovered, as a fraction of the budget — when action ``a`` is taken in
search state ``s`` (:func:`crypta.agent.features.features`). Unsolved runs are
charged ``UNSOLVED_PENALTY`` budgets, so the network also learns to avoid
actions that tend to lead nowhere.

Training (``train``) alternates two phases for a few iterations:

1. **Roll-out.** Run episodes on *training-split* instances with a behaviour
   policy: the rule controller in iteration 0, then the current network,
   each mixed with an ``epsilon`` share of uniformly random valid actions.
   The oracle is used only to compute the Monte-Carlo cost-to-go target
   *after* each episode; it never enters the state vector.
2. **Fit.** Regress ``Q(s, a_taken)`` onto the observed cost-to-go with an MLP
   (all transitions seen so far are kept, i.e. a growing replay set).

At test time the policy is greedy: ``argmin_a Q(s, a)`` over valid actions.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..parallel import process_pool
from ..scoring.ngram import MODELS_DIR
from ..search.strategies import Policy
from ..search.workspace import N_ACTIONS, Workspace
from .features import N_FEATURES, features
from .rules import RuleController

CONTROLLER_PATH = MODELS_DIR / "controller.pt"
UNSOLVED_PENALTY = 2.0


class QNet(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(N_FEATURES, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, N_ACTIONS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class LearnedController(Policy):
    name = "learned"

    def __init__(self, net: QNet | None = None, epsilon: float = 0.0, seed: int = 0):
        if net is None:
            net = load_net()
        self.net = net.eval()
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)

    def q_values(self, ws: Workspace) -> np.ndarray:
        with torch.no_grad():
            return self.net(torch.from_numpy(features(ws))[None])[0].numpy()

    def act(self, ws: Workspace) -> int:
        mask = ws.valid_actions()
        valid = np.flatnonzero(mask)
        if self.epsilon and self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid))
        q = self.q_values(ws)
        q[~mask] = np.inf
        return int(np.argmin(q))


class _EpsilonRules(Policy):
    name = "rules-eps"

    def __init__(self, epsilon: float, seed: int):
        self.inner = RuleController()
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)

    def reset(self, ws: Workspace) -> None:
        self.inner.reset(ws)

    def act(self, ws: Workspace) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.choice(np.flatnonzero(ws.valid_actions())))
        return self.inner.act(ws)


# --------------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------------


def save_net(net: QNet, meta: dict, path: Path = CONTROLLER_PATH) -> None:
    path.parent.mkdir(exist_ok=True)
    torch.save({"state": net.state_dict(), "meta": meta}, path)


def load_net(path: Path = CONTROLLER_PATH) -> QNet:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `crypta train-controller` first")
    blob = torch.load(path, weights_only=False)
    net = QNet(blob["meta"].get("hidden", 64))
    net.load_state_dict(blob["state"])
    return net


# --------------------------------------------------------------------------
# roll-outs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodeSpec:
    tier: int
    length: int
    plugs: int
    seed: int
    budget: int
    epsilon: float
    net_state: dict | None  # None -> rule-based behaviour policy


def rollout(spec: EpisodeSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """One episode -> (states, actions, cost-to-go targets, solved)."""
    from ..bench.instances import make_instance  # local: keeps worker start-up light

    torch.set_num_threads(1)
    inst = make_instance("train", spec.tier, spec.length, spec.plugs, spec.seed)
    ws = Workspace(inst.problem(), budget=spec.budget, seed=spec.seed, oracle=inst.oracle)
    if spec.net_state is None:
        pol: Policy = _EpsilonRules(spec.epsilon, spec.seed)
    else:
        net = QNet()
        net.load_state_dict(spec.net_state)
        pol = LearnedController(net, spec.epsilon, spec.seed)
    pol.reset(ws)
    states, actions, before = [], [], []
    while not ws.exhausted and not ws.solved:
        s = features(ws)
        a = pol.act(ws)
        states.append(s)
        actions.append(a)
        before.append(ws.evals)
        ws.step(a)
    end = ws.solved_at if ws.solved else UNSOLVED_PENALTY * spec.budget
    cost = (end - np.asarray(before, dtype=np.float64)) / spec.budget
    return np.asarray(states, np.float32), np.asarray(actions, np.int64), cost.astype(np.float32), ws.solved


def _fit(net: QNet, S: np.ndarray, A: np.ndarray, Y: np.ndarray, epochs: int, seed: int) -> float:
    torch.manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-5)
    S_t, A_t, Y_t = torch.from_numpy(S), torch.from_numpy(A), torch.from_numpy(Y)
    n = S_t.shape[0]
    net.train()
    loss_v = float("nan")
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            q = net(S_t[idx]).gather(1, A_t[idx, None])[:, 0]
            loss = nn.functional.smooth_l1_loss(q, Y_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_v = loss.item()
    net.eval()
    return loss_v


def train(
    configs: list[tuple[int, int, int, int]],
    episodes_per_config: int = 8,
    iterations: int = 3,
    epsilon: float = 0.25,
    epochs: int = 60,
    workers: int | None = None,
    seed: int = 0,
    log=print,
) -> QNet:
    """Fitted MC policy iteration. ``configs`` = [(tier, length, plugs, budget), ...]."""
    net = QNet()
    S_all, A_all, Y_all = [], [], []
    history = []
    for it in range(iterations):
        t0 = time.perf_counter()
        state = None if it == 0 else {k: v.clone() for k, v in net.state_dict().items()}
        specs = [
            EpisodeSpec(t, n, p, 10_000 * it + 100 * ci + e, b, epsilon, state)
            for ci, (t, n, p, b) in enumerate(configs)
            for e in range(episodes_per_config)
        ]
        with process_pool(workers) as pool:
            results = list(pool.map(rollout, specs))
        solved = sum(r[3] for r in results)
        for s, a, y, _ in results:
            if len(a):
                S_all.append(s)
                A_all.append(a)
                Y_all.append(y)
        S, A, Y = np.concatenate(S_all), np.concatenate(A_all), np.concatenate(Y_all)
        loss = _fit(net, S, A, Y, epochs, seed + it)
        rec = {"iteration": it, "episodes": len(specs), "solved": int(solved), "transitions": int(len(A)),
               "loss": loss, "seconds": round(time.perf_counter() - t0, 1)}
        history.append(rec)
        log(json.dumps(rec))
    save_net(net, {"hidden": 64, "configs": configs, "iterations": iterations, "epsilon": epsilon, "history": history})
    return net
