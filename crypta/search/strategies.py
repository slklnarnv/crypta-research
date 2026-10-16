"""Fixed (non-adaptive) search strategies.

A *policy* maps the current :class:`Workspace` state to the next action. Two
families exist:

* **Unstructured baselines** (``random``, ``sa_full``, ``ga_full``) search the
  whole key directly, with no rotor/plugboard decomposition. They are the
  "uninformed search" reference point of the research question.
* **Structured fixed schedules** (``hc``, ``sa``, ``ga``, ``hybrid``) use the
  classic decomposition: screen rotor settings by IoC, probe the survivors,
  then refine plugboards. The schedule is hard-coded and blind to search state.

The v2 ``field`` policy replaces screening with the progressive whole-field
hunt (:meth:`Workspace.field_step`): rounds never prune rotor candidates, and
the calibrated confidence rule decides when the plugboard climb series has
found the key. After the field settles it polishes the incumbent.

Adaptive controllers (rule-based and learned) live in :mod:`crypta.agent` and
choose among the *same* actions, so any difference in outcome comes from the
decisions, not from better operators.
"""

from __future__ import annotations

from dataclasses import dataclass

from .workspace import (
    FIELD,
    GA,
    HC,
    POLISH,
    PROBE,
    RING,
    SA,
    SCREEN,
    StepRecord,
    Workspace,
)


class Policy:
    name = "policy"

    def reset(self, ws: Workspace) -> None:  # called once before the run
        pass

    def act(self, ws: Workspace) -> int:
        raise NotImplementedError


@dataclass
class Baseline:
    """Unstructured full-key search, run in fixed-size slices until the budget is spent."""

    method: str  # "random" | "brute" | "sa_full" | "ga_full"

    @property
    def name(self) -> str:
        return self.method


class ScheduledPolicy(Policy):
    """Round-robin schedule: SCREEN one order, PROBE ``probes`` batches, refine ``refines`` candidates.

    ``refine_cycle`` lists the refine actions used in turn (one entry for the
    single-operator strategies, several for the hybrid). After ``stall``
    non-improving steps the incumbent is polished (and ring-tuned once).
    """

    def __init__(self, name: str, refine_cycle: tuple[int, ...], probes: int = 3, refines: int = 6, stall: int = 12):
        self.name = name
        self.refine_cycle = refine_cycle
        self.probes = probes
        self.refines = refines
        self.stall = stall

    def reset(self, ws: Workspace) -> None:
        self._phase = 0  # 0 screen, 1 probe, 2 refine
        self._left = 0
        self._k = 0

    def _refine(self) -> int:
        a = self.refine_cycle[self._k % len(self.refine_cycle)]
        self._k += 1
        return a

    def act(self, ws: Workspace) -> int:
        mask = ws.valid_actions()
        if ws.since_improve >= self.stall and mask[POLISH]:
            ws.since_improve = 0
            return RING if mask[RING] else POLISH
        for _ in range(3):  # at most one full pass over the phases
            if self._phase == 0:
                self._phase, self._left = 1, self.probes
                if mask[SCREEN]:
                    return SCREEN
            if self._phase == 1:
                if self._left > 0 and mask[PROBE]:
                    self._left -= 1
                    return PROBE
                self._phase, self._left = 2, self.refines
            if self._phase == 2:
                if self._left > 0 and mask[HC]:
                    self._left -= 1
                    return self._refine()
                self._phase = 0
        # nothing left to screen/probe and no pool: only polishing remains
        return POLISH if mask[POLISH] else self._refine()


class FieldPolicy(Policy):
    """v2 solver: FIELD rounds until acceptance, then ring/polish the winner.

    The field hunt replaces screening entirely: every round covers the whole
    position field and the calibrated rule (Englishness + plateau gap + neural
    accuracy gate) stops the hunt. Budgets must be sized so a round cannot be
    cut in half (see :data:`crypta.search.workspace.FIELD`).
    """

    name = "field"
    tail_scale = 32.0  # after the field settles, spend the rest in large polish slices

    def reset(self, ws: Workspace) -> None:
        pass

    def act(self, ws: Workspace) -> int | tuple[int, float]:
        if ws.field_available():
            return FIELD
        mask = ws.valid_actions()
        if mask[RING]:
            return RING
        if mask[POLISH]:
            return (POLISH, self.tail_scale)
        if mask[HC]:
            return HC
        raise RuntimeError("field policy: no valid action left")


def fixed_policies() -> dict[str, Policy | Baseline]:
    return {
        "random": Baseline("random"),
        "brute": Baseline("brute"),
        "sa_full": Baseline("sa_full"),
        "ga_full": Baseline("ga_full"),
        "hc": ScheduledPolicy("hc", (HC,)),
        "sa": ScheduledPolicy("sa", (SA,)),
        "ga": ScheduledPolicy("ga", (GA,)),
        "hybrid": ScheduledPolicy("hybrid", (HC, SA, HC, GA)),
        "field": FieldPolicy(),
    }


def run(policy: Policy | Baseline, ws: Workspace, stop_when_solved: bool = True) -> list[StepRecord]:
    """Drive ``ws`` with ``policy`` until the evaluation budget is spent.

    ``stop_when_solved`` uses the oracle only to end benchmark runs early; it
    never influences which action is chosen.
    """
    if isinstance(policy, Baseline):
        while not ws.exhausted and not ws.baseline_done and not (stop_when_solved and ws.solved):
            ws.baseline_slice(policy.method)
        return ws.history
    policy.reset(ws)
    while not ws.exhausted and not ws.baseline_done and not (stop_when_solved and ws.solved):
        out = policy.act(ws)
        if out == FIELD:  # extension action: one whole-field round
            ws.field_step()
        elif isinstance(out, tuple):  # (action, budget scale) - confidence-weighted
            ws.step(out[0], float(out[1]))
        else:
            ws.step(out)
    return ws.history
