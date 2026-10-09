"""Hand-written adaptive controller.

Encodes the heuristics a human cryptanalyst would apply when watching the
search, using only search-state signals (never the plaintext):

1. Nothing in the pool yet -> SCREEN.
2. Incumbent already reads as English (englishness >= 0.85) -> exploit:
   RING once if rings are unknown, otherwise POLISH.
3. Promising probed candidates exist (probe IoC well above random) -> refine
   them with HC, the cheapest operator that reliably converges.
4. Stalled refinement -> switch operator family (HC -> SA -> GA) to escape
   the local optimum class the previous operator gets stuck in.
5. Pool exhausted of fresh probed candidates -> PROBE more, then SCREEN more.
"""

from __future__ import annotations

import numpy as np

from ..search.strategies import Policy
from ..search.workspace import GA, HC, POLISH, PROBE, RING, SA, SCREEN, Workspace
from .features import _ioc01


class RuleController(Policy):
    name = "rules"

    def __init__(self, eng_exploit: float = 0.85, probe_promising: float = 0.55, stall: int = 6):
        self.eng_exploit = eng_exploit
        self.probe_promising = probe_promising
        self.stall = stall

    def reset(self, ws: Workspace) -> None:
        self._family = 0  # index into (HC, SA, GA)

    def act(self, ws: Workspace) -> int:
        mask = ws.valid_actions()
        if not ws.pool:
            return SCREEN if mask[SCREEN] else POLISH

        has_inc = np.isfinite(ws.best_score)
        if has_inc and ws.best_eng >= self.eng_exploit:
            return RING if mask[RING] else POLISH

        fresh = [c for c in ws.pool if c.refines == 0 and not np.isnan(c.probe)]
        best_fresh = max((c.probe for c in fresh), default=float("nan"))
        if ws.since_improve >= self.stall:
            self._family = (self._family + 1) % 3
            ws.since_improve = 0
            if has_inc and ws.best_eng >= 0.5:  # close to a solution: polish, don't wander
                return RING if mask[RING] else POLISH

        if fresh and _ioc01(best_fresh) >= self.probe_promising:
            return (HC, SA, GA)[self._family]
        if mask[PROBE]:
            return PROBE
        if mask[SCREEN]:
            return SCREEN
        return (HC, SA, GA)[self._family]


class RuleControllerBudgeted(RuleController):
    """Rule controller plus confidence-weighted budget allocation.

    Same action choice as :class:`RuleController`, but each refinement slice
    gets a budget multiplier derived from observable confidence:

    * 2.0 when the last refinement improved the incumbent meaningfully
      (gain > 0.02 englishness) or the incumbent looks close (>= 0.7) -
      double down on a hot streak;
    * 0.5 after three non-improving refinements - shrink slices, spread the
      budget across more candidates;
    * 1.0 otherwise.
    """

    name = "rules-b"

    def _scale(self, ws: Workspace) -> float:
        if ws.last_gain > 0.02 or (np.isfinite(ws.best_score) and ws.best_eng >= 0.7):
            return 2.0  # hot streak or near-solution: double down
        if ws.since_improve >= 3:
            return 0.5  # stagnating: shrink slices, spread the budget wider
        return 1.0

    def act(self, ws: Workspace):
        action = super().act(ws)
        if action in (HC, SA, GA, POLISH):
            return action, self._scale(ws)
        return action
