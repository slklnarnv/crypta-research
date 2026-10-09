"""State representation shared by every adaptive controller.

The vector describes the *search*, never the plaintext: message length, how
much of the key space has been screened, how promising the pool looks, how
English the incumbent decryption is, and whether progress has stalled. All
entries are scaled to roughly [0, 1] so a small MLP can consume them as-is.
"""

from __future__ import annotations

import numpy as np

from ..search.workspace import ACTIONS, N_ACTIONS, Workspace

IOC_RANDOM, IOC_ENGLISH = 0.0385, 0.0660

FEATURE_NAMES = (
    "log_length",
    "tier1",
    "tier2",
    "tier3",
    "budget_used",
    "screen_fraction",
    "pool_probed",
    "has_unprobed",
    "top_probe_ioc",
    "pool_mean_refines",
    "best_englishness",
    "stall",
    "last_gain",
    "ring_available",
) + tuple(f"last_{a.lower()}" for a in ACTIONS)
N_FEATURES = len(FEATURE_NAMES)


def _ioc01(x: float) -> float:
    return float(np.clip((x - IOC_RANDOM) / (IOC_ENGLISH - IOC_RANDOM), -0.5, 1.5))


def features(ws: Workspace) -> np.ndarray:
    f = np.zeros(N_FEATURES, dtype=np.float32)
    pool = ws.pool
    probed = [c.probe for c in pool if not np.isnan(c.probe)]
    mask = ws.valid_actions()
    f[0] = np.log10(ws.n) / 3.0
    f[1 + ws.problem.tier - 1] = 1.0
    f[4] = ws.evals / ws.budget
    f[5] = ws.screen_fraction
    f[6] = len(probed) / max(len(pool), 1)
    f[7] = float(mask[1])
    f[8] = _ioc01(max(probed)) if probed else 0.0
    f[9] = min(np.mean([c.refines for c in pool]) / 5.0, 1.0) if pool else 0.0
    f[10] = float(np.clip(ws.best_eng, -0.5, 1.5)) if np.isfinite(ws.best_score) else 0.0
    f[11] = min(ws.since_improve / 20.0, 1.0)
    f[12] = float(np.clip(ws.last_gain * 10.0, 0.0, 1.0))
    f[13] = float(mask[5])
    if ws.last_action >= 0:
        f[14 + ws.last_action] = 1.0
    return f


assert N_FEATURES == 14 + N_ACTIONS
