"""Benchmark summaries shared by the API and the figure/paper pipeline."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .runner import EXPERIMENTS, RESULTS_DIR, load_results

MODELS_DIR = RESULTS_DIR.parent / "models"


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def summarize_experiment(name: str, records: list[dict] | None = None) -> dict:
    records = load_results(name) if records is None else records
    budget = EXPERIMENTS[name].budget if name in EXPERIMENTS else None
    cells: defaultdict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        cells[(r["policy"], r["length"], r["plugs"])].append(r)
    cell_rows = []
    for (policy, length, plugs), rs in sorted(cells.items()):
        solved = [r for r in rs if r["solved"]]
        lo, hi = _wilson(len(solved), len(rs))
        cell_rows.append({
            "policy": policy, "length": length, "plugs": plugs, "n": len(rs),
            "success": len(solved) / len(rs), "ci_low": lo, "ci_high": hi,
            "median_evals": int(np.median([r["solved_at"] for r in solved])) if solved else None,
            "mean_seconds": float(np.mean([r["seconds"] for r in rs])),
        })
    ecdf: dict[str, list[list[float]]] = {}
    for policy in {r["policy"] for r in records}:
        rs = [r for r in records if r["policy"] == policy]
        marks = np.unique([r["solved_at"] for r in rs if r["solved"]] + [budget] * len(rs))
        ecdf[policy] = [[int(x), round(float(np.mean([(r["solved"] and r["solved_at"] <= x) for r in rs])), 4)]
                        for x in marks]
    return {"budget": budget, "cells": cell_rows, "ecdf": ecdf}


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def controller_history() -> list[dict] | None:
    path = MODELS_DIR / "controller.pt"
    if not path.exists():
        return None
    try:
        import torch

        blob = torch.load(path, weights_only=False, map_location="cpu")
        return blob.get("meta", {}).get("history")
    except Exception:
        return None


def results_summary() -> dict:
    """Everything /api/results and the figure pipeline need."""
    out = {
        "experiments": {
            name: summarize_experiment(name)
            for name in ("tier1", "tier2", "tier3", "tier1f", "tier2f")
        }
    }
    for key, fname in (("screening", "screening.json"), ("scorer", "scorer_eval.json")):
        out[key] = _read_json(RESULTS_DIR / fname)
    out["controller"] = {"history": controller_history()}
    return out
