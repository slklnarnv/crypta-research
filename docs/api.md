# CRYPTA HTTP API

Served by `crypta serve` (FastAPI, default `http://127.0.0.1:8000`). Interactive
OpenAPI docs live at `/docs`. The API binds to localhost and has no
authentication: it is a local research/demo server, not a public service.

Letters are upper-case `A`–`Z`. Keys use the human notation below everywhere.

```jsonc
// Key
{
  "reflector": "B",            // "B" | "C"
  "rotors": "II IV V",         // left middle right, from I..V, distinct
  "rings": "BUL",              // Ringstellung, left middle right
  "positions": "WXC",          // start positions (window letters)
  "plugboard": "AV BS CG DL"   // space-separated pairs, at most 13
}
```

## `GET /api/health`
`{"status": "ok", "version": "0.1.0", "controller": true, "scorer": true}`.
`controller`/`scorer` say whether the trained models are present.

## `POST /api/encrypt`
Encrypt (= decrypt, Enigma is an involution).

Request `{"text": "attack at dawn", "key": Key | null, "trace": false}`.
`key: null` picks a random key. Non-letters are dropped.

Response
```jsonc
{
  "ciphertext": "QKTPEBZIUK",
  "key": Key,
  // only when trace=true: one entry per letter (max 200 letters traced)
  "trace": [
    {
      "input": "A", "output": "Q",
      "positions": "WXD",                 // window letters *after* stepping for this key press
      "path": ["A","A","F","K","S","M","T","B","Q"]
      // signal after: plugboard-in, right, middle, left, reflector, left, middle, right, plugboard-out
    }
  ]
}
```

## `POST /api/challenge`
Generate a benchmark-style problem. The true key stays on the server.

Request `{"tier": 2, "length": 250, "plugs": 10, "seed": null, "split": "test"}`.
`tier` 1 = only the plugboard unknown; 2 = start positions + plugboard
unknown; 3 = everything except the reflector unknown. `seed: null` = random.

Response
```jsonc
{
  "id": "c_3f2a9b",
  "tier": 2, "length": 250, "plugs": 10,
  "ciphertext": "…",
  "known": {"reflector": "B", "rotors": "II IV V", "rings": "BUL", "positions": null}
  // known fields are null when unknown to the analyst
}
```

## `GET /api/challenge/{id}/answer`
`{"key": Key, "plaintext": "…"}` — reveals the ground truth (for the UI's
"reveal" button and correctness highlighting).

## `POST /api/race`
Start several solvers on the same problem concurrently.

Request
```jsonc
{
  "challenge_id": "c_3f2a9b",            // or omit and give the two fields below
  "ciphertext": null,
  "known": null,                          // same shape as challenge.known
  "policies": ["rules", "learned", "hc", "sa_full"],
  "budget": 8000000
}
```
Policies: `random`, `brute`, `sa_full`, `ga_full` (unstructured baselines);
`hc`, `sa`, `ga`, `hybrid` (fixed schedules); `rules`, `rules-b`, `learned`
(adaptive controllers; `rules-b` adds confidence-weighted budget scaling). Only one race runs at a time; starting a new one cancels the
previous race. Response `{"race_id": "r_91ce02"}`.

## `GET /api/race/{race_id}`
Poll every ~500 ms.

```jsonc
{
  "race_id": "r_91ce02",
  "status": "running",                    // "running" | "done" | "cancelled"
  "challenge_id": "c_3f2a9b",             // null for free ciphertext
  "ciphertext": "…",
  "budget": 8000000,
  "runs": {
    "rules": {
      "status": "running",                // "queued" | "running" | "solved" | "exhausted" | "cancelled" | "error"
      "evals": 1240005,
      "seconds": 3.42,
      "last_action": "HC",                // SCREEN PROBE HC SA GA RING POLISH FIELD, or baseline name
      "actions": {"SCREEN": 1, "PROBE": 12, "HC": 3, "SA": 0, "GA": 0, "RING": 0, "POLISH": 0, "FIELD": 0},
      "englishness": 0.93,                // trigram score normalised: ~0 random text, ~1 English
      "confidence": 0.97,                 // neural estimate of character accuracy, null if no scorer
      "accuracy": 1.0,                    // true character accuracy, null without a known answer
      "solved_at": 1240005,               // evals when accuracy first reached 0.9, null otherwise
      "key": Key,                         // best key so far
      "plaintext": "…",                   // decryption under best key
      "correct": "1111011111…",           // per-letter correctness vs truth, null without answer
      "trajectory": [[0, 0.0, null], [17576, 0.0, null], [1240005, 0.93, 1.0]],
      // [evals, englishness, accuracy|null], one point per action (capped at 400, evenly thinned)
      "field_rounds": 0,                  // FIELD rounds completed (v2 field solver only)
      "field_done": false,                // true once the field confidence rule accepted
      "field_conf": null                  // last field confidence readout, null until it fires
    }
  }
}
```

## `POST /api/race/{race_id}/cancel`
`{"status": "cancelled"}`.

## `GET /api/results`
Benchmark summary for the dashboard (computed from `results/*.jsonl`).

```jsonc
{
  "experiments": {
    "tier2": {
      "budget": 8000000,
      "cells": [   // one per (policy, length, plugs)
        {"policy": "rules", "length": 250, "plugs": 10, "n": 12,
         "success": 0.83, "ci_low": 0.55, "ci_high": 0.95,   // Wilson 95% interval
         "median_evals": 1240005,                             // over solved runs, null if none
         "mean_seconds": 4.1}
      ],
      "ecdf": {    // fraction solved vs evaluation budget, over all cells of the experiment
        "rules": [[10000, 0.0], [20000, 0.01]]
      }
    }
  },
  "screening": [{"length": 150, "plugs": 10, "seed": 0, "raw_rank": 347, "probe_rank": 12}],
  "scorer": {"mae": 0.05, "mae_englishness_affine": 0.09, "spearman_cnn": 0.93, "spearman_englishness": 0.83,
             "samples": [[0.95, 1.0, 0.91, 120]]},   // [cnn_pred, true_acc, englishness, length]
  "controller": {"history": [{"iteration": 0, "episodes": 72, "solved": 51, "transitions": 7183, "loss": 0.13}]}
}
```
Missing pieces are `null` / empty when the corresponding experiment has not
been run.

## `GET /figures/{name}`
Static PNG/SVG figures rendered by `crypta figures` (e.g. `/figures/ecdf_tier2.png`).

## Dashboard
If `frontend/dist` exists, `crypta serve` serves the built dashboard at `/`.
