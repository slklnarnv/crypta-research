# Reproducing

Exact pipeline from a fresh clone to every artifact. Windows paths are shown
(`.venv\Scripts\`); on POSIX substitute `.venv/bin/`. Python >= 3.11 is
required (`pyproject.toml`).

## Setup

```console
git clone <repo-url> crypta
cd crypta
python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]
.venv\Scripts\pytest
```

`pytest` checks the simulator: reference class, numba kernels, and the
independent `py-enigma` package must agree bit-for-bit (double-stepping and
ring settings included). Takes seconds. `py-enigma` is a dev dependency only.

## 1. Corpus and n-gram tables

```console
crypta build-ngrams
```

Downloads the 16 Project Gutenberg books listed in `crypta/scoring/corpus.py`
into `data/raw/`, strips boilerplate, builds the four book-disjoint splits
(`lm`, `train`, `val`, `test`) as `data/*.npy`, and writes
`models/ngrams.npz` (lookup tables + englishness anchors). First run needs
network access and a few minutes; afterwards the split caches are loaded
as-is. Prints the englishness anchors of English vs random text.

## 2. Neural quality estimator

```console
crypta train-scorer --samples 120000 --epochs 6 --seed 0
```

Generates 120,000 corrupted-decryption samples from the `lm` split
(single-process, dominated by sample generation), trains the CharCNN, and
writes `models/scorer.pt`. On finish it evaluates 4,000 held-out `val`
samples and writes `results/scorer_eval.json` (MAE and Spearman for the CNN
vs an affine-mapped trigram englishness baseline, plus calibration samples).
Roughly an hour single-threaded, GPU not required.

## 3. Learned controller

```console
crypta train-controller --episodes 12 --iterations 4 --epochs 60 --seed 0
```

Fitted Monte-Carlo policy iteration over the six configurations in
`cli.CONTROLLER_CONFIGS` (tier/length/plugs/budget); 72 roll-out episodes per
iteration on the `train` split. Requires step 1 (n-gram tables). Writes
`models/controller.pt` including the training history. This is the most
expensive step — budget several hours on a 16-core machine (`--workers` is
auto-sized; `--workers 12` leaves headroom). Iteration history is logged as
JSON lines and stored in the model metadata.

## 4. Benchmarks

```console
crypta bench tier1        # 400k evals/run, minutes on 16 cores
crypta bench tier2        # 720 runs, ~50 min on 16 cores
crypta bench tier3        # 16 runs, ~11 min
crypta bench rulesb       # rules vs rules-b (budget allocation), tier-2 grid
crypta bench screening    # 72-instance rank study -> results/screening.json
crypta bench tier1f       # v2 field solver, plugboard-only grid (24 seeds)
crypta bench tier2f       # v2 field solver, 1.5e9 evals/run (compute-intensive)
```

- Experiments and their grids are defined in `bench/runner.py: EXPERIMENTS`;
  policies per experiment: tier1/tier2 use all ten (`random`, `brute`,
  `sa_full`, `ga_full`, `hc`, `sa`, `ga`, `hybrid`, `rules`, `learned`),
  tier3 only (`hc`, `hybrid`, `rules`, `learned`), tier1f/tier2f the single
  v2 `field` policy.
- tier2f is the compute-intensive experiment: one FIELD round is a whole
  26^3-position sweep (~169M evals) that cannot be cut in half, so runs
  overshoot the 1.5e9 budget by at most one round and the whole grid needs
  hours on 16 cores. Tier1f is cheap (10^4-10^5 evals per run).
- Instances are a pure function of (split, tier, length, plugs, seed): a
  sha256-derived generator seeds the key, and the plaintext is a window of
  the `test` split. The exact benchmark set regenerates identically
  anywhere — no data files are needed beyond step 1.
- Results append to `results/tier1.jsonl`, `results/tier2.jsonl`,
  `results/tier3.jsonl` (and `tier1f`/`tier2f`), one JSON record per run.
  Re-launching skips job ids already present, so long runs can be interrupted
  and resumed. `--seeds N` overrides the per-cell seed count (a smaller pilot
  is a good idea).
- `screening` writes `results/screening.json` instead (single-process; the
  reranking of the top 3,000 candidates dominates).
- Requires steps 1-3 (the `rules`/`learned` policies load
  `models/controller.pt`; baselines, fixed schedules and `field` do not).
  The optional `field_accept_pred` neural gate is off by default, so `field`
  runs need no scorer model either.

## 5. Figures and tables

```console
crypta figures
```

Reads `results/*.jsonl`, `results/screening.json`, `results/scorer_eval.json`
and the controller history, and writes `results/figures/`: success-by-length
and ECDF plots for tier1/tier2/tier1f/tier2f, evaluation-count box plots,
anytime curves, action-mix plots, the field-rounds histogram, the screening
comparison, scorer calibration, controller training curves, plus `tables.tex`
and `summary.json`. Figures whose input is missing are skipped with a printed
note.

## 6. API and dashboard

```console
crypta serve --host 127.0.0.1 --port 8000
```

Starts the FastAPI app (`crypta.api.main:app`) per the frozen contract in
[api.md](api.md). If a dashboard is built under `frontend/dist`, it is served
at `/`. Rebuilding the frontend (any current Node; the dev workstation runs
Node v25 / npm 11): `cd frontend && npm ci && npm run
build` — only needed if you change `frontend/`; the backend never requires it.

## 7. Paper

The LaTeX sources live in `paper/`; numbers are generated into
`paper/numbers.tex` by `python -m crypta.bench.numbers` (run after the
benchmarks). The build needs the Tectonic binary, which is not committed:

```console
# download tectonic 0.15.0 (or newer) for your platform into tools/
curl -L -o tools/tectonic.zip https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.15.0/tectonic-0.15.0-x86_64-pc-windows-msvc.zip
unzip tools/tectonic.zip -d tools/
cd paper && ..\tools\tectonic.exe main.tex     # writes main.pdf
```

## Hardware notes

- Workers are auto-sized: `min(cores - 1, 0.7 * free_commit_MB / 300)`; each
  benchmark/roll-out worker is pinned to one BLAS/OMP/MKL/numba thread and
  torch thread, at roughly 300 MB private memory. Override with `--workers`.
- Wall-clock numbers in this file are order-of-magnitude hints for a 16-core
  desktop; the honest cost metric is the recorded evaluation count.
- Windows is the development platform; nothing is Windows-specific except the
  venv activate path. First numba calls pay a JIT compile cost (~seconds to a
  minute) unless the `__pycache__` kernel cache is present.

## Verifying claims

| Claim / artifact | Produced by |
|------------------|-------------|
| Simulator correctness (bit-exact vs reference + `py-enigma`) | `.venv\Scripts\pytest` |
| Englishness anchors of the language model | `crypta build-ngrams` (printed) |
| Scorer vs englishness as accuracy predictor (`results/scorer_eval.json`) | `crypta train-scorer` (evaluation step) |
| Controller training curves (loss/solved per iteration) | `crypta train-controller` (history in `models/controller.pt`; plot in `results/figures/`) |
| Screening failure mode and PROBE rerank effect (`results/screening.json`) | `crypta bench screening` |
| Tier-1/2/3 success rates, Wilson CIs, median evals (`results/*.jsonl`) | `crypta bench tier1` / `tier2` / `tier3` |
| v2 field-solver success, rounds, false accepts (`results/tier1f.jsonl`, `results/tier2f.jsonl`) | `crypta bench tier1f` / `tier2f` |
| ECDF / success-by-length / action-mix figures, LaTeX tables | `crypta figures` |
| Key notation and race payload for the dashboard | `crypta serve` + `docs/api.md` |

Every number is regenerable with the commands above; `results/` is committed
as the recorded evidence to compare against (read it, don't hand-edit it).
