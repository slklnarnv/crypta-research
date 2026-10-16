# Architecture

Module map, then the two load-bearing ideas: the Workspace action model and
the compiled kernels that make one evaluation cheap. The HTTP contract between
backend and dashboard is specified in [api.md](api.md) and not repeated here.

## Module map

```
crypta/
  enigma/    machine.py   EnigmaKey (int64[36] layout), stateful reference simulator
             wiring.py    historical wirings; FWD/BWD (5,26) and FWDS/BWDS (5,26,26)
             kernels.py   numba: decrypt_direct, decrypt_noplug, scrambler_table, decrypt_table
  scoring/   corpus.py    Gutenberg download, book-disjoint splits, sample_plaintext
             ngram.py     NgramModel (uni/bi/tri/quad), score_ints, englishness
             neural.py    CharCNN accuracy estimator: train, load, predict_accuracy, evaluate
  search/    ops.py       compiled operators: plugboard HC/SA/GA, screening, ring search, baselines
             deep.py      v2 field hunt: FieldHunt, staged climbs, round0/kick kernels
             workspace.py Problem, Params, Candidate, Workspace (the seven actions + FIELD)
             strategies.py fixed schedules (hc/sa/ga/hybrid), FieldPolicy, baselines, run()
             solve.py     high-level entry point for CLI + API
  agent/     features.py  14 + 7 search-state features
             rules.py     RuleController (hand-written policy)
             learned.py   QNet, fitted MC policy iteration, rollout workers
  bench/     instances.py seeded Instance (pure function of split/tier/length/plugs/seed)
             runner.py    EXPERIMENTS (incl. tier1f/tier2f), run_experiment (resumable jsonl), screening_study
             summary.py   Wilson intervals, ECDFs, results_summary for API + figures
             figures.py   publication figures + tables.tex + summary.json from results/
             numbers.py   paper/numbers.tex macros, generated from results/
             diagnose.py  phase/screening diagnostic studies (results/phase_study.json)
  parallel.py             single-threaded process pools, auto worker sizing
  cli.py                  `crypta <command>` argparse entry point
  api/       main.py      FastAPI app launched by `crypta serve`; contract frozen
                          in docs/api.md
```

Generated trees (not in git, built by the pipeline): `data/` (corpus + split
caches), `models/` (`ngrams.npz`, `scorer.pt`, `controller.pt`),
`results/` (`<experiment>.jsonl`, `screening.json`, `scorer_eval.json`,
`figures/`). `frontend/` is an optional dashboard; `crypta serve` serves
`frontend/dist` at `/` when it exists.

## The Workspace action model

`Problem` is the ciphertext plus whatever key parts the analyst knows
(`None` = unknown). Its `tier` property is derived: positions known -> tier 1,
rotors known -> tier 2, else tier 3. `Workspace` owns all mutable search
state:

- **Pool of candidates.** `Candidate` = rotor part of a key + screening IoC
  (`screen`), optional PROBE result (`probe`, `plug`), and a refinement count.
  Priority is the probe IoC when probed, else the screen IoC.
- **Incumbent.** `best_key`/`best_score`; `_offer` accepts strictly better
  trigram scores and resets the stall counter and the once-per-improvement
  RING flag.
- **Budget.** `evals` counts decryption+score passes; `exhausted` is
  `evals >= budget`. `SOLVED_ACCURACY = 0.9` character accuracy is the oracle
  threshold for `solved_at`.

Actions (each advances the search, costs evaluations, updates the incumbent):

| Action | Effect |
|--------|--------|
| SCREEN | exhaustive IoC scan of all 26^3 start positions of the next rotor order; keeps the top `keep_per_order` in the pool |
| PROBE  | 600-eval IoC hill climb per candidate on the best unprobed batch; re-prioritises the pool |
| HC     | plugboard hill climbing in IoC -> bigram -> trigram stages on the highest-priority candidate |
| SA     | plugboard simulated annealing (trigram) on that candidate |
| GA     | plugboard genetic algorithm (trigram) on that candidate |
| RING   | right/middle ring+position co-shift search on the incumbent, then plugboard re-polish |
| POLISH | low-temperature annealing + hill climbing continuing from the incumbent's plugboard |
| FIELD  | one whole-field progressive round (v2); extension action, not in the controller action space |

`FIELD = 7` sits *outside* the seven-entry `ACTIONS` tuple: it is dispatched by
`strategies.run()` / the API race loop to `Workspace.field_step()` instead of
`Workspace.step()`, so v1 controllers, the 21-feature vector and
`controller.pt` stay valid while the field hunt shares the workspace plumbing
(history, incumbent, budgets). A FIELD step may overshoot the nominal budget by
up to one round (~169M trials round 0, ~127M per kick at n = 250);
`tests/test_search.py` pins the round semantics.

`valid_actions()` masks what is possible (screening orders left, unprobed
candidates present, pool non-empty, incumbent exists for RING/POLISH). An
optional oracle (true character accuracy) is evaluated after every action for
measurement only — it never enters the state the controllers see.

## Why evaluations are cheap: the kernel design

One evaluation = decrypt the full message under a candidate key and score it.

- `decrypt_direct` walks the signal path per letter (plugboard, right, middle,
  left, reflector, back). Used when the rotor part changes.
- `scrambler_table` builds, once per rotor setting, the 26-letter permutation
  `S_i` the rotors+reflector implement at each message index. A plugboard
  evaluation is then `p_i = P[S_i[P[c_i]]]`: three table lookups per letter in
  `decrypt_table`. Plugboard search (thousands of evaluations per rotor
  setting) amortises the scrambler build this way.
- `wiring.py` precomputes shift-expanded tables `FWDS/BWDS[w, s, c]`, folding
  the per-rotor "add offset, look up, subtract offset" into one lookup.
- `score_ints` is a single pass: IoC from letter counts, n-gram kinds from
  flat log10 tables (add-k smoothing, k = 0.5, applied at build time).
- All kernels are `njit(cache=True, nogil=True)`; operators seed numba's RNG
  once (`ops.seed`) so a workspace seed reproduces a run.

Screening uses `decrypt_noplug` (empty plugboard, no table) over 26^3
settings; unstructured baselines use `decrypt_direct` because their key
mutates globally.

## Threads and processes

- The API races several solvers on **threads**; kernels hold the GIL-free
  sections, so concurrency costs no serialisation.
- Batch work (benchmarks, controller roll-outs) uses **process pools** from
  `crypta.parallel`. Every worker is forced single-threaded
  (`OMP_NUM_THREADS=1` etc. are set in the parent before the pool forks)
  because a multi-threaded BLAS/OpenMP runtime reserves per-thread buffers in
  every worker; `WORKER_MB = 300` is the measured per-worker memory.
  `auto_workers()` returns `min(cores - 1, 0.7 * free_commit_MB / 300)` via
  psutil, or the explicit `--workers` value.
- Torch is pinned to one thread per worker (`torch.set_num_threads(1)`) in
  both the learned controller's roll-outs and benchmark jobs.

## Data flow of a benchmark run

```
crypta bench tier2
  -> run_experiment("tier2")
  -> jobs_for: Job(policy, tier, length, plugs, seed, budget) per grid cell,
     minus ids already present in results/tier2.jsonl (resumable),
     sorted longest-first for packing
  -> ProcessPoolExecutor(auto_workers())
       each worker: make_instance("test", ...)      # deterministic from seed
                    Workspace(problem, budget, seed, oracle)
                    strategies.run(make_policy(name))   # rules/learned load models once per process
                    -> record: solved, solved_at, evals, seconds, accuracy,
                       englishness, action counts, trajectory (<=160 points),
                       field_done/field_conf for field runs
  -> append json lines to results/tier2.jsonl (flushed per run)
  -> summary.summarize_experiment: per (policy, length, plugs) success +
     Wilson 95% CI, median evals over solved runs, mean seconds; ECDF per policy
  -> crypta figures renders results/figures/* from the jsonl + screening.json
     + scorer_eval.json + controller training history
  -> GET /api/results serves the same summary (docs/api.md)
```

`crypta bench screening` is the special case that writes `results/screening.json`
(raw IoC rank vs post-PROBE rank of the true setting) instead of a jsonl.

## API / dashboard

`crypta serve` runs uvicorn on `crypta.api.main:app` (default
`127.0.0.1:8000`). Endpoint shapes, the Key notation, the race model
(policies: `random`, `brute`, `sa_full`, `ga_full`, `hc`, `sa`, `ga`,
`hybrid`, `rules`, `rules-b`, `learned`, `field`) and the results payload are
frozen in [api.md](api.md). The dashboard is served from `frontend/dist` when
built; its only backend contract is that document.
