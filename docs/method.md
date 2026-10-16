# Method

The cryptanalysis method: what a candidate key is scored by, how the rotor and
plugboard parts are separated, what each search operator does, and how the
controllers choose between them. Operators and state live in
`crypta/search/{ops,workspace,strategies}.py`; controllers in `crypta/agent/`.

## Fitness functions and Englishness

A candidate is scored by *kind* (`scoring/ngram.py`, `score_ints`):

| kind | name     | value |
|------|----------|-------|
| 0    | IoC      | index of coincidence (English ~0.066, uniform ~0.038) |
| 1    | unigram  | mean log10 P(c) |
| 2    | bigram   | mean log10 P(c2 \| c1) |
| 3    | trigram  | mean log10 P(c3 \| c1 c2) |
| 4    | quadgram | mean log10 P(c4 \| c1 c2 c3) |

N-gram tables are conditional log10-probabilities from the `lm` split,
add-k smoothed with k = 0.5, flattened into lookup arrays (26, 26^2, 26^3,
26^4 entries). Raw n-gram scores depend on message length, so `englishness`
normalises:

```
englishness(v, kind) = (v - rand_mean[kind]) / (eng_mean[kind] - rand_mean[kind])
```

The anchors `eng_mean`/`rand_mean` are the mean fitness of 400-letter English
windows vs 400-letter uniform-random windows, measured at `build-ngrams` time
and stored in `models/ngrams.npz`. Englishness ~0 is random, ~1 is English.
Controllers and the solve API report the trigram englishness of the incumbent.

## Screening by IoC, and its failure mode

IoC counts letter-pair collisions; it is invariant to any relabelling of the
output alphabet, hence independent of the plugboard. `SCREEN` therefore
decrypts the ciphertext with an **empty plugboard** (`decrypt_noplug`) under
every (order, ring, start position) — 26^3 start positions per rotor order —
and keeps the top `keep_per_order = 10_000` per order in a pool capped at
`pool_size = 20_000` (refined candidates are never evicted).

Failure mode: that invariance is two-edged. Plugging letters *flattens* letter
frequencies, so with ~10 plugs in the true key the true start position's raw
IoC rank sinks into the thousands (the pool sizing comment cites ~8.5k of
10k kept). Raw screening alone loses the answer; something must look at the
top of the pool more closely. That is PROBE.

## PROBE

`PROBE` takes the next `probe_batch = 100` unprobed candidates (best screen
IoC first) and runs a short plugboard hill climb per candidate:
`hc_plug(..., kind=IOC, max_evals=600)` against the candidate's precomputed
scrambler table. The resulting IoC (and the found plugboard, reused as the
starting point for later refinement) is stored on the candidate, which
re-prioritises the pool. Rationale: a 600-evaluation climb fixes most of the
ranking damage the plugboard caused, at 0.75% of a tier-2 budget per batch of
100. The quantified version of this argument — rank of the true setting
before vs after — is what `crypta bench screening` measures into
`results/screening.json` (see the `screening` key of `GET /api/results`).

## Plugboard neighbourhood

`ops._apply` enumerates the moves of Weierud & Sullivan / Ostwald & Weierud
for a letter pair (a, b), with up to two alternatives (`opt` 0/1):

| Situation        | opt 0                          | opt 1                        |
|------------------|--------------------------------|------------------------------|
| a-b connected    | disconnect                     | (invalid)                    |
| a, b both free   | connect a-b                    | (invalid)                    |
| a-x, b free      | a-b, x free                    | x-b, a free                  |
| a free, b-y      | a-b, y free                    | y-a, b free                  |
| a-x, b-y         | a-b and x-y (swap partners)    | a-y and x-b                  |

`max_pairs` caps the pair count (benchmark tier keys use 10). Evaluation
against the scrambler table is `decrypt_table`: three lookups per letter.

## Refinement operators (`crypta/search/ops.py`)

| Operator | Kernel      | Procedure |
|----------|-------------|-----------|
| HC       | `hc_plug`   | first-improvement sweeps over all 325 pairs in random order until a sweep finds nothing, bounded by `max_evals` |
| SA       | `sa_plug`   | random (a, b) + random alternative each step; geometric schedule `t = t0 (t1/t0)^(evals/n_evals)`; Metropolis acceptance on `(s - cur) * n` so behaviour is length-independent; returns the best state seen |
| GA       | `ga_plug`   | generational, tournament(3), pair-preserving crossover (~half of parent A's pairs, filled consistently from B), mutation retried while a `p_mut` coin succeeds, elitism 2 |

RING uses `ops.ring_search`: every turnover point of the right (and, when the
message is long enough that the left rotor can step, the middle) rotor is
tried by co-shifting ring setting and start position by the same offset. The
wiring offset at the first letter is unchanged — only *when* the neighbour
steps changes — so co-shifting the right rotor costs 26 trials instead of
26^2, and adding the middle co-shift makes it 26^2 instead of 26^4. The incumbent's plugboard is then re-polished at half
the polish budget.

POLISH = `sa_plug` at low temperature followed by `hc_plug`, continuing from
the incumbent's plugboard.

## Operator parameters (`workspace.Params`, frozen after pilots)

| Parameter        | Value  | Used by |
|------------------|--------|---------|
| `pool_size`      | 20,000 | SCREEN pool cap |
| `keep_per_order` | 10,000 | survivors per screened rotor order |
| `probe_batch`    | 100    | candidates per PROBE |
| `probe_evals`    | 600    | HC evals per probed candidate |
| `hc_max_evals`   | 30,000 | HC action (10k each in IoC -> bigram -> trigram stages) |
| `sa_evals`       | 20,000 | SA action |
| `sa_t0` / `sa_t1`| 6.0 / 0.2 | SA temperature range (total log10-probability units) |
| `ga_evals`       | 20,000 | GA action |
| `ga_pop`         | 60     | GA population |
| `ga_pmut`        | 0.6    | GA per-child mutation retry probability |
| `polish_evals`   | 10,000 | POLISH (and half of it after RING) |
| `polish_t0/t1`   | 1.5 / 0.1 | POLISH temperature range |
| `full_slice`     | 25,000 | slice budget of the unstructured baselines |

HC/SA/GA restarts from an already-refined candidate begin from a random
plugboard; a first refinement continues from the PROBE plugboard when present.

## The v2 field hunt: no screening, progressive rounds

Screening's failure mode (above) is not a tuning problem: at ~10 plugs the
true start position has *no* IoC signal, so any pipeline that prunes the
position field before scoring with structure has already deleted the answer.
The v2 solver (`search/deep.py::FieldHunt`, driven by `Workspace.field_step`)
removes the pruning step. Every round touches all 26^3 positions and the
answer is found by making individual positions' plugboard climbs better, not
by ranking positions beforehand.

Each position owns a pool of `pool = 8` plugboard states, each refined by a
*staged hill climb* that re-scores with progressively sharper statistics:

| stages | kind | ticket | meaning |
|--------|------|--------|---------|
| fresh (round 0) | IoC, bigram, trigram | 400, 400, 400 | one climb of each of the 8 starts, all from the empty plugboard |
| kick (round r) | IoC, bigram, trigram | 200, 300, 400 | one child of each of the top 4 states |

Round 0 spends `26^3 x 8 x ~1201` message trials (~169M, virtually constant
in length: cost per message grows linearly while per-position overhead does
not). A kick round keeps the top `keep = 4` states of every position and
spawns `kids = 2` children of each by disconnecting one random plugboard cable
and re-climbing — ~127M trials at n = 250. Nothing is ever discarded across
positions, and the pool winner is offered to the workspace incumbent after
every round.

Determinism: every climb of global candidate `base + j` is seeded with
`seed_base + base + j`, so a round's result is independent of batch size and
worker count. `tests/test_search.py` pins the field math, the confidence rule
and cross-process reproducibility.

### Stopping without the key: the confidence rule

The hunt must end without an oracle. `FieldHunt.confidence()` fires when the
best candidate clears two calibrated bars:

* `englishness >= accept_eng(n)`, a length-banded threshold that sits between
  the wrong-candidate ceiling and the true-candidate minimum (measured over 8
  instances x 16 repetitions per length, p = 10):

  | length | wrong ceiling | solved minimum | threshold |
  |--------|---------------|----------------|-----------|
  | 250 | <= 0.35 | >= 0.69 | 0.55 |
  | 150 | <= 0.46 | >= 0.95 | 0.65 |
  | 90 | <= 0.64 | >= 0.97 | 0.78 |
  | 60 | <= 0.74 | >= 0.99 | 0.85 |
  | 45 | <= 0.88 | ~1.00 | 0.92 |
  | < 40 | - | - | never |

* `gap_z >= 3.0`: the field best in standard deviations above the mean of the
  top-64 candidate-best scores (the wrong-candidate plateau). A true setting
  that is still climbing clears the plateau; a stalled artefact does not.

The dominant false-positive mode is a *near-solve*: a winner at ~0.8 accuracy
whose climb has stalled. Before accepting, the rule therefore runs a bounded
*refine at the winner* — local kick rounds plus fresh plugboard restarts (half
empty, half random, 4 per refresh) at the confident position,
`field_refine_iters = 8` iterations with `field_refine_patience = 3` — then
re-reads confidence; the hunt accepts only if the rule fires again. A plateau
artefact loses its gap during the refine and the field keeps working.

An optional neural gate (`Params.field_accept_pred`) additionally demands that
the character-CNN accuracy estimate of the winner clear a threshold before
accepting. It is **disabled by default** (`None`): on the calibration grid it
false-rejected a true solve whose window both the CNN and the trigram score
underrate (true accuracy 1.0 vs prediction 0.78 against a 0.85 bar) and never
rescued the plateau case the refine could not. It remains as a knob where a
false accept is worse than extra rounds.

Budgets never cut a round in half: one FIELD call is one whole round, so a run
may overshoot its nominal budget by up to one round. The v2 experiments use
`budget = 400_000` (tier 1) and `1.5e9` (tier 2: round 0 plus ~10 kicks of
headroom at n = 400). When start positions are known (tier 1) the field is a
single row and the same machinery reduces to an 8-start progressive climb run
for 10^4-10^5 evaluations. Tier-3 problems are excluded (`field_available()`
returns false): with rings unknown the repair of the phase (turnover) seams is
RING's job, and the coarse ring-field analogue of round 0 is blind at p = 6
(every top-row candidate reads near-random; see the tier-3 notes in
[walkthrough.md](walkthrough.md)).

## Policies over the same actions

**Unstructured baselines** (`random`, `brute`, `sa_full`, `ga_full`) search
the whole key (rotor order/rings/positions per what is unknown + plugboard)
in `full_slice`-sized slices until the budget or the (brute) space is
exhausted. `brute` enumerates positions x rings x orders with an empty
plugboard — the plugboard is never searched (1.5e14 pairings per setting);
it is the uninformed reference point.

**Fixed schedules** (`ScheduledPolicy`): round-robin of one SCREEN, then
`probes = 3` PROBE batches, then `refines = 6` refinements cycling through
the strategy's operator — `hc` = (HC,), `sa` = (SA,), `ga` = (GA,), `hybrid`
= (HC, SA, HC, GA). After `stall = 12` non-improving refinement steps it
polishes (and ring-tunes once). The schedule is blind to search state.

**Field policy** (`FieldPolicy`, v2): replaces screen-probe-refine with FIELD
rounds until the confidence rule accepts the winner, then ring-tunes (when
rings are unknown) and polishes the incumbent in large tail slices
(`tail_scale = 32`). `FIELD = 7` is an extension action *outside* the
seven-entry controller action space, executed by `Workspace.field_step()`; v1
controllers, the 21-feature vector and `controller.pt` therefore remain
valid, and the field runs through the same workspace plumbing (history,
incumbent, budgets, oracle accounting). Benchmarks `tier1f`/`tier2f` run this
policy; promoting FIELD into the learned action space is future work.

**Rule controller** (`agent/rules.py`, thresholds `eng_exploit = 0.85`,
`probe_promising = 0.55`, `stall = 6`), in priority order:

1. Empty pool -> SCREEN.
2. Incumbent englishness >= 0.85 -> RING once if rings unknown, else POLISH.
3. Best fresh probed candidate with normalised probe IoC >= 0.55 -> refine
   with the current operator family (HC -> SA -> GA, advancing on a
   `stall`-step no-improvement run; if best englishness >= 0.5 the family
   step goes to RING/POLISH instead of switching operator).
4. Otherwise PROBE if possible, then SCREEN, else refine with the family.

**Learned controller** (`agent/learned.py`): a Q-network `Q(s, a)` over the
same seven actions. State features (`agent/features.py`, 14 + 7 = 21 inputs,
scaled to roughly [0, 1]):

| # | feature | content |
|---|---------|---------|
| 0 | `log_length` | log10(message length) / 3 |
| 1-3 | `tier1..tier3` | one-hot tier |
| 4 | `budget_used` | evals / budget |
| 5 | `screen_fraction` | share of rotor orders screened |
| 6 | `pool_probed` | probed share of pool |
| 7 | `has_unprobed` | PROBE available |
| 8 | `top_probe_ioc` | best probe IoC mapped from random..English to [-0.5, 1.5] |
| 9 | `pool_mean_refines` | mean refinement count / 5 |
| 10 | `best_englishness` | incumbent trigram englishness |
| 11 | `stall` | non-improving refine steps / 20 |
| 12 | `last_gain` | incumbent improvement of last action x 10 |
| 13 | `ring_available` | RING valid |
| 14-20 | `last_<action>` | one-hot last action |

Training is fitted Monte-Carlo policy iteration. The target for a taken
action is the *cost-to-go*: evaluations from that state until the oracle
first reports >= 0.9 accuracy, as a fraction of the budget; unsolved episodes
are charged `UNSOLVED_PENALTY = 2.0` budgets. Each iteration rolls out
`episodes_per_config` episodes per training configuration with the behaviour
policy (rule controller in iteration 0, then the current network, both mixed
with `epsilon = 0.25` random valid actions), appends all transitions to a
growing replay set, and fits the network with Adam (lr 2e-3, weight decay
1e-5, smooth-L1 loss, batch 256, `epochs` passes). At test time the policy is
greedy: `argmin_a Q(s, a)` over valid actions. Training instances come from
the `train` split only; the benchmark uses the disjoint `test` split.
Configurations (`cli.CONTROLLER_CONFIGS`, tuples (tier, length, plugs,
budget)):

| Tier | Length | Plugs | Budget |
|------|--------|-------|--------|
| 1 | 75  | 10 | 500,000 |
| 1 | 150 | 10 | 300,000 |
| 2 | 150 | 6  | 8,000,000 |
| 2 | 150 | 10 | 8,000,000 |
| 2 | 250 | 6  | 8,000,000 |
| 2 | 250 | 10 | 8,000,000 |
| 2 | 400 | 10 | 8,000,000 |
| 3 | 400 | 6  | 30,000,000 |

The distribution deliberately spans all three tiers. After the first
benchmark round (tiers 1-2 only) the learned policy failed out of
distribution on tier 3 (0/4); retraining with a tier-3 row improved the
hard in-distribution cells (400 letters x 10 plugs: 58% -> 75%) but did
not fix tier 3 (still 0/4) - a measured negative result: naive
distribution widening plus fitted Monte-Carlo does not close the gap;
the tier-3 regime likely needs tier-3-weighted replay or a different
cost-to-go parameterisation (see the README roadmap).

CLI defaults: `--episodes 12`, `--iterations 4`, `--epochs 60`, `--seed 0`.
History (episodes, solved, transitions, loss per iteration) is saved inside
`models/controller.pt` and surfaced by `GET /api/results`.

## Enigma M4 (`crypta/enigma/m4.py`, `m4_kernels.py`)

The simulator also implements the four-wheel Kriegsmarine M4: wheels VI-VIII
(double-notched - they turn over at both M and Z) in the three moving slots,
a stationary Greek wheel (Beta/Gamma) leftmost, and a thin reflector
(B-Thin/Bruno or C-Thin/Caesar). The Greek wheel and the thin reflector
never step; everything else follows the same stepping rules as Enigma I
including double stepping. Keys use a 48-int layout (four wheels, rings,
positions, thin reflector, plugboard). `M4Key.parse("Beta VI VII VIII",
"AAAA", "AAAA")` builds one; `M4Machine` is the readable reference,
`m4_kernels.decrypt_direct_m4` / `scrambler_table_m4` are the compiled
kernels, and `tests/test_m4.py` cross-checks all of it against `py-enigma`
on randomized keys (25 seeds). The attack stack (screening, PROBE,
controllers) remains Enigma I-only; M4 cryptanalysis is future work.

## Confidence-weighted budget allocation

`Workspace.step(action, scale)` accepts a budget multiplier for refinement
slices (HC/SA/GA/POLISH, and the polish half of RING): 0.5 halves the slice,
2.0 doubles it. Policies may return `(action, scale)` instead of a bare
action. `agent/rules.py::RuleControllerBudgeted` (policy name `rules-b`,
benchmark experiment `rulesb`) uses observable confidence only:

- x2.0 when the last refinement improved the incumbent by > 0.02
  englishness, or the incumbent reads >= 0.7 English - double down on a hot
  streak;
- x0.5 after three non-improving refinements - shrink slices and spread the
  budget across more candidates;
- x1.0 otherwise.

The learned controller still chooses among unscaled actions (extending its
action space with continuous scales is future work); `rulesb` measures
whether the allocation heuristic alone beats fixed slices.

## Neural quality estimator

`scoring/neural.py` trains a small character CNN (embedding 26 -> 32, three
Conv1d layers, kernel 5, dilations 1/2/4, 64 channels, mean+max pooling,
sigmoid head) to regress **character accuracy of a decryption from the
decryption text alone**. The search never calls it (n-gram scores cost one
lookup per letter; a network call per candidate would not); it backs the
`confidence` field of `crypta solve` and the API, and is compared against
trigram englishness as an accuracy predictor in `results/scorer_eval.json`.

Training data are realistic *partial* decryptions: encipher a plaintext
window (30-300 letters, `lm` split) under a random key, decipher under a
corrupted copy, label with true accuracy. Corruption (`_corrupt`):

| Corruption | Probability | Effect |
|------------|-------------|--------|
| each true plug survives with q ~ U(0, 1) | always (q drawn per sample) | partially solved plugboard |
| wrong pairs added among free letters (up to 10 total) | always | spurious plugs |
| right ring+start position shifted together by d | 0.2 | correct text until the turnover point, garbage after |
| start position replaced | 0.1 | entirely wrong rotor setting |

Optimizer AdamW (lr 2e-3, weight decay 1e-4) with OneCycleLR (max lr 3e-3),
batch 128, one message length per batch so no padding is needed. CLI:
`crypta train-scorer --samples 120000 --epochs 6`. Validation uses the
disjoint `val` split; `evaluate` fits the best affine map englishness ->
accuracy on the same data, which favours the baseline, and reports MAE and
Spearman correlation for both predictors to `results/scorer_eval.json`.
