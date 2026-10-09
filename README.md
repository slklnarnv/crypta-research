# CRYPTA

A program that attempts to break Enigma messages without knowing the key,
and a benchmark comparing how well different search strategies do it.

A direct search over this keyspace is hopeless, so CRYPTA - like every
modern Enigma attack - decomposes the problem: an index-of-coincidence
screen first narrows down the rotor settings, then local search recovers
the plugboard. On top of that pipeline CRYPTA defines a shared action
space and runs three controllers on it - a fixed schedule, a hand-written
rule set, and a neural network trained by fitted Monte-Carlo policy
iteration (~290 self-generated training episodes, training-split books
only; the benchmark uses a disjoint test split).

The benchmark asks one question: does the learned controller recover keys
at a lower evaluation cost than the fixed strategies - and does it
transfer across three key-recovery tiers of increasing difficulty?

Inspired by Veritasium's Enigma video and other Enigma documentaries.
The implementation was also validated against real WWII ciphertexts -
see *Real wartime ciphers*.

## What it does

```
                    pool of rotor settings (order, rings, positions)
                                      |
   ciphertext -----> SCREEN --------> PROBE --------> HC / SA / GA ----> RING / POLISH
                    IoC scan of      short IoC        plugboard search   ring + plugboard
                    all 26^3 start   plugboard        on the best        cleanup of the
                    positions per    climb on the     pool candidates    incumbent key
                    rotor order      top candidates
                                      |
                    actions are chosen per step by a controller:
                    fixed schedule | rules | learned Q(s,a)   (see docs/method.md)
```

One *evaluation* = decrypt the whole message under one candidate key and score
it. Evaluation counts are the hardware-independent cost metric everywhere.

## Quickstart

Windows paths shown; requires Python >= 3.11.

```console
git clone <repo-url> crypta
cd crypta
python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]

crypta build-ngrams
crypta encrypt "ATTACKATDAWN" --rotors "I II III" --rings AAA --positions AAA
BZHGNOCRRTCM

crypta solve HFVECUDPUQNWDNXQFPCEVYDIOXBBQTUJQWUJTUFPCKMTOBEYIHYGHKEZFCHTNEGDVLAVEMLYGBRSJLOXVSEV --rotors "II IV V" --rings BUL --positions WXC --budget 400000
```

The last command recovers the key `II IV V / BUL / WXC` with plugboard
`AV BS CG DL` from an 84-letter ciphertext; with the rules controller it used
about 4.0e5 evaluations and printed:

```json
{
  "policy": "rules",
  "key": {"reflector": "B", "rotors": "II IV V", "rings": "BUL",
          "positions": "WXC", "plugboard": "AV BS CG DL"},
  "plaintext": "THEMESSAGEREADS...",
  "englishness": 1.0113,
  "evals": 400290,
  "solved_heuristic": true
}
```

Serve the API (see `docs/api.md`; serves a built dashboard at `/` when
`frontend/dist` exists):

```console
crypta serve            # http://127.0.0.1:8000, OpenAPI docs at /docs
```

## Key-recovery tiers

| Tier | Known to the analyst                    | Unknown                                  | Benchmark budget |
|------|-----------------------------------------|------------------------------------------|------------------|
| 1    | rotor order, rings, start positions     | plugboard                                | 400,000 evals    |
| 2    | rotor order, rings                      | start positions, plugboard               | 8,000,000 evals  |
| 3    | reflector only                          | rotor order, rings, positions, plugboard | 30,000,000 evals |

## Real wartime ciphers

Sanity check against real history: the original U-264 ciphertext
(intercepted November 1942, broken in 2006 by Stefan Krah's M4 project)
fed to the M4 implementation with the published settings reproduces the
known plaintext: "VON VON JLOOKS ... BEI ANGRIFF UNTER WASSER
GEDRUECKT ..." - see `tests/test_u264.py`.

Also tried P1030680 (U-534, May 1945): a 72-letter message that has
never been broken. It is from the "Thetis" key net, whose codebooks are
lost, and it is the same message featured in the Veritasium video. My
attempt (German trigram scoring plus plugboard hill climbing over a sample
of the search space) found nothing - expected at this length. The attack
is seeded and resumable: `crypta/attacks/p1030680.py`.

## Methods overview

- **Screening by IoC.** The index of coincidence is invariant to any
  relabelling of letters, so all 26^3 start positions of a rotor order can be
  scored with an empty plugboard.
- **PROBE reranking.** Raw IoC ranks the true setting poorly once ~10 plugs
  are in the true key; a 600-evaluation plugboard climb on the top candidates
  re-prioritises the pool before expensive refinement (see docs/method.md).
- **Plugboard search.** Hill climbing, simulated annealing and a GA over the
  plug-pair neighbourhood, evaluated against a precomputed scrambler table so
  one evaluation is three table lookups per letter.
- **RING equivalence.** Ring setting and start position of a rotor are
  co-shifted, which leaves the first-letter wiring unchanged and only moves
  turnover points — searched exhaustively instead of jointly.
- **Controllers.** A fixed round-robin schedule, a rule-based controller, and
  a learned action-value network trained on cost-to-go targets (evaluations
  still needed to recovery), all drawing from the same seven actions.
- **`rules-b` budget scaling.** A variant of the rule controller that sizes
  each refinement slice 0.5x/1x/2x by observed progress; measured
  separately as the `rulesb` experiment.

## Benchmark summary

Results below are generated (`crypta bench …`, `crypta figures`; 1,768 runs on
a 16-core consumer CPU). Success = character accuracy ≥ 0.9 within the tier
budget (common random numbers across policies; see `docs/reproducing.md`).
"Median evals" is the median evaluation count at which solved runs first
reached ≥ 0.9 accuracy, on tier 2. Sample sizes: 96 runs per policy on
tier 1, 72 on tier 2, 4 on tier 3 (all ten policies on tiers 1-2, four
on tier 3). Wilson 95% intervals on tier-2 success are roughly ±11
points. The learned rows are from the retrained controller whose
training distribution includes tier 3.

| Policy  | tier 1 | tier 2 | tier 3 | median evals (tier 2) |
|---------|-------:|-------:|-------:|----------------------:|
| random  | 0%  | 0%  | n/a | –         |
| brute   | 0%  | 0%  | n/a | –         |
| sa_full | 18% | 3%  | n/a | 4,225,000 |
| ga_full | 8%  | 10% | n/a | 2,943,156 |
| hc      | 32% | 64% | 50% | 201,000   |
| sa      | 20% | 65% | n/a | 217,728   |
| ga      | 8%  | 60% | n/a | 217,680   |
| hybrid  | 14% | 62% | 50% | 200,768   |
| rules   | 22% | 62% | 25% | 81,062    |
| learned | 17% | 57% | 0%  | 97,580    |
| rules-b | n/a | 61% | n/a | 80,871    |

Findings, stated plainly:

1. **The decomposition is the decisive factor.** Unstructured search over the
   full key (random, brute, whole-key SA/GA) solves almost nothing within
   budget, while every decomposed strategy solves 60–65% on tier 2.
2. **Adaptive controllers buy speed, not success.** On tier 2, success rates
   of all structured strategies are statistically indistinguishable - paired
   McNemar tests on the common-random-number runs: learned vs hc 3 vs 8
   discordant (exact p = 0.23), learned vs rules p = 0.34 - but the adaptive
   controllers reach their solutions with ~2.2–2.7× fewer median evaluations
   than the fixed schedules. On tier 1 the learned controller is
   significantly *worse* than plain HC (20 vs 5 discordant, p = 0.004).
3. **The learned controller does not generalize to tier 3 — and a retraining
   round with tier-3 episodes did not fix it.** It still solves 0% of tier 3
   (fixed schedules: 50%). Widening the training distribution improved the
   hard 400-letter/10-plug tier-2 cell (58% → 75%) but not the transfer
   gap; tier-weighted replay is the next candidate.
4. **PROBE reranking is what makes 10-plug screening feasible**: raw IoC puts
   the true start position at median rank ~1,600 (10 plugs, 250–400 letters)
   and the 600-evaluation probe climb pulls it to ~0–14 (72-row study in
   `results/screening.json`).

![Tier-2 success rate by message length](results/figures/success_by_length_tier2.png)

![Tier-2 ECDF of evaluations to solve](results/figures/ecdf_tier2.png)

## Repository layout

```
crypta/
  enigma/       Enigma I simulator: readable reference + numba kernels
  scoring/      n-gram tables, corpus splits, neural accuracy estimator
  search/       operators, workspace/action model, strategies, solve
  agent/        state features, rule controller, learned controller
  bench/        seeded instances, experiment runner, summaries
  parallel.py   single-threaded worker pools sized to the machine
  cli.py        `crypta` command-line entry point
docs/           architecture.md, method.md, reproducing.md, api.md
frontend/       optional dashboard; `crypta serve` serves frontend/dist when built
data/           Gutenberg corpus splits (downloaded on first use) + cache .npy
models/         generated: ngrams.npz, scorer.pt, controller.pt
results/        generated: *.jsonl, screening.json, scorer_eval.json, figures/
tests/          simulator correctness vs reference and py-enigma
```

## CLI cheatsheet

| Command | Purpose | Notable flags (defaults) |
|---------|---------|--------------------------|
| `crypta encrypt TEXT` | encrypt/decrypt with an explicit key | `--rotors` ("I II III"), `--rings` ("AAA"), `--positions` ("AAA"), `--plugs` (""), `--reflector` ("B") |
| `crypta build-ngrams` | download corpus, build n-gram tables | – |
| `crypta train-controller` | fitted MC policy iteration | `--episodes` (12), `--iterations` (4), `--epochs` (60), `--workers` (auto), `--seed` (0) |
| `crypta train-scorer` | neural decryption-quality estimator | `--samples` (120000), `--epochs` (6), `--seed` (0) |
| `crypta bench EXPERIMENT` | run `tier1`/`tier2`/`tier3`/`screening` | `--workers` (auto), `--seeds` (per experiment) |
| `crypta figures` | render plots + tables from `results/` | – |
| `crypta solve CIPHERTEXT` | recover the key | `--rotors --rings --positions` (known parts), `--reflector` ("B"), `--budget` (8000000), `--policy` ("rules") |
| `crypta serve` | start the API (and dashboard if built) | `--host` (127.0.0.1), `--port` (8000) |

## Roadmap

Delivered since the first release:

- **Enigma M4 in the kernels** - wheels VI-VIII (double-notched), stationary
  Greek wheels Beta/Gamma, thin reflectors; readable machine + compiled
  kernels, cross-checked against py-enigma (`crypta/enigma/m4*.py`). The
  attack stack remains Enigma I-only; M4 cryptanalysis is future work.
- **Confidence-weighted budget allocation** - `Workspace.step(action, scale)`
  lets a policy size its refinement slices; `rules-b` doubles down on
  improvements and shrinks slices on stagnation; measured by
  `crypta bench rulesb` (see results).
- **Wider controller training** - the learned controller now trains on a
  distribution spanning tiers 1-3 (including the 30M-budget tier-3
  regime). This improved the hard 400-letter/10-plug tier-2 cell
  (58% -> 75%) but did NOT close the tier-3 transfer gap - the benchmark
  table above already reflects the retrained controller, and tier 3 is
  still 0/4.

Next candidates: continuous budget shares for the learned controller,
Enigma M4 cryptanalysis, more seeds for tighter intervals.

## Acknowledgements

- [Veritasium](https://www.veritasium.com/) - the Enigma video that started
  this project;
- [Jared Owen](https://www.youtube.com/watch?v=ybkkiGtJmkM) - Enigma working
  principle animation
- [The Crypto Museum](https://www.cryptomuseum.com/crypto/enigma/index.htm) -
  rotor wirings, model history, U-534 message archive
- [Michael Hoerenberg](https://enigma.hoerenberg.com/) - the U-534 messages
  and the documentation of P1030680
- [Dirk Rijmenants](https://www.ciphermachinesandcryptology.com/en/m4project.htm) -
  simulator docs, and the U-264 settings used in our tests
- [Stefan Krah](https://www.bytereef.org/m4_project.html) - M4 Message
  Breaking Project; its hill-climbing attack is what our plugboard search
  follows, and it broke the U-264 message
- [Project Gutenberg](https://www.gutenberg.org/) - English and German corpora
- [py-enigma](https://py-enigma.readthedocs.io/) - independent simulator,
  used as the oracle in our tests
## License

MIT

<!-- ============================================================
INTRO VARIANTS (temporary) - four drafts of the intro above.
Keep one, paste it over the current intro, then delete the
unwanted ones and this whole comment block.
============================================================ -->

<!-- V0 - original (dense, technical) -----------------------------------------------------------
Learning to select cryptanalytic search strategies for Enigma key recovery.
CRYPTA breaks Enigma I ciphertexts by decomposing the problem — rotor settings
screened by index of coincidence, plugboards refined by n-gram-guided local
search — and treats the *orchestration* of those search operators as a
sequential decision problem. Seven macro-actions (SCREEN, PROBE, HC, SA, GA,
RING, POLISH) are available to every solver; a hand-written rule controller
and a Q-function trained by fitted Monte-Carlo policy iteration decide which
one runs next. Unstructured full-key baselines (random search, brute force,
whole-key annealing and GA) share the same kernels, so the comparison isolates
the value of the decomposition and the decisions.

**Research question.** Does an adaptive controller that watches the search
state recover Enigma keys with fewer decryption evaluations than fixed
schedules and unstructured baselines, across three key-recovery tiers?
---------------------------------------------------------------- -->

<!-- V1 - plain / ELI5 -----------------------------------------------------------
A program that breaks Enigma-encrypted messages without knowing the key,
and a benchmark comparing how well different search strategies do it.

Enigma has far too many possible keys to try them all. But the search
splits up nicely: a statistical filter first finds the likely rotor
settings, then local search finds the plugboard wiring. CRYPTA implements
that pipeline and lets three "brains" run it - a fixed schedule, a
hand-written rule set, and a small neural network trained on millions of
practice puzzles. The benchmark answers one question: does the learned
brain find keys with less work than the hand-written approaches?
---------------------------------------------------------------- -->

<!-- V2 - technical -----------------------------------------------------------
A program that attempts to break Enigma messages without knowing the key,
and a benchmark comparing how well different search strategies do it.

The keyspace is about 10^23 settings - far beyond enumeration. CRYPTA is
built on the standard ciphertext-only decomposition: an index-of-coincidence
screen over all rotor positions of each wheel order, followed by plugboard
recovery via n-gram-guided local search. Around that pipeline it defines a
shared action space (SCREEN, PROBE, plugboard hill climbing / simulated
annealing / genetic search, ring recovery, polish) and three controllers
that allocate the shared evaluation budget across it: a fixed schedule, a
hand-written rule controller, and a Q-function learned by fitted
Monte-Carlo policy iteration on ~290 self-generated training episodes
(~170k recorded decisions; training-split books only, benchmark on a
disjoint test split).

The benchmark then asks one question: does the learned controller recover
keys at a lower evaluation cost than the fixed strategies - and does it
generalize across three increasingly difficult key-recovery tiers?
---------------------------------------------------------------- -->

<!-- V3 - middle register (current live intro) -----------------------------------------------------------
A program that attempts to break Enigma messages without knowing the key,
and a benchmark comparing how well different search strategies do it.

A direct search over this keyspace is hopeless, so CRYPTA - like every
modern Enigma attack - decomposes the problem: an index-of-coincidence
screen first narrows down the rotor settings, then local search recovers
the plugboard. On top of that pipeline CRYPTA defines a shared action
space and runs three controllers on it - a fixed schedule, a hand-written
rule set, and a neural network trained by fitted Monte-Carlo policy
iteration (~290 self-generated training episodes, training-split books
only; the benchmark uses a disjoint test split).

The benchmark asks one question: does the learned controller recover keys
at a lower evaluation cost than the fixed strategies - and does it
transfer across three key-recovery tiers of increasing difficulty?
---------------------------------------------------------------- -->
