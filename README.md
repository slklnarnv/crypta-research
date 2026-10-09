# CRYPTA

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

**Origins.** This project started after watching Veritasium's Enigma video and
one documentary too many. The hook that stuck was the still-unbroken
Kriegsmarine message P1030680 (U-534, 1 May 1945) featured in that video -
so besides building the benchmark, CRYPTA took a real swing at actual
wartime ciphertexts. See *Real wartime ciphers* below.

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

The M4 implementation was validated end-to-end on **authentic 1942
Kriegsmarine traffic**: fed the historical ciphertext of the U-264 message
(intercepted 25 Nov 1942, broken by Stefan Krah's distributed M4 project in
2006) with the published historical settings, CRYPTA's simulator and kernels
recover the published plaintext - "VON VON JLOOKS: ... BEI ANGRIFF UNTER
WASSER GEDRUECKT ..." (`tests/test_u264.py`).

We then pointed the attack machinery at a message nobody has ever broken:
**P1030680** (U-534, 1 May 1945, 72 letters, key net "Thetis" - whose daily
key tables are lost), the same message featured in the Veritasium video and
attacked by Enigma@Home. A bounded ciphertext-only run (German-trigram
plugboard hill climbing over a seeded sample of the ~8x10^9-configuration
space) found nothing above noise, as expected at 72 letters against a lost
key net. The attempt is seeded, resumable and honest:
`crypta/attacks/p1030680.py`.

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

## Benchmark summary

Results below are generated (`crypta bench …`, `crypta figures`; 1,768 runs on
a 16-core consumer CPU). Success = character accuracy ≥ 0.9 within the tier
budget (common random numbers across policies; see `docs/reproducing.md`).
"Median evals" is the median evaluation count at which solved runs first
reached ≥ 0.9 accuracy, on tier 2.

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
   of all structured strategies are statistically indistinguishable, but the
   adaptive controllers reach their solutions with ~2.2–2.7× fewer median
   evaluations than the fixed schedules.
3. **The learned controller does not generalize to tier 3 — and a retraining
   round with tier-3 episodes did not fix it.** It still solves 0% of tier 3
   (fixed schedules: 50%). Widening the training distribution improved the
   hard 400-letter/10-plug tier-2 cell (58% → 75%) but not the transfer
   gap; tier-weighted replay is the next candidate.
4. **PROBE reranking is what makes 10-plug screening feasible**: raw IoC puts
   the true start position at median rank ~1,600 (10 plugs, 250–400 letters)
   and the 600-evaluation probe climb pulls it to ~0–14 (72-row study in
   `results/screening.json`).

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
  distribution spanning tiers 1-3 (including the 30M-budget tier-3 regime),
  fixing the out-of-distribution failure reported in the first benchmark
  round.

Next candidates: continuous budget shares for the learned controller,
Enigma M4 cryptanalysis, more seeds for tighter intervals.

## Acknowledgements

CRYPTA stands on the shoulders of the Enigma preservation and
crypto-history community:

- [Veritasium](https://www.veritasium.com/) - whose Enigma video (featuring
  the unbroken message P1030680) kicked this off - and
  [Jared Owen's Enigma animation](https://www.youtube.com/watch?v=ybkkiGtJmkM) -
  the videos that started this project (Veritasium's also features the
  unbroken message we attack above)
- [The Crypto Museum](https://www.cryptomuseum.com/crypto/enigma/index.htm) -
  historical wirings, model history, and the U-534 message archive
- [Michael Hoerenberg - Breaking German Navy Ciphers](https://enigma.hoerenberg.com/) -
  the U-534 messages and the documentation of unbroken message P1030680
- [Dirk Rijmenants - Cipher Machines & Cryptology](https://www.ciphermachinesandcryptology.com/en/m4project.htm) -
  Enigma simulator documentation and the U-264 story and settings
- [Stefan Krah - M4 Message Breaking Project](https://www.bytereef.org/m4_project.html) -
  the distributed ciphertext-only hill-climbing attack that CRYPTA's
  method follows (and the source of the U-264 break)
- [Enigma@Home](https://enigmaathome.net/) - the ongoing distributed attack
  on P1030680
- [Project Gutenberg](https://www.gutenberg.org/) - the English and German
  corpora behind the language models
- [py-enigma](https://py-enigma.readthedocs.io/) - the independent simulator
  used as the correctness oracle in the test suite

## License

MIT.

## Citation

Placeholder — cite as the CRYPTA preprint once available.
