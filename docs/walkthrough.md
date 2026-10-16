# CRYPTA walkthrough - from zero to "I can defend this in an interview"

One document that explains every part of CRYPTA at three depths: plain
English first, engineering detail second, and a two-sentence recruiter pitch
at the end of each section. Deeper companions: `architecture.md` (module
map), `method.md` (cryptanalysis detail), `reproducing.md` (pipeline
commands), `api.md` (HTTP contract).

**Resume bullet**

> Built CRYPTA, an AI-guided Enigma cryptanalysis engine: Numba-accelerated
> simulator and search kernels, index-of-coincidence screening with a PROBE
> reranking stage, and three search controllers (fixed schedules, rule-based,
> learned Q-network) benchmarked over 1,768 seeded ciphertexts; the learned
> controller matched fixed-strategy success while using ~2.2x fewer median
> evaluations, and a React dashboard races the strategies live.

**Interview one-liner**

> "Breaking Enigma is not one hard search but a pipeline of small ones, so I
> made the pipeline's decisions - which operator runs next - the learning
> problem, and measured whether a learned controller spends budget better
> than fixed schedules."

---

## 1. The story in one paragraph

Enigma I was the German military's three-rotor cipher machine of WWII: a
plugboard, three rotors and a reflector changed the substitution alphabet on
every keypress. Bletchley Park broke it with the Bombe, an electromechanical
search machine that needed cribs (guessed plaintext) and a hand-designed
menu of hypotheses. Modern cryptanalysis (Gillogly 1995 onward) dropped the
crib: stage the attack - rotor settings first, scored by an alphabet-agnostic
statistic, then plugboard by local search. CRYPTA implements that staged
attack and asks the question the literature leaves implicit: given a shared
budget of full-message decryptions, which operator should run next? It ships
seven operators, three controllers that choose among them (a blind fixed
schedule, a rule-based cryptanalyst, and a learned Q-network), an evaluation
harness of 1,768 runs, and a paper. The answer is measured, not marketed:
the learned controller matches fixed strategies' success rate but reaches
its solutions with ~2.2x fewer median evaluations - and fails to generalize
to a tier it never saw in training, which the paper reports.

**Recruiter version:** "Enigma breaking is a staged search; I built the whole
pipeline and then made the scheduling of its stages a machine-learning
problem, benchmarked honestly across 1,768 attacks."

## 2. Enigma from zero

Machine and key live in `crypta/enigma/`. The full daily key is one integer
array of length 36 (`machine.py`):

```
[0:3]   rotor order      e.g. (1, 3, 4) -> II IV V   (left, middle, right)
[3:6]   ring settings    BUL                         (Ringstellung)
[6:9]   start positions  WXC                         (window letters)
[9]     reflector        0 = UKW-B, 1 = UKW-C
[10:36] plugboard        an involution: plug[a]==b <=> plug[b]==a
```

Rendered: `UKW-B | II IV V | rings BUL | pos WXC | plugs AV BS CG DL`.

- **Rotors** are fixed permutations of A-Z (historical wirings in
  `wiring.py`); each letter entering a rotor is permuted relative to the
  rotor's current offset, which is why the alphabet changes every keypress.
- **Reflector (UKW)** bounces the current back through the rotors. It is a
  fixed-point-free involution: no letter maps to itself and A->X implies
  X->A. This is why no Enigma letter ever encrypts to itself (a cryptanalytic
  gift) and why **decrypt == encrypt** - the machine is its own inverse.
- **Plugboard** swaps up to 13 letter pairs before and after the rotor path;
  with 10 cables it is the dominant key component.
- **Ring settings** rotate each rotor's wiring relative to its turnover
  notch. The left ring is redundant with the left start position (nothing to
  its left ever steps), which CRYPTA exploits: it screens with ring A and
  recovers effective rings later.
- **Double stepping** (`_step` in `machine.py` and the identical Numba
  kernel): normally only the right rotor advances, but when the middle rotor
  sits on its own notch it steps together with the left rotor on the next
  press - the middle rotor advances twice in two presses. Windows go
  `ADU -> ADV -> AEW -> BFX` for rotors I II III; `tests/test_enigma.py`
  asserts exactly this.

The readable `EnigmaMachine` class is the specification; the compiled kernels
must match it bit-for-bit, and `tests/test_enigma.py` proves they also match
the independent third-party `py-enigma` package on randomized keys.

**Recruiter version:** "Enigma is a set of rotating permutations plus a
plugboard; the machine is self-inverse and its state changes with every
letter. I implemented it twice - once for clarity, once for speed - and
proved the two agree letter-for-letter with an independent implementation."

## 3. Why brute force dies

Count the keys for the hardest tier (all but the reflector unknown):

```
rotor orders       5*4*3              =        60
rings (mid+right)  26^2               =       676
start positions    26^3               =    17,576
plugboard          10 of 325 pairs    ~  1.5 x 10^14
total              ~ 1.07 x 10^23          (Table 1 of the paper)
```

One **evaluation** - CRYPTA's cost unit everywhere - is: plug a candidate
key into the machine, decrypt the entire ciphertext, score the output
(Section 5). The compiled kernels make one evaluation roughly three table
lookups per letter, hundreds of thousands per second per core. But
8,000,000 evaluations (the tier-2 budget) is still nothing against 10^23:
random and exhaustive search solve **0%** of tier-2 instances
(`results/tier2.jsonl`). The measured kernels run ~252x faster than the pure
Python class (`numbers.py::_numba_speedup`) - and even that only buys
microseconds per evaluation, not the missing orders of magnitude. The only
way through is structure, which is the next section.

**Recruiter version:** "The key space is 10^23; even at half a million
decryptions per second you cannot enumerate it. The whole project is about
spending a tiny budget on the right sub-problems."

## 4. The decomposition trick - and why PROBE exists

Classic staged attack, implemented in `search/workspace.py` and
`search/ops.py`:

1. **SCREEN** - for each rotor order, decrypt the ciphertext from all 26^3
   start positions with an empty plugboard and score each output by the
   index of coincidence (IoC). IoC asks: do the letter frequencies clump
   like English? Crucially, IoC is invariant to any relabelling of letters,
   so it can score a decryption whose plugboard is unknown. Keep the best
   `keep_per_order` (10,000) survivors per order in a pool of at most
   20,000 candidates.
2. **PROBE** - the problem: with all 10 plugs in the true key, the raw IoC
   rank of the true setting collapses. Measured on the screening study
   (`results/screening.json`, 72 instances): the median raw rank of the true
   setting with ten plugs is **1,012**, and the true setting falls outside
   the kept candidates entirely in ~22% of cases (`NScreenRecall` = 77.8%
   survive the top-3,000 cut). PROBE spends a cheap 600-evaluation IoC hill
   climb on each batch of 100 survivors. That tiny climb re-plugs each
   candidate's plugboard, the IoC of a partially-correct decryption jumps,
   and the true setting's median rank after PROBE is **0** - first place.
   On 60.7% of the ten-plug rows it is ranked exactly first (69.6% in the
   top 3).
3. **Refine** - take pool candidates in priority order and hill-climb (or
   anneal, or evolve) their plugboards with real n-gram fitness; the best
   result ever seen becomes the incumbent.
4. **RING / POLISH** - recover the turnover-relevant ring settings (ring and
   position move together, preserving the first-letter wiring), then
   low-temperature annealing plus hill climbing to polish the incumbent.

The moral of the PROBE experiment: a wrong plugboard hides the right rotor
answer. Raw screening is not weak because rotor detection is impossible; it
is weak because the statistic cannot see through ten cables. A
600-evaluation bandage fixes the ranking at a few percent of the cost of one
full refinement.

**Recruiter version:** "I split the monster search into cheap rotor
screening plus plugboard local search, and found empirically that the cheap
screen lies under a full plugboard - so I added a 600-evaluation probe stage
that moves the true answer from rank ~1,000 to rank one."

## 5. The fitness function

`scoring/ngram.py`. Five fitness kinds, all one Numba call on letter-integer
arrays:

| kind | score | used for |
|---|---|---|
| 0 IoC | index of coincidence | screening, PROBE (plugboard-blind) |
| 1 unigram | mean log10 P(c) | available |
| 2 bigram | mean log10 P(c2 given c1) | first refinement stage |
| 3 trigram | mean log10 P(c3 given c1 c2) | refinement, incumbent comparisons |
| 4 quadgram | mean log10 P(c4 given c1 c2 c3) | available |

Tables are conditional log10-probabilities with add-k smoothing (k = 0.5),
built once from ~8M letters of public-domain English (`data/lm.npy`, see
`scoring/corpus.py`). Scores are normalised to **Englishness**:
`z = (v - mean_random) / (mean_english - mean_random)`, with anchors
measured over 400 windows of 400 letters: IoC 0.0384 (random) vs 0.0659
(English) - quoted as 0.0385/0.0660 in the paper. Englishness near 0 reads
as noise, near 1 as English; the incumbent's Englishness is what the
controllers watch and what the solved threshold (0.9) is expressed in.

Why IoC first and trigrams later: IoC ignores which letters appear, only
how clumped they are, so it works through an unknown plugboard; trigrams
know actual letters, so they are sharper - but only once the plugboard is
partially right. The HC operator exploits both: stages IoC -> bigram ->
trigram (`workspace._hc`).

The neural sibling, `scoring/neural.py`, is a small character CNN trained to
regress the character accuracy of a decryption from its text alone, on
realistic partial decryptions (keys corrupted by dropping or randomising
plug pairs, shifted rings, wrong positions). On held-out books it predicts
accuracy with MAE 0.063 / Spearman 0.90, versus MAE 0.088 / 0.83 for the
best affine-mapped trigram englishness (`results/scorer_eval.json`). It is
deliberately not in the search loop (millions of evaluations need table
lookups, not a network); it backs the confidence number in the API and
dashboard.

**Recruiter version:** "The fitness function is an n-gram language model:
does this decrypt look like English? I use an order-invariant statistic for
the early search and a trigram model once letters start being right, plus a
small CNN that estimates how right."

## 6. The seven actions

Every solver is a sequence of these macros (`search/workspace.py`,
`Params` for all numbers):

| action | what it does | cost (evaluations) |
|---|---|---|
| SCREEN | IoC-scan all 26^3 start positions of the next rotor order, keep top 10,000 | 17,576 per order |
| PROBE | 600-eval IoC hill climb on the next batch of 100 unprobed survivors, re-prioritises the pool | <= 60,000 per batch |
| HC | plugboard hill climbing on the pool's best least-refined candidate, staged IoC -> bigram -> trigram | <= 30,000 (3 x 10,000) |
| SA | simulated annealing on the trigram score for that candidate (T 6.0 -> 0.2, message-length-normalised) | 20,000 |
| GA | plugboard genetic algorithm: population 60, tournament 3, elitism 2, pair-preserving crossover, mutation 0.6 | 20,000 |
| RING | search right/middle rings with position co-shifted, then half-budget polish | 675 (+ ~10,000 polish) |
| POLISH | low-temperature annealing + hill climb continuing from the incumbent's plugboard | ~20,000 |

Details that matter:

- **The plugboard neighbourhood** (`ops._apply`) has four move types for any
  letter pair (a, b): connect two free letters, disconnect a pair, re-route
  one end of a pair to a free letter, or swap the partners of two pairs.
  With a fixed rotor setting the per-message scrambler table is precomputed
  once, so each neighbour evaluation costs three lookups per letter.
- **`since_improve`** (the stall counter) is incremented only by
  HC/SA/GA/RING/POLISH and only when the incumbent failed to improve
  (`workspace.step`). SCREEN and PROBE never improve the incumbent by
  design - counting them as stall would trigger polish before a single
  candidate had ever been refined. Fixed schedules stall at 12, the rule
  controller at 6.
- **The candidate pool** always offers the least-refined candidate first,
  ties broken probed-first then by (probe-or-raw) score - so refining never
  starves breadth.

**Budget allocation.** `Workspace.step(action, scale)` lets a policy size
its refinement slices (0.5x / 1x / 2x budget). The `rules-b` policy wraps
the rule controller with a confidence rule: double down (2x) when the
last slice improved the incumbent by > 0.02 englishness or the incumbent
reads >= 0.7; shrink (0.5x) after three non-improving slices. Benchmark
experiment `rulesb` measures whether this beats fixed slices.

**Recruiter version:** "Seven reusable search moves with explicit evaluation
price tags; the interesting design choice is measuring every strategy in the
same currency - full-message decryptions - so comparisons are fair."

## 7. The brains (three controllers plus a budgeted variant)

All three see the same 21-number state vector (`agent/features.py`: log
length, tier one-hots, budget fraction, screen fraction, pool probed
fraction, top probe IoC, mean refines, incumbent englishness, stall, last
gain, ring availability, one-hot last action) - and never the plaintext.
The oracle (character accuracy vs the true key) is used only by the
measurement harness after actions complete; `agent/` code cannot touch it.

1. **Fixed schedules** (`search/strategies.py`): a blind round-robin recipe -
   SCREEN one order, 3 PROBE batches, 6 refinements, polish on 12-step
   stall. The `hc`, `sa`, `ga` policies always pick their own refinement
   move; `hybrid` cycles HC -> SA -> HC -> GA.
2. **Rule controller** (`agent/rules.py`): a cryptanalyst's if-ladder -
   SCREEN when the pool is empty; exploit (RING once, then POLISH) when
   incumbent englishness >= 0.85; refine the best fresh probed candidate
   when its IoC-z clears 0.55; rotate HC -> SA -> GA on 6-step stall; near a
   solution (englishness >= 0.5) polish instead of wandering.
3. **Learned controller** (`agent/learned.py`): a 21 -> 64 -> 64 -> 7 MLP
   `Q(s, a)` predicting the remaining cost-to-go - the fraction of the
   budget still to be spent before recovery, per action; unsolved rollouts
   are charged a 2.0-budget penalty. Training is fitted Monte-Carlo policy
   iteration: roll out episodes on self-generated training-split puzzles
   (behaviour policy = rules with epsilon 0.25, later the network itself),
   label every visited (state, action) with the realised cost-to-go, fit,
   repeat - 6 puzzle configs x 12 episodes x 3 iterations, 15 worker
   processes, ~16 minutes. At test time: argmin_a Q(s, a) over valid
   actions.

4. **`rules-b`** (`agent/rules.py::RuleControllerBudgeted`): the rule
   ladder plus confidence-weighted budget scaling (see Section 6).

**Recruiter version:** "Three controllers choose among the same seven moves
from the same observable state - a fixed recipe, an expert rule ladder, and
a Q-network trained on millions of self-generated search states - and the
oracle never leaks into any of their decisions."

## 8. Full run guide

Every command from nothing to the paper (Windows shell, 16-core machine;
timings measured on this project):

```console
git clone <repo-url> crypta && cd crypta
python -m venv .venv && .venv\Scripts\activate
pip install -e ".[dev]"                     # ~4 min (torch CPU ~200 MB)

crypta build-ngrams                         # 16 Gutenberg books -> models/ngrams.npz
crypta encrypt "ATTACKATDAWN" --rotors "I II III" --rings AAA --positions AAA
                                            # prints BZHGNOCRRTCM (canonical test vector)

crypta train-scorer                         # minutes standalone -> models/scorer.pt
crypta train-controller --episodes 12 --iterations 3
                                            # ~16 min -> models/controller.pt

crypta bench screening                      # 72-row rank study  -> results/screening.json
crypta bench tier1                          # 960 runs, ~5 min   -> results/tier1.jsonl
crypta bench tier2                          # 720 runs, ~50 min  -> results/tier2.jsonl
crypta bench tier3                          # 16 runs, ~11 min   -> results/tier3.jsonl
crypta figures                              # 18 figures + tables.tex + summary.json
                                            #   -> results/figures/
python -m crypta.bench.numbers              # regenerates paper/numbers.tex
cd paper && ..\tools\tectonic.exe main.tex  # ~11 s -> paper/main.pdf (6 pages)

crypta solve "HFVECUDPUQNWDNXQFPCEVYDIOXBBQTUJQWUJTUFPCKMTOBEYIHYGHKEZFCHTNEGDVLAVEMLYGBRSJLOXVSEV" --rotors "II IV V" --rings BUL --positions WXC
                                            # recovers plugs AV BS CG DL from 84 letters (README quickstart)
crypta serve                                # API on 127.0.0.1:8000, dashboard at /
```

Runtimes scale with `--workers` (default: auto-sized to cores and free
memory). Instances are pure functions of (split, tier, length, plugs, seed)
- `bench/instances.py` hashes the tuple to seed every random choice - so
every benchmark run regenerates byte-for-byte anywhere. Full details:
`reproducing.md`.

**Recruiter version:** "The entire study regenerates from two commands and a
seed - language tables, trained models, 2,008 benchmark runs, figures and
the paper - because every instance is a pure function of its seed."

## 9. Reading the results

Artifacts: `results/tier{1,2,3}.jsonl` and `results/tier{1,2}f.jsonl` (one
JSON per run: policy, cell, solved, solved-at evals, per-action counts,
subsampled trajectory), `results/screening.json`, `results/scorer_eval.json`,
and `results/figures/*.png` plus `tables.tex` and `summary.json`.

The dashboard (`crypta serve`, then http://127.0.0.1:8000) has three views.
**Live race**: pick tier/length/plugs, tick policies, watch each solver's
englishness curve, action strip and recovered key stream in at 500 ms
polling, with per-letter green/red correctness after clicking reveal.
**Machine**: encrypt any text with a per-letter traced signal path through
plugboard, rotors and reflector. **Research**: the benchmark explorer that
renders everything below from `GET /api/results`.

How to read the plots:

- `success_by_length_*.png` - success rate vs message length, one bar group
  per policy, whiskers are Wilson 95% intervals (small-sample honest error
  bars, computed in `bench/summary.py`).
- `ecdf_*.png` - fraction of instances solved vs evaluations spent; curves
  that rise earlier are cheaper, curves that end higher are stronger.
- `field_rounds.png` - whole-field rounds per tier-2f run before the stop
  rule fired (a bar at 1 means the round-0 winner was accepted); and
  `ecdf_tier2f.png` is the v2 star: a cliff at the round-0 price point
  (~1.7e8 evaluations, where 68 of 72 runs already sit) rising to 1.0 a few
  rounds later - the visual signature of round-0 acceptance.
- `screening.png` - the PROBE story in one scatter: raw IoC rank (x) vs
  post-PROBE rank (y, log-log), points hugging the floor far below the
  y = x diagonal.
- `scorer_calibration.png` - CNN accuracy predictions vs truth and the
  trigram baseline vs truth on the same held-out instances.
- `controller_training.png` - solved episodes per fitted-iteration of
  controller training (`models/controller.pt` meta history).

What the grids say - numbers mirror the README benchmark table:

| Policy | tier 1 | tier 2 | tier 3 | median evals (tier 2) |
|---|--:|--:|--:|--:|
| random | 0% | 0% | n/a | - |
| brute | 0% | 0% | n/a | - |
| sa_full | 18% | 3% | n/a | 4,225,000 |
| ga_full | 8% | 10% | n/a | 2,943,156 |
| hc | 32% | 64% | 50% | 201,000 |
| sa | 20% | 65% | n/a | 217,728 |
| ga | 8% | 60% | n/a | 217,680 |
| hybrid | 14% | 62% | 50% | 200,768 |
| rules | 22% | 62% | 25% | 81,062 |
| learned | 17% | 57% | 0% | 97,580 |

Honest interpretation, exactly as the data reads:

- **Tier 1** (960 runs; only the plugboard unknown): plain HC is the best
  all-rounder at short messages (32% overall); at 90 letters the controllers
  win (learned 54%, rules 50%, hybrid 42% of instances). Random search and
  pure enumeration never solve anything - the plugboard is not enumerable.
- **Tier 2** (the main grid): success is statistically tied across all
  structured strategies (60-65%), but the adaptive controllers reach their
  solutions at a fraction of the cost - rules at 81k and learned at 98k
  median evaluations versus ~201k-218k for every fixed schedule
  (about 2.2-2.7x).
- **Tier 3**: fixed structured strategies solve half; the learned controller
  solves none - and this survived a retraining round that added tier-3
  episodes to its distribution (the first round trained on tiers 1-2
  only). A measured negative result: naive distribution widening plus
  fitted Monte-Carlo does not close the gap; it is the README roadmap's
  top candidate (tier-weighted replay, per-tier value heads).
- **Tier 1f / 2f (the v2 field solver)**: on the tier-1 lattice under the
  same 400k budget it is statistically indistinguishable from plain HC (29
  vs 31 effective solves of 96; union 41, so the two solvers fail on mostly
  different instances - and the field's median solve cost, 180k
  evaluations, even undercuts HC's 211k). On the tier-2f grid it recovers
  all 72 instances as *exact* keys, 68 in a single round, zero false
  accepts: direct evidence that the screen, not the search operators, was
  the ceiling at ten plugs.

All comparisons use common random numbers: every policy faces the exact same
instances and per-run RNG seeds, so policy differences are not seed luck
(`bench/runner.py`).

**Recruiter version:** "I can walk any plot: the bars carry honest error
bars, the curves share random seeds, and the punchline is that learning when
to switch operators saves roughly half the search budget at equal success -
with a clearly reported failure mode out of distribution."

## 10. Paper and defence prep

`paper/main.tex` contains no literal numbers: `python -m
crypta.bench.numbers` writes `paper/numbers.tex` (about a hundred macros)
from the result artifacts, and Tectonic compiles the PDF. Macro provenance:

| macro(s) | measured from |
|---|---|
| NRandomSol ... NGaFullEvals | per-policy aggregation of `results/tier{1,2,3}.jsonl` (`bench/numbers.py::_fmt_policy`) |
| NBestFixedSol / NBestFixedEvals | pooled structured schedules on tier 2 |
| NRuleSol, NLearnedSol, NGainPct | tier-2 aggregation (`_aggregate`) |
| NOraOne / NOraThree / NOraFive | `results/screening.json` post-PROBE ranks |
| NScreenRecall, NRawRankTen, NProbeRankTen | same file, ten-plug rows |
| NScreenSpeedup | pooled fixed-schedule median / learned median, tier 2 |
| NEstMaeCnn, NEstRhoCnn, ... | `results/scorer_eval.json` |
| NNumbaSpeedup | runtime micro-benchmark inside `numbers.py` |
| NFieldOne* / NFieldTwo* | `results/tier1f.jsonl` / `tier2f.jsonl` via `_field_stats` (strict/effective split, per-length and per-cell rates, rounds, false accepts) |
| NHcTOne*, NUnion* | compute-matched tier-1 head-to-head (`tier1.jsonl` vs `tier1f.jsonl`) |

Related-work map (all in `paper/refs.bib`): Gillogly 1995 (the staged
ciphertext-only attack - CRYPTA's template); Sullivan and Weierud (hill
climbing and simulated annealing on genuine messages - the plugboard
neighbourhood); Ostwald and Weierud (modern refinements, short and garbled
messages); Sommervoll and Nilsen 2021 (GA on the plugboard - the `ga`
operator); Greydanus 2017 (LSTM learns Enigma end-to-end - the contrast:
CRYPTA keeps interpretable search and learns only allocation); SATzilla and
the algorithm-selection literature (per-instance solver choice under a
shared budget - the framing).

Likely questions, with answers the results support:

1. **Why not train RL end-to-end to decrypt?** That is Greydanus' line of
   work; it replaces the search. CRYPTA learns allocation, where the
   operators stay interpretable, small and benchmarkable.
2. **Isn't this just hyperparameter tuning?** No - the controller changes
   which operator runs next as a function of live search state; a tuned
   static schedule is exactly the `hybrid` baseline it is compared against.
3. **What is actually novel?** Not Enigma, not HC/SA/GA, not n-gram scoring -
   each is prior work. The contribution is the unified action space with an
   evaluation-budget metric, the PROBE stage with its measured rank repair,
   and the comparison of fixed versus adaptive controllers.
4. **Why is the learned controller worse on tier 3?** Tier-3 states sit
   outside the regime its cost-to-go estimates were fitted on - and the
   naive fix (adding a tier-3 row to `cli.CONTROLLER_CONFIGS`, retraining)
   did not help: tier-3 roll-outs are rare in the replay set and their
   30M-scale cost-to-go targets swamp the fit. Tier-weighted replay or
   per-tier value heads are the next things to try. Fixed schedules have
   no training distribution, so they degrade gracefully.
5. **Why not PPO or deep RL?** The environment is cheap and resettable, so
   fitted Monte-Carlo iteration on logged cost-to-go is simpler, stable and
   fully reproducible; the harness already accepts any `Policy`, so a
   policy-gradient controller is a drop-in experiment.
6. **Does the oracle leak?** No - it runs after actions, only inside the
   benchmark harness; `agent/` never receives it, and the dashboard runs
   controllers oracle-free.
7. **Why is plain HC the best tier-1 policy?** Tier 1 removes the screening
   problem, so aggressive hill climbing is near-optimal; the controllers'
   edge appears where budget allocation matters (tier-2 cost, tier-1 long
   messages) and disappears where it does not. A finding, not a bug.
8. **How do you know PROBE matters?** The 72-instance screening study: raw
   rank median 1,012 on ten-plug rows, post-PROBE median 0, and 22% of true
   settings were outside any reasonable kept-pool cut before PROBE.
9. **Is 60-65% success good?** At 10 plugs and 150-400 letters within an
   8M-evaluation budget, yes - and the ECDF plots show when each method gets
   there, not just whether.
10. **What would you do next?** Promote FIELD into the controller's action
    space (8 actions, 22 features) and retrain; a phase-aware field for
    tier-3 rings; field-aware confidence below 40 letters; Enigma M4 rotors
    and reflectors. Section 14 expands the first three.
11. **What was wrong with v1, in one sentence?** The screen is a pruning
    step: at 10 plugs the true start position's empty-plugboard IoC is
    invisible, so pruning deletes the answer before any plugboard-aware
    scoring ever touches it - v2 removes pruning and keeps all 26^3
    positions alive until the stop rule fires.
12. **Is the field solver "better" than the controllers?** On the
    compute-matched tier-1 lattice it is statistically tied with plain HC,
    with complementary (not redundant) instance coverage and zero accepted
    wrong keys; its real contribution is robustness where stage-and-prune
    caps out, at a compute-intensive budget (1.5e9 evaluations). Calling it
    better outright would be overclaiming - it is a measured trade: no
    screen, no controller, bigger rounds.

**Recruiter version:** "Every number in the paper is generated from the
benchmark artifacts by a script, the related work is honestly positioned,
and I can defend both the positive results and the negative ones."

## 11. The toolbox and why each piece

- **Python 3.13 + venv** (`pyproject.toml`, installed with
  `pip install -e ".[dev]"`): modern stdlib, reproducible environment.
- **NumPy**: everything is letter-integer arrays (A=0..Z=25) and lookup
  tables - the data representation Numba wants.
- **Numba** (`@njit(cache=True, nogil=True)`): LLVM-compiles the hot loops;
  measured ~252x faster than the readable class. `nogil` lets the API race
  several solvers on threads. `cache=True` caches machine code between runs
  - with one gotcha that actually bit this project: cached kernels do not
  notice when a global table in another module changes, so after fixing the
  UKW-C wiring the stale cache kept failing tests until `__pycache__` was
  cleared (the reflector-involution test now guards that wiring).
- **PyTorch (CPU)**: the 21 -> 64 -> 64 -> 7 Q-network and the char-CNN
  quality estimator. At this scale (thousands of transitions, a handful of
  epochs) it is fast and portable; every worker pins
  `torch.set_num_threads(1)`.
- **FastAPI + Uvicorn** (`crypta/api/`): typed request models, lazy heavy
  imports (torch loads only when a race needs confidence), one thread per
  policy because the kernels release the GIL.
- **React 18 + TypeScript + Vite + Tailwind + Recharts** (`frontend/`, dev
  proxy in `vite.config.ts`, production build in `frontend/dist` which
  `crypta serve` serves): one dashboard for live races and results.
- **pytest**: 70 tests; the load-bearing ones prove the two simulators and
  `py-enigma` agree letter-for-letter, and that the plugboard neighbourhood
  always produces involutions within the pair limit.
- **Tectonic** (`tools/tectonic.exe`, downloaded, not committed): portable
  LaTeX with no system TeX; download instructions in `reproducing.md`.
- **matplotlib**: the ten publication figures, colour-blind-safe palette.
- **JSONL results**: append-only, resumable, diffable - the runner skips
  already-done job ids on relaunch.

**Recruiter version:** "Boring, deliberate choices: Numba where the loop is
hot, PyTorch only where a network earns its keep, FastAPI and React for the
demo layer, pytest pinning correctness against an independent oracle."

## 12. The code, file by file (reading order)

1. `crypta/enigma/wiring.py` - historical rotor and reflector wirings as
   integers, notches Q/E/V/J/Z, and the shift-expanded tables
   `FWDS[w, s, c]` / `BWDS[w, s, c]`: one lookup replaces the
   add-offset / lookup / subtract-offset dance inside the hot loop.
2. `crypta/enigma/machine.py` - the readable specification. `EnigmaKey`
   (parse / describe / 36-int array conversions) and `EnigmaMachine` with
   the double-stepping `_step` and the signal path plug -> R -> M -> L ->
   UKW -> L -> M -> R -> plug.
3. `crypta/enigma/kernels.py` - the same machine compiled: `decrypt_direct`
   (full key, letter by letter), `decrypt_noplug` (the screening primitive),
   and crucially `scrambler_table`: for one rotor setting it precomputes,
   for every message index i, the 26-letter permutation the rotors plus
   reflector implement there. A plugboard guess then costs three lookups per
   letter (`plug[table[i, plug[c]]]`) - which is why plugboard search can
   afford millions of evaluations.
3b. `crypta/enigma/m4.py` + `crypta/enigma/m4_kernels.py` - the four-wheel
   Kriegsmarine M4: stationary Greek wheels Beta/Gamma, double-notched
   VI-VIII, thin reflectors; readable machine plus compiled kernels with a
   48-int key layout, all cross-checked against py-enigma (the attack stack
   remains Enigma I-only).
4. `scoring/corpus.py` - Project Gutenberg download, boilerplate stripping,
   book-disjoint splits (`lm` 10 books, `train` 3, `val` 1, `test` 2 - the
   test set is deliberately military prose: The Art of War, Grant's
   Memoirs), cached letter arrays (memoising this cut sample generation
   from 44 s to 0.13 s per batch).
5. `scoring/ngram.py` - table construction, the compiled `score_ints`, and
   Englishness anchors; see Section 5.
6. `scoring/neural.py` - the char-CNN quality estimator: training data are
   real partial decryptions (keys corrupted plug by plug, ring-shifted,
   mis-positioned) labelled with true character accuracy; the evaluation
   compares it with the trigram baseline on held-out books.
7. `search/ops.py` - every search kernel: the four-move plugboard
   neighbourhood (`_apply`), staged hill climbing, annealing, the plugboard
   GA, exhaustive rotor screening, ring search, brute-force enumeration,
   and the unstructured full-key baselines. `search/deep.py` - the v2 field
   hunt: `FieldHunt` (round-0 seeding, progressive kick rounds, confidence
   rule, winner readout) and the compiled field kernels.
8. `search/workspace.py` - the shared battlefield: the `Params` price list,
   the candidate pool and its priority rules, budget accounting, the
   `step()` dispatch, oracle measurement, the stall counter that only
   counts refinement actions, and the v2 `field_step()` (one field round
   plus the calibrate-refine-accept stop protocol).
9. `search/strategies.py` - policies over that workspace: `Baseline`
   (unstructured, slice by slice), `ScheduledPolicy` (the fixed recipes),
   `FieldPolicy` (the v2 field solver), and the `run()` driver with
   common-random-number seeds and the FIELD dispatch.
10. `agent/features.py` -> `agent/rules.py` -> `agent/learned.py` - the 21
    observable features; the heuristic ladder; the Q-network with
    cost-to-go targets, the epsilon-mixed roll-out/fit loop and persistence.
    `agent/learned.py::train` parallelises roll-outs through
    `parallel.process_pool`.
11. `bench/instances.py` - instances as pure functions of seed (Section 8);
    `bench/runner.py` - the experiment grid (including the v2 `tier1f`/
    `tier2f` field experiments), a resume-safe parallel runner, and the
    screening study; `bench/summary.py` - Wilson intervals, per-cell success
    and median tables, ECDFs; `bench/figures.py` and `bench/numbers.py` -
    plots (including the field figures), LaTeX tables, and the paper's macro
    generator; `bench/diagnose.py` - phase/screening diagnostic studies.
12. `api/main.py` + `docs/api.md` + `frontend/` - the contract-first server
    (encrypt with per-letter signal trace, challenges with held-back
    answers, thread-per-policy races streaming snapshots, results summary)
    and the three-view dashboard that polls it every 500 ms.
13. `parallel.py` - pools that force `OPENBLAS/OMP/MKL/NUMBA_NUM_THREADS=1`
    in children before they import the runtimes (measured: ~1.2 GB private
    memory per multi-threaded worker vs ~0.24 GB single-threaded) and
    auto-size to cores and free commit memory. Windows notes: spawn start
    method means every worker needs importable entry points, and this
    shell needs absolute `.venv/Scripts/python.exe` paths.

**Recruiter version:** "Small modules with one job each: a verified machine,
compiled search kernels, a language model, a whole-field solver, three
controllers, a reproducible harness, and a contract-first demo layer - I can
explain any file in five minutes."

## 13. The v2 rebuild: killing the screen

Everything up to here is v1: screen, probe, refine, and three controllers
choosing among seven actions. The v1 benchmark is respectable (tier-2
six-plug recovery in the 40-60% range for the structured solvers; section 9),
but its failures all trace to one root: **the screen**. Section 4 already
told you why - at 10 plugs the true start position's empty-plugboard IoC rank
sinks into the thousands, because the plugboard flattens letter frequencies.
The screen is a *pruning* step, so at 10 plugs it throws the answer away
before any plugboard-aware scoring ever touches it. PROBE and the controllers
then fight an information loss that already happened.

v2 removes the pruning step entirely. The solver is a **field hunt**
(`search/deep.py::FieldHunt`): every one of the 26^3 start positions is given
a real plugboard climb, and the whole field is improved in *progressive
rounds* until a calibrated rule says "the winner is a key".

**Round 0: seed the whole field.** Each position gets a pool of 8 plugboards,
each produced by a staged hill climb that re-scores with progressively sharper
statistics - IoC (flushes in the fast-rotating letters), then bigram, then
trigram (400 evaluations each, all starting from the empty plugboard). Cost:
about 169 million evaluations *regardless of message length* - the price you
pay for never looking at a position through a distorting statistic.

**Kick rounds: improve everyone.** A round keeps the top 4 states of every
position and spawns 2 children of each: disconnect one random plugboard
cable, re-climb (200 IoC / 300 bigram / 400 trigram evaluations). About 127
million evaluations at 250 letters. Nothing is ever deleted across positions
- there is no pool cap, no top-k pruning, no threshold. The field is the
pool.

**The hard part: stopping without the key.** Benchmarks stop when the oracle
sees the exact key, but a real cryptanalyst has no oracle. The hunt ends via
`FieldHunt.confidence()`: the best candidate must clear an Englishness bar
calibrated per message length (0.55 at 250+ letters down to 0.92 at 40-49;
below 40 letters there is no signal and the rule never fires) *and* sit at
least 3 standard deviations above the mean of the top-64 candidate scores
(the wrong-candidate plateau). A plateau artefact can still fake this, so
before accepting, the rule runs a bounded **refine at the winner** (local
kick rounds plus fresh plugboard restarts, 8 iterations, patience 3) and
re-reads confidence; the hunt accepts only if the rule fires again. That
rescue was added because the calibration study showed a near-solve mode at
~0.8 accuracy that one more kick round fixes.

There is also an optional **neural gate**: require the char-CNN accuracy
estimate of the winner to clear a threshold before accepting. It is
**disabled by default** - on the calibration grid it false-rejected a true
solve whose window both the CNN and the trigram score underrate (true
accuracy 1.0, prediction 0.78 against a 0.85 bar) and never rescued the
plateau case the refine could not. Honest negative result #2, kept as a knob.

**Near-misses and the tail (a CLI receipt).** A solve is counted at
character accuracy >= 0.9 - the benchmark's published threshold (Threats to
Validity in the paper; partial winners such as an extra plug cable sit at
~0.95 and still count). In the wild you want the exact key, and that is what
the tail is for. On the 84-letter README example,
`crypta solve --policy field --budget 400000` first accepted a 5-cable
winner (englishness 0.9652, four letters wrong) because the round consumed
the entire budget before any tail could run - the accepted step is one
indivisible round. The CLI now always spends one bounded tail slice after
acceptance (`solve.py`), and the same command returns the exact 4-cable key
(englishness 1.0113) for +320k evaluations - 0.19% of the round it just
paid for.

**What v2 needs, and its open problem.** The field hunt requires rotors and
rings to be known (tiers 1-2); at tier 1 positions are known too, and the
field collapses to a single row - the same machinery becomes an 8-start
progressive climb for 10^4-10^5 evaluations. At tier 3 the rings are unknown:
the definition of the ring settings *is* the turnover (phase) seams, and the
challenge there is a search over phase layouts, not over a position grid. The
first reconnaissance (naive coarse ring-field) measured every top candidate
reading near-random IoC - the same blindness, one level up - so tier-3 is
documented as an open problem (see `docs/method.md`; the concrete
continuation is item (1) of section 14).

**Why you can trust the numbers.** Every climb of position j is seeded from
its global index (`seed_base + j`), so a round's result is byte-identical no
matter how the field was batched or how many workers ran it - verified
across processes, and pinned by tests (`tests/test_search.py` pins the field
math, the confidence rule and the reproducibility). One FIELD round cannot be
cut in half by the budget, so the v2 experiments use round-sized budgets
(400k tier 1; 1.5e9 tier 2) and a run may overshoot its nominal budget by at
most one round. Results: `crypta bench tier1f` / `tier2f`, figures
`field_rounds.png` (how many rounds runs needed), `ecdf_tier2f.png` (fraction
solved vs evaluations), tables in `results/figures/tables.tex`.

**Recruiter version:** "The v1 pipeline's weakness was a pruning step that
discards the answer at high plug counts - I measured exactly why, removed the
prune, and rebuilt the solver around a whole-field progressive improvement
with a calibrated, self-stopping confidence rule; the reproducibility story
changed from 'same seed' to 'same seed and identical under any batching'."

## 14. Where to go next

Start the server and race `rules` against `learned` (and `field`) on a
tier-2 challenge - watching the controllers make different decisions on the
same ciphertext is the fastest way to internalise the project; watching the
field solver burn 169M evaluations in its first step explains the v2 cost
model viscerally. Then read `docs/method.md` for cryptanalysis depth, and
`docs/reproducing.md` to regenerate every number from scratch.

The obvious research continuation, in order: (1) a phase-aware field for
tier-3 (rings unknown) - the reconnaissance says the naive ring-field is
blind, so it needs a two-level object: ring layouts seed phase-layout
candidates, and kicks repair turnover seams; (2) promote FIELD into the
learned controller's action space (8 actions, 22 features) and retrain -
deliberately staged after the fixed-policy v2 evidence, since a 169M-eval
action interacts with every budget in the v1 training grid; (3) field-aware
confidence on shorter messages (the <40-letter regime is information-starved
with 10 plugs and currently unsolvable without additional cribs).
