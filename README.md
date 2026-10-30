# crypta

inspired by the enigma videos by [numberphile](https://www.youtube.com/watch?v=G2_Q9FoD-oQ) and [veritasium](https://www.youtube.com/watch?v=JsBZOcqZerk).

crypta recovers enigma keys from ciphertext alone - no crib, no key. the
full key space holds ~10^23 settings, so enumeration is infeasible; the
search is instead decomposed (start positions first, then the plugboard,
then the rings), every candidate is scored with an n-gram language model,
and every strategy is judged by the number of decryption evaluations it
needs to recover a key.

two solver generations are included:

- **v1** - a staged pipeline (index-of-coincidence screening, plugboard
  probe, hill climbing / annealing / genetic search, ring search, polish)
  with three controllers selecting the moves: a fixed schedule, a
  hand-written rule set, and a learned q-network. all three solve 60-65% of
  the main benchmark (tier 2), and the learned controller reaches its
  solutions with 2.2-2.7x fewer median evaluations than the fixed schedules;
  its failure to transfer to tier 3 is documented as a negative result.
- **v2** - a whole-field solver that never prunes: each round runs a
  plugboard climb at every start position and stops on a calibrated
  confidence rule. under a compute-intensive budget it recovers all 72
  instances of the tier-2 grid as exact keys (68 in the first round), with
  zero false accepts.

the implementation is also validated against real traffic: the u-264
message, intercepted in 1942, decrypts to its published plaintext
(`tests/test_u264.py`).

## quickstart

python 3.11+; windows paths shown.

```console
git clone https://github.com/slklnarnv/crypta
cd crypta
python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]
crypta build-ngrams

crypta encrypt "ATTACKATDAWN" --rotors "I II III" --rings AAA --positions AAA
# -> BZHGNOCRRTCM

crypta solve HFVECUDPUQNWDNXQFPCEVYDIOXBBQTUJQWUJTUFPCKMTOBEYIHYGHKEZFCHTNEGDVLAVEMLYGBRSJLOXVSEV --rotors "II IV V" --rings BUL --positions WXC --budget 400000
# -> II IV V / BUL / WXC, plugboard AV BS CG DL
```

`crypta serve` starts a local dashboard for watching solver races, exploring
the machine, and browsing the benchmark results.

## documentation

- `docs/walkthrough.md` - the full story: the machine, the attacks, every
  result explained, and a defence q&a. start here.
- `docs/method.md` - cryptanalysis details; `docs/reproducing.md` -
  regenerating every result from scratch.
- `paper/main.pdf` - the compiled write-up.

## references

- [jared owen](https://www.youtube.com/watch?v=ybkkiGtJmkM) - enigma
  working-principle animation
- [the crypto museum](https://www.cryptomuseum.com/crypto/enigma/index.htm),
  [michael hoerenberg](https://enigma.hoerenberg.com/), [dirk rijmenants](https://www.ciphermachinesandcryptology.com/en/m4project.htm) -
  rotor wiring, message archives, machine settings
- [stefan krah](https://www.bytereef.org/m4_project.html) - m4 message
  breaking project; the u-264 plugboard attack follows its hill climbing
- [project gutenberg](https://www.gutenberg.org/) - english and german
  corpora; [py-enigma](https://py-enigma.readthedocs.io/) - independent test
  oracle; full citations in `paper/refs.bib`

## license

mit
