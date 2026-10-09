"""Enigma simulator correctness.

The reference class, the compiled kernels and the independent ``py-enigma``
package must agree bit-for-bit, including across double-stepping and ring
settings.
"""

import numpy as np
import pytest

from crypta.enigma import EnigmaKey, EnigmaMachine, to_ints, to_text
from crypta.enigma.kernels import decrypt, scrambler_table
from crypta.enigma.machine import I_PLUG

pyenigma = pytest.importorskip("enigma.machine")

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def test_known_vector_aaaaa():
    # Canonical test vector: I-II-III, UKW-B, rings AAA, start AAA.
    key = EnigmaKey.parse("I II III", "AAA", "AAA")
    assert EnigmaMachine(key).encrypt("AAAAA") == "BDZGO"


def test_wiring_tables_are_valid_permutations():
    from crypta.enigma.wiring import BWD, FWD, REFL

    for w in range(5):
        assert sorted(FWD[w]) == list(range(26))
        np.testing.assert_array_equal(BWD[w][FWD[w]], np.arange(26))
    for r in REFL:  # reflectors: fixed-point-free involutions
        np.testing.assert_array_equal(r[r], np.arange(26))
        assert not np.any(r == np.arange(26))


def test_double_step_sequence():
    # Window ADU -> ADV -> AEW -> BFX: the middle rotor steps twice in a row.
    m = EnigmaMachine(EnigmaKey.parse("I II III", "AAA", "ADU"))
    seen = []
    for _ in range(3):
        m._step()
        seen.append("".join(LETTERS[p] for p in m.pos))
    assert seen == ["ADV", "AEW", "BFX"]


def _random_key(rng):
    letters = rng.permutation(26)
    return EnigmaKey(
        rotors=tuple(int(x) for x in rng.permutation(5)[:3]),
        rings=tuple(int(x) for x in rng.integers(0, 26, 3)),
        positions=tuple(int(x) for x in rng.integers(0, 26, 3)),
        reflector=int(rng.integers(0, 2)),
        # py-enigma (the oracle) accepts at most 10 pairs, the historical standard.
        plugs=[(int(letters[2 * i]), int(letters[2 * i + 1])) for i in range(int(rng.integers(0, 11)))],
    )


@pytest.mark.parametrize("seed", range(40))
def test_matches_py_enigma(seed):
    rng = np.random.default_rng(seed)
    key = _random_key(rng)
    text = to_text(rng.integers(0, 26, 900))  # long enough to step the left rotor
    d = key.describe()
    ref = pyenigma.EnigmaMachine.from_key_sheet(
        rotors=d["rotors"],
        reflector=d["reflector"],
        ring_settings=list(key.rings),
        plugboard_settings=d["plugboard"],
    )
    ref.set_display(d["positions"])
    expected = ref.process_text(text)
    assert EnigmaMachine(key).encrypt(text) == expected
    assert to_text(decrypt(key.to_array(), to_ints(text))) == expected


@pytest.mark.parametrize("seed", range(10))
def test_scrambler_table_matches_direct(seed):
    rng = np.random.default_rng(100 + seed)
    key = _random_key(rng).to_array()
    ct = rng.integers(0, 26, 300)
    table = np.empty((300, 26), dtype=np.int64)
    scrambler_table(key, 300, table)
    plug = key[I_PLUG:]
    via_table = plug[table[np.arange(300), plug[ct]]]
    np.testing.assert_array_equal(via_table, decrypt(key, ct))
    # every per-position scrambler is a fixed-point-free involution (reflector property)
    assert np.all(table[np.arange(300)[:, None], table] == np.arange(26))
    assert not np.any(table == np.arange(26))


def test_involution_roundtrip():
    rng = np.random.default_rng(7)
    key = _random_key(rng).to_array()
    pt = rng.integers(0, 26, 500)
    np.testing.assert_array_equal(decrypt(key, decrypt(key, pt)), pt)


def test_key_parse_rejects_reused_letter():
    with pytest.raises(ValueError):
        EnigmaKey.parse("I II III", "AAA", "AAA", "AB AC")
