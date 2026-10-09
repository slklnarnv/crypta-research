"""Enigma M4 correctness: cross-check against the independent py-enigma
simulator (M4-capable), stepping semantics, and kernel agreement."""

import numpy as np
import pytest

from crypta.enigma.m4 import M4Key, M4Machine
from crypta.enigma.m4 import FWDS_GREEK, FWDS_MOV  # noqa: F401
from crypta.enigma.wiring import to_ints, to_text
from crypta.enigma.m4_kernels import decrypt_direct_m4, scrambler_table_m4

pyenigma = pytest.importorskip("enigma.machine")

MOVING = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII")


def _random_m4_key(rng: np.random.Generator) -> M4Key:
    greek = ("Beta", "Gamma")[int(rng.integers(2))]
    moving = [MOVING[i] for i in rng.permutation(8)[:3]]
    letters = rng.permutation(26)
    n_plugs = int(rng.integers(0, 11))
    pairs = " ".join(
        f"{chr(65 + letters[2 * i])}{chr(65 + letters[2 * i + 1])}" for i in range(n_plugs)
    )
    return M4Key.parse(
        f"{greek} {' '.join(moving)}",
        "".join(chr(65 + int(x)) for x in rng.integers(0, 26, 4)),
        "".join(chr(65 + int(x)) for x in rng.integers(0, 26, 4)),
        pairs,
        ("B-Thin", "C-Thin")[int(rng.integers(2))],
    )


@pytest.mark.parametrize("seed", range(25))
def test_m4_matches_py_enigma(seed: int):
    rng = np.random.default_rng(seed)
    key = _random_m4_key(rng)
    text = to_text(rng.integers(0, 26, 600))
    d = key.describe()
    ref = pyenigma.EnigmaMachine.from_key_sheet(
        rotors=d["rotors"],
        reflector=d["reflector"],
        ring_settings=list(key.rings),
        plugboard_settings=d["plugboard"],
    )
    ref.set_display(d["positions"])
    expected = ref.process_text(text)
    assert M4Machine(key).encrypt(text) == expected


def test_m4_greek_wheel_never_steps():
    # 100 presses: the greek window letter must never change.
    key = M4Key.parse("Beta I II III", "AAAA", "AAAA")
    m = M4Machine(key)
    for _ in range(100):
        m.press(0)
        assert m.pos[0] == 0


def test_m4_double_notch_stepping():
    # Fast wheel VIII at M (its notch): one press advances middle A -> B
    # together with fast M -> N.
    m = M4Machine(M4Key.parse("Beta I II VIII", "AAAA", "AAAM"))
    m._step()
    assert m.pos[3] == 13  # N
    assert m.pos[2] == 1  # B
    # Same at the second notch Z.
    m2 = M4Machine(M4Key.parse("Beta I II VIII", "AAAA", "AAAZ"))
    m2._step()
    assert m2.pos[2] == 1
    # Middle wheel VIII at M (its own notch): double step - middle M -> N and
    # slow wheel A -> B on one press.
    m3 = M4Machine(M4Key.parse("Beta I VIII II", "AAAA", "AAMA"))
    m3._step()
    assert m3.pos[1] == 1
    assert m3.pos[2] == 13


def test_m4_kernel_matches_machine():
    rng = np.random.default_rng(101)
    key = _random_m4_key(rng)
    ct = rng.integers(0, 26, 400).astype(np.int64)
    k48 = key.to_array()
    out = np.empty_like(ct)
    decrypt_direct_m4(k48, ct, out)
    expected = np.array([ord(ch) - 65 for ch in M4Machine(key).decrypt(to_text(ct))])
    np.testing.assert_array_equal(out, expected)


def test_m4_scrambler_table_matches_direct():
    rng = np.random.default_rng(202)
    key = _random_m4_key(rng)
    k48 = key.to_array()
    plug = k48[16:42].copy()
    ct = rng.integers(0, 26, 300).astype(np.int64)
    table = np.empty((300, 26), dtype=np.int64)
    scrambler_table_m4(k48, 300, table)
    via_table = plug[table[np.arange(300), plug[ct]]]
    direct = np.empty_like(ct)
    decrypt_direct_m4(k48, ct, direct)
    np.testing.assert_array_equal(via_table, direct)
    # every per-position scrambler is a fixed-point-free involution
    assert np.all(table[np.arange(300)[:, None], table] == np.arange(26))


def test_m4_involution_roundtrip():
    rng = np.random.default_rng(303)
    key = _random_m4_key(rng).to_array()
    pt = rng.integers(0, 26, 500).astype(np.int64)
    out = np.empty_like(pt)
    decrypt_direct_m4(key, pt, out)
    back = np.empty_like(pt)
    decrypt_direct_m4(key, out, back)
    np.testing.assert_array_equal(back, pt)
