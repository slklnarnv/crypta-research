"""Readable, object-oriented Enigma I simulator.

This is the *specification* implementation: clarity over speed. The search code
uses the Numba kernels in :mod:`crypta.enigma.kernels`, which are tested for
bit-exact agreement with this class (and with the independent ``py-enigma``
package) in ``tests/test_enigma.py``.

Key layout used by the kernels (``int64[KEY_LEN]``)::

    [0:3]   rotor indices      (left, middle, right)   0..4  -> I..V
    [3:6]   ring settings      (left, middle, right)   0..25 -> A..Z (Ringstellung)
    [6:9]   start positions    (left, middle, right)   0..25 -> window letters
    [9]     reflector index    0 -> UKW-B, 1 -> UKW-C
    [10:36] plugboard          involution: plug[a] == b  <=>  plug[b] == a
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .wiring import (
    ALPHABET,
    FWD,
    BWD,
    NOTCH,
    REFL,
    REFLECTOR_NAMES,
    ROTOR_NAMES,
    to_ints,
    to_text,
)

KEY_LEN = 36
I_ROT, I_RING, I_POS, I_REFL, I_PLUG = 0, 3, 6, 9, 10


@dataclass
class EnigmaKey:
    """A complete Enigma I daily + message key."""

    rotors: tuple[int, int, int] = (0, 1, 2)
    rings: tuple[int, int, int] = (0, 0, 0)
    positions: tuple[int, int, int] = (0, 0, 0)
    reflector: int = 0
    plugs: list[tuple[int, int]] = field(default_factory=list)

    # ---- conversions -------------------------------------------------
    def to_array(self) -> np.ndarray:
        k = np.zeros(KEY_LEN, dtype=np.int64)
        k[I_ROT:I_ROT + 3] = self.rotors
        k[I_RING:I_RING + 3] = self.rings
        k[I_POS:I_POS + 3] = self.positions
        k[I_REFL] = self.reflector
        plug = np.arange(26, dtype=np.int64)
        for a, b in self.plugs:
            plug[a], plug[b] = b, a
        k[I_PLUG:] = plug
        return k

    @classmethod
    def from_array(cls, k: np.ndarray) -> "EnigmaKey":
        plug = k[I_PLUG:]
        pairs = [(a, int(plug[a])) for a in range(26) if plug[a] > a]
        return cls(
            rotors=tuple(int(x) for x in k[I_ROT:I_ROT + 3]),
            rings=tuple(int(x) for x in k[I_RING:I_RING + 3]),
            positions=tuple(int(x) for x in k[I_POS:I_POS + 3]),
            reflector=int(k[I_REFL]),
            plugs=pairs,
        )

    @classmethod
    def parse(cls, rotors: str, rings: str, positions: str, plugs: str = "", reflector: str = "B") -> "EnigmaKey":
        """``EnigmaKey.parse("III II I", "BXM", "QLA", "AT BX ...")``."""
        rot = tuple(ROTOR_NAMES.index(r) for r in rotors.split())
        pairs = [(ord(p[0]) - 65, ord(p[1]) - 65) for p in plugs.upper().split()]
        letters = [x for p in pairs for x in p]
        if len(set(letters)) != len(letters):
            raise ValueError("a letter appears in more than one plug pair")
        return cls(
            rotors=rot,  # type: ignore[arg-type]
            rings=tuple(ord(c) - 65 for c in rings.upper()),  # type: ignore[arg-type]
            positions=tuple(ord(c) - 65 for c in positions.upper()),  # type: ignore[arg-type]
            reflector=REFLECTOR_NAMES.index(reflector.upper()),
            plugs=pairs,
        )

    def describe(self) -> dict:
        return {
            "reflector": REFLECTOR_NAMES[self.reflector],
            "rotors": " ".join(ROTOR_NAMES[r] for r in self.rotors),
            "rings": "".join(ALPHABET[r] for r in self.rings),
            "positions": "".join(ALPHABET[p] for p in self.positions),
            "plugboard": " ".join(ALPHABET[a] + ALPHABET[b] for a, b in sorted(self.plugs)),
        }

    def __str__(self) -> str:
        d = self.describe()
        return f"UKW-{d['reflector']} | {d['rotors']} | rings {d['rings']} | pos {d['positions']} | plugs {d['plugboard'] or '-'}"


class EnigmaMachine:
    """Stateful Enigma I. ``encrypt`` and ``decrypt`` are the same operation."""

    def __init__(self, key: EnigmaKey):
        self.key = key
        self.reset()

    def reset(self) -> None:
        self.pos = list(self.key.positions)
        self.plug = list(range(26))
        for a, b in self.key.plugs:
            self.plug[a], self.plug[b] = b, a

    def _step(self) -> None:
        l, m, r = self.key.rotors
        # Double-stepping anomaly: a middle rotor sitting on its notch steps
        # itself *and* the left rotor on the next key press.
        if self.pos[1] == NOTCH[m]:
            self.pos[0] = (self.pos[0] + 1) % 26
            self.pos[1] = (self.pos[1] + 1) % 26
        elif self.pos[2] == NOTCH[r]:
            self.pos[1] = (self.pos[1] + 1) % 26
        self.pos[2] = (self.pos[2] + 1) % 26

    @staticmethod
    def _through(table: np.ndarray, c: int, shift: int) -> int:
        return int((table[(c + shift) % 26] - shift) % 26)

    def press(self, c: int) -> int:
        """Encipher one letter (0..25), stepping first as the real machine does."""
        self._step()
        rot, ring = self.key.rotors, self.key.rings
        shifts = [(self.pos[i] - ring[i]) % 26 for i in range(3)]
        c = self.plug[c]
        for i in (2, 1, 0):  # right -> left
            c = self._through(FWD[rot[i]], c, shifts[i])
        c = int(REFL[self.key.reflector][c])
        for i in (0, 1, 2):  # left -> right
            c = self._through(BWD[rot[i]], c, shifts[i])
        return self.plug[c]

    def encrypt(self, text: str) -> str:
        self.reset()
        return to_text(self.press(int(c)) for c in to_ints(text))

    decrypt = encrypt
