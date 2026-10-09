"""Enigma M4 (Kriegsmarine, 1942) - readable reference model and key format.

Four wheels: a stationary Greek wheel (Beta/Gamma) leftmost, then three
moving wheels (any distinct three of I-VIII; wheels VI-VIII are
double-notched, stepping at both M and Z), and a thin reflector
(Bruno/Caesar). The Greek wheel and the thin reflector never step.

Key array layout (``int64[48]``)::

    [0:4]   wheels        left..right: slot0 = Greek (0 Beta, 1 Gamma),
                          slots 1-3 = moving wheels (0 I ... 7 VIII)
    [4:8]   ring settings left..right
    [8:12]  start positions left..right
    [12]    thin reflector  0 = B-Thin, 1 = C-Thin
    [16:42] plugboard involution (slots 13-15 unused)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .wiring import ALPHABET, FWD, NOTCH, REFL_M4, REFLECTOR_NAMES_M4, _perm

M4_KEY_LEN = 48
M4_I_ROT, M4_I_RING, M4_I_POS, M4_I_REFL, M4_I_PLUG = 0, 4, 8, 12, 16

WHEEL_WIRINGS_6_8 = (
    "JPGVOUMFYQBENHZRDKASXLICTW",  # VI
    "NZJHGRCXMYSWBOUFAIVLPEKQDT",  # VII
    "FKQHTLXOCBJSPDZRAMEWNIUYGV",  # VIII
)
GREEK_WIRINGS = (
    "LEYJVCNIXWPBQMDRTAKZGFUHOS",  # Beta
    "FSOKANUERHMBTIYCWLQPZXVGJD",  # Gamma
)

# Moving wheels: I..VIII, wiring rows 0..7 (I-V reuse the Enigma I tables).
FWD_MOV = np.concatenate([FWD, np.stack([_perm(w) for w in WHEEL_WIRINGS_6_8])])
BWD_MOV = np.stack([np.argsort(row) for row in FWD_MOV]).astype(np.int64)
# Wheels I-V carry a single notch; VI-VIII are double-notched (Z and M).
NOTCH_MOV = np.concatenate(
    [
        np.stack([NOTCH, np.full(5, -1, dtype=np.int64)], axis=1),
        np.array([[25, 12], [25, 12], [25, 12]], dtype=np.int64),
    ]
)
GREEK = {"BETA": 0, "GAMMA": 1}
FWD_GREEK = np.stack([_perm(w) for w in GREEK_WIRINGS])
BWD_GREEK = np.stack([np.argsort(row) for row in FWD_GREEK]).astype(np.int64)
WHEEL_NAMES_MOV = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII")


def _expand(t: np.ndarray) -> np.ndarray:
    """(n, 26) wiring stack -> (n, 26, 26) shift-expanded lookup tables."""
    n = t.shape[0]
    out = np.empty((n, 26, 26), dtype=np.int64)
    c = np.arange(26)
    for w in range(n):
        for s in range(26):
            out[w, s] = (t[w, (c + s) % 26] - s) % 26
    return out


FWDS_MOV, BWDS_MOV = _expand(FWD_MOV), _expand(BWD_MOV)
FWDS_GREEK, BWDS_GREEK = _expand(FWD_GREEK), _expand(BWD_GREEK)


@dataclass
class M4Key:
    """A complete M4 daily + message key."""

    greek: int  # 0 = Beta, 1 = Gamma (leftmost wheel, stationary)
    rotors: tuple[int, int, int]  # slow, middle, fast (0 = I ... 7 = VIII)
    rings: tuple[int, int, int, int]
    positions: tuple[int, int, int, int]
    reflector: int  # 0 = B-Thin, 1 = C-Thin
    plugs: list[tuple[int, int]] = field(default_factory=list)

    @property
    def m4(self) -> bool:
        return True

    def wheel_slot_kind(self, slot: int) -> tuple[str, int]:
        """(table group, row): slot 0 = greek wheel, slots 1-3 = moving."""
        return ("greek", self.greek) if slot == 0 else ("mov", self.rotors[slot - 1])

    def to_array(self) -> np.ndarray:
        k = np.zeros(M4_KEY_LEN, dtype=np.int64)
        k[M4_I_ROT] = self.greek
        k[M4_I_ROT + 1:M4_I_ROT + 4] = self.rotors
        k[M4_I_RING:M4_I_RING + 4] = self.rings
        k[M4_I_POS:M4_I_POS + 4] = self.positions
        k[M4_I_REFL] = self.reflector
        plug = np.arange(26, dtype=np.int64)
        for a, b in self.plugs:
            plug[a], plug[b] = b, a
        k[M4_I_PLUG:M4_I_PLUG + 26] = plug
        return k

    @classmethod
    def from_array(cls, k: np.ndarray) -> "M4Key":
        plug = k[M4_I_PLUG:M4_I_PLUG + 26]
        pairs = [(a, int(plug[a])) for a in range(26) if plug[a] > a]
        return cls(
            greek=int(k[M4_I_ROT]),
            rotors=(int(k[M4_I_ROT + 1]), int(k[M4_I_ROT + 2]), int(k[M4_I_ROT + 3])),
            rings=tuple(int(x) for x in k[M4_I_RING:M4_I_RING + 4]),
            positions=tuple(int(x) for x in k[M4_I_POS:M4_I_POS + 4]),
            reflector=int(k[M4_I_REFL]),
            plugs=pairs,
        )

    @classmethod
    def parse(
        cls,
        rotors: str,  # e.g. "Beta VI VII VIII" (greek first, then slow/middle/fast)
        rings: str,
        positions: str,
        plugs: str = "",
        reflector: str = "B-Thin",
    ) -> "M4Key":
        names = rotors.upper().split()
        if len(names) != 4:
            raise ValueError("M4 needs exactly four wheels, Greek wheel first")
        if len(rings) != 4 or len(positions) != 4:
            raise ValueError("M4 rings and positions need four letters each")
        if not all("A" <= c <= "Z" for c in rings.upper() + positions.upper()):
            raise ValueError("M4 rings and positions must be letters A-Z")
        if names[0] not in GREEK:
            raise ValueError("the leftmost M4 wheel must be Beta or Gamma")
        greek = GREEK[names[0]]
        moving = tuple(WHEEL_NAMES_MOV.index(n) for n in names[1:])
        if len(set(moving)) != 3:
            raise ValueError("M4 moving wheels must be distinct")
        pairs = [(ord(p[0]) - 65, ord(p[1]) - 65) for p in plugs.upper().split()]
        letters = [x for p in pairs for x in p]
        if len(set(letters)) != len(letters):
            raise ValueError("a letter appears in more than one plug pair")
        return cls(
            greek=greek,
            rotors=moving,  # type: ignore[arg-type]
            rings=tuple(ord(c) - 65 for c in rings.upper()),  # type: ignore[arg-type]
            positions=tuple(ord(c) - 65 for c in positions.upper()),  # type: ignore[arg-type]
            reflector=REFLECTOR_NAMES_M4.index(reflector),
            plugs=pairs,
        )

    def describe(self) -> dict:
        names = [("Beta", "Gamma")[self.greek]] + [WHEEL_NAMES_MOV[r] for r in self.rotors]
        return {
            "reflector": REFLECTOR_NAMES_M4[self.reflector],
            "rotors": " ".join(names),
            "rings": "".join(ALPHABET[r] for r in self.rings),
            "positions": "".join(ALPHABET[p] for p in self.positions),
            "plugboard": " ".join(ALPHABET[a] + ALPHABET[b] for a, b in sorted(self.plugs)),
        }

    def __str__(self) -> str:
        d = self.describe()
        return (
            f"{d['reflector']} | {d['rotors']} | rings {d['rings']} | "
            f"pos {d['positions']} | plugs {d['plugboard'] or '-'}"
        )


class M4Machine:
    """Stateful Enigma M4. encrypt and decrypt are the same operation."""

    def __init__(self, key: M4Key):
        self.key = key
        self.reset()

    def reset(self) -> None:
        self.pos = list(self.key.positions)
        self.plug = list(range(26))
        for a, b in self.key.plugs:
            self.plug[a], self.plug[b] = b, a

    def _step(self) -> None:
        # Greek wheel (pos 0) and thin reflector never step. Wheels VI-VIII
        # carry two notches each (M and Z), hence the membership checks.
        n_mid = NOTCH_MOV[self.key.rotors[1]]
        n_fast = NOTCH_MOV[self.key.rotors[2]]
        if self.pos[2] == n_mid[0] or self.pos[2] == n_mid[1]:
            # double step: the middle wheel sits on its own notch,
            # so it and the slow wheel advance on this press
            self.pos[1] = (self.pos[1] + 1) % 26
            self.pos[2] = (self.pos[2] + 1) % 26
        elif self.pos[3] == n_fast[0] or self.pos[3] == n_fast[1]:
            self.pos[2] = (self.pos[2] + 1) % 26
        self.pos[3] = (self.pos[3] + 1) % 26

    def press(self, c: int) -> int:
        """Encipher one letter (0..25), stepping first as the real machine."""
        self._step()
        shifts = [(self.pos[i] - self.key.rings[i]) % 26 for i in range(4)]
        c = self.plug[c]
        for i in (3, 2, 1, 0):  # fast -> middle -> slow -> greek
            if i == 0:
                c = int(FWDS_GREEK[self.key.greek, shifts[i], c])
            else:
                c = int(FWDS_MOV[self.key.rotors[i - 1], shifts[i], c])
        c = int(REFL_M4[self.key.reflector][c])
        for i in (0, 1, 2, 3):  # greek -> slow -> middle -> fast
            if i == 0:
                c = int(BWDS_GREEK[self.key.greek, shifts[i], c])
            else:
                c = int(BWDS_MOV[self.key.rotors[i - 1], shifts[i], c])
        return self.plug[c]

    def encrypt(self, text: str) -> str:
        self.reset()
        out = []
        for ch in text.upper():
            if "A" <= ch <= "Z":
                out.append(ALPHABET[self.press(ord(ch) - 65)])
        return "".join(out)

    decrypt = encrypt
