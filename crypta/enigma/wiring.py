"""Historical wiring of the Enigma I (Wehrmacht/Luftwaffe) machine.

Sources: Crypto Museum (cryptomuseum.com/crypto/enigma/wiring.htm) and the
standard references used by every faithful simulator. Letters are encoded as
integers ``A=0 .. Z=25`` throughout CRYPTA.
"""

from __future__ import annotations

import numpy as np

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

ROTOR_NAMES = ("I", "II", "III", "IV", "V")
ROTOR_WIRINGS = (
    "EKMFLGDQVZNTOWYHXUSPAIBRCJ",  # I
    "AJDKSIRUXBLHWTMCQGZNPYFVOE",  # II
    "BDFHJLCPRTXVZNYEIWGAKMUSQO",  # III
    "ESOVPZJAYQUIRHXLNFTGKDCMWB",  # IV
    "VZBRGITYUPSDNHLXAWMJQOFECK",  # V
)
# Window letter at which a rotor, when it steps, also steps its left neighbour.
ROTOR_NOTCHES = ("Q", "E", "V", "J", "Z")

REFLECTOR_NAMES = ("B", "C")
REFLECTOR_WIRINGS = (
    "YRUHQSLDPXNGOKMIEBFZCWVJAT",  # UKW-B
    "FVPJIAOYEDRZXWGCTKUQSBNMHL",  # UKW-C
)


def _perm(s: str) -> np.ndarray:
    return np.array([ord(ch) - 65 for ch in s], dtype=np.int64)


FWD = np.stack([_perm(w) for w in ROTOR_WIRINGS])  # (5, 26)
BWD = np.stack([np.argsort(row) for row in FWD]).astype(np.int64)
NOTCH = np.array([ord(n) - 65 for n in ROTOR_NOTCHES], dtype=np.int64)
REFL = np.stack([_perm(w) for w in REFLECTOR_WIRINGS])  # (2, 26)

# Shift-expanded tables: FWDS[w, s, c] = (FWD[w, (c + s) % 26] - s) % 26.
# Turns the per-rotor "add offset, look up, subtract offset" into one lookup.
_c = np.arange(26)
FWDS = np.empty((5, 26, 26), dtype=np.int64)
BWDS = np.empty((5, 26, 26), dtype=np.int64)
for _w in range(5):
    for _s in range(26):
        FWDS[_w, _s] = (FWD[_w, (_c + _s) % 26] - _s) % 26
        BWDS[_w, _s] = (BWD[_w, (_c + _s) % 26] - _s) % 26


def to_ints(text: str) -> np.ndarray:
    """Upper-case letters of ``text`` as int64 array; everything else dropped."""
    return np.array([ord(ch) - 65 for ch in text.upper() if "A" <= ch <= "Z"], dtype=np.int64)


def to_text(arr) -> str:
    return "".join(ALPHABET[int(i)] for i in arr)
