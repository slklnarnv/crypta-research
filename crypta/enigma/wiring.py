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


# ---------------------------------------------------------------------------
# Enigma M4 (Kriegsmarine, 1942): wheels VI-VIII (double-notched) in the three
# moving slots, a stationary Greek wheel (Beta/Gamma) leftmost, and a thin
# reflector (Bruno/Caesar). Same letter encoding as above.
# ---------------------------------------------------------------------------

ROTOR_NAMES_M4 = ("Beta", "Gamma", "VI", "VII", "VIII")
ROTOR_WIRINGS_M4 = (
    "LEYJVCNIXWPBQMDRTAKZGFUHOS",  # Beta (Greek wheel, never steps)
    "FSOKANUERHMBTIYCWLQPZXVGJD",  # Gamma (Greek wheel, never steps)
    "JPGVOUMFYQBENHZRDKASXLICTW",  # VI
    "NZJHGRCXMYSWBOUFAIVLPEKQDT",  # VII
    "FKQHTLXOCBJSPDZRAMEWNIUYGV",  # VIII
)
# Wheels VI-VIII turn over twice per revolution (window letters M and Z).
# The Greek wheels never step; their notch slots are empty.
NOTCH_PAIRS_M4 = (("", ""), ("", ""), ("M", "Z"), ("M", "Z"), ("M", "Z"))

REFLECTOR_NAMES_M4 = ("B-Thin", "C-Thin")
REFLECTOR_WIRINGS_M4 = (
    "ENKQAUYWJICOPBLMDXZVFTHRGS",  # UKW-B thin (Bruno)
    "RDOBJNTKVEHMLFCWZAXGYIPSUQ",  # UKW-C thin (Caesar)
)


def _perm_m4(s: str) -> np.ndarray:
    return np.array([ord(ch) - 65 for ch in s], dtype=np.int64)


FWD_M4 = np.stack([_perm_m4(w) for w in ROTOR_WIRINGS_M4])  # (5, 26)
BWD_M4 = np.stack([np.argsort(row) for row in FWD_M4]).astype(np.int64)
NOTCH_M4 = np.array(
    [[ord(a) - 65 if a else -1, ord(b) - 65 if b else -1] for a, b in NOTCH_PAIRS_M4],
    dtype=np.int64,
)
REFL_M4 = np.stack([_perm_m4(w) for w in REFLECTOR_WIRINGS_M4])  # (2, 26)

FWDS_M4 = np.empty((5, 26, 26), dtype=np.int64)
BWDS_M4 = np.empty((5, 26, 26), dtype=np.int64)
for _w in range(5):
    for _s in range(26):
        FWDS_M4[_w, _s] = (FWD_M4[_w, (_c + _s) % 26] - _s) % 26
        BWDS_M4[_w, _s] = (BWD_M4[_w, (_c + _s) % 26] - _s) % 26
