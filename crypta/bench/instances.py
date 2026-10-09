"""Seeded benchmark instances.

Three key-recovery tiers of increasing difficulty:

====  ===================================  ==========================================
tier  known to the analyst                 unknown
====  ===================================  ==========================================
1     rotor order, rings, start positions  plugboard
2     rotor order, rings                   start positions, plugboard
3     reflector only                       rotor order, rings, positions, plugboard
====  ===================================  ==========================================

Every instance is a pure function of (split, tier, length, plugs, seed), so the
exact benchmark can be regenerated anywhere.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from ..enigma.kernels import decrypt
from ..enigma.machine import EnigmaKey
from ..scoring.corpus import sample_plaintext
from ..search.workspace import Problem


@dataclass
class Instance:
    id: str
    split: str
    tier: int
    length: int
    n_plugs: int
    key: np.ndarray
    plaintext: np.ndarray
    ciphertext: np.ndarray

    def problem(self) -> Problem:
        k = EnigmaKey.from_array(self.key)
        return Problem(
            ciphertext=self.ciphertext,
            rotors=k.rotors if self.tier <= 2 else None,
            rings=k.rings if self.tier <= 2 else None,
            positions=k.positions if self.tier == 1 else None,
            reflector=k.reflector,
        )

    def oracle(self, decrypted: np.ndarray) -> float:
        return float(np.mean(decrypted == self.plaintext))


def _seed(*parts) -> int:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:8], "little")


def random_key(rng: np.random.Generator, n_plugs: int) -> EnigmaKey:
    rotors = tuple(int(x) for x in rng.permutation(5)[:3])
    letters = rng.permutation(26)
    return EnigmaKey(
        rotors=rotors,  # type: ignore[arg-type]
        rings=tuple(int(x) for x in rng.integers(0, 26, 3)),  # type: ignore[arg-type]
        positions=tuple(int(x) for x in rng.integers(0, 26, 3)),  # type: ignore[arg-type]
        reflector=0,
        plugs=[(int(letters[2 * i]), int(letters[2 * i + 1])) for i in range(n_plugs)],
    )


def make_instance(split: str, tier: int, length: int, n_plugs: int, seed: int) -> Instance:
    rng = np.random.default_rng(_seed(split, tier, length, n_plugs, seed))
    key = random_key(rng, n_plugs).to_array()
    pt = sample_plaintext(split, length, rng)
    ct = decrypt(key, pt)  # Enigma is an involution: encryption == decryption
    return Instance(f"{split}-t{tier}-n{length}-p{n_plugs}-s{seed}", split, tier, length, n_plugs, key, pt, ct)


def make_suite(split: str, tiers, lengths, plugs, seeds) -> list[Instance]:
    return [make_instance(split, t, n, p, s) for t in tiers for n in lengths for p in plugs for s in seeds]
