"""Bloom filter used by each SSTable to skip disk reads for absent keys.

Sizing follows the standard formulas for n keys and a target false-positive
rate p:

    m = -n * ln(p) / (ln 2)^2      bits
    k = (m / n) * ln 2             hash functions

Instead of k independent hashes, one 128-bit BLAKE2b digest is split into two
64-bit halves h1 and h2 and combined as h1 + i*h2 (Kirsch and Mitzenmacher,
"Less Hashing, Same Performance", 2006).
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Iterable

_HEADER = struct.Struct("<QI")  # number of bits, number of hash functions
_LN2 = math.log(2)


class BloomFilter:
    __slots__ = ("bits", "num_bits", "num_hashes")

    def __init__(self, num_bits: int, num_hashes: int, bits: bytearray | None = None) -> None:
        self.num_bits = num_bits
        self.num_hashes = num_hashes
        self.bits = bits if bits is not None else bytearray((num_bits + 7) // 8)

    @classmethod
    def for_capacity(cls, n: int, fp_rate: float) -> BloomFilter:
        if not 0 < fp_rate < 1:
            raise ValueError("fp_rate must be between 0 and 1")
        n = max(1, n)
        m = max(64, math.ceil(-n * math.log(fp_rate) / (_LN2 * _LN2)))
        k = max(1, round(m / n * _LN2))
        return cls(m, k)

    @classmethod
    def build(cls, keys: Iterable[bytes], n: int, fp_rate: float) -> BloomFilter:
        bf = cls.for_capacity(n, fp_rate)
        for key in keys:
            bf.add(key)
        return bf

    def _positions(self, key: bytes):
        h1, h2 = struct.unpack("<QQ", hashlib.blake2b(key, digest_size=16).digest())
        h2 |= 1  # odd step, so positions never collapse onto one bit
        m = self.num_bits
        for i in range(self.num_hashes):
            yield (h1 + i * h2) % m

    def add(self, key: bytes) -> None:
        bits = self.bits
        for p in self._positions(key):
            bits[p >> 3] |= 1 << (p & 7)

    def might_contain(self, key: bytes) -> bool:
        bits = self.bits
        for p in self._positions(key):
            if not bits[p >> 3] & (1 << (p & 7)):
                return False
        return True

    __contains__ = might_contain

    def to_bytes(self) -> bytes:
        return _HEADER.pack(self.num_bits, self.num_hashes) + bytes(self.bits)

    @classmethod
    def from_bytes(cls, data: bytes) -> BloomFilter:
        m, k = _HEADER.unpack_from(data, 0)
        bits = bytearray(data[_HEADER.size :])
        if len(bits) != (m + 7) // 8:
            raise ValueError("bloom filter length does not match its header")
        return cls(m, k, bits)
