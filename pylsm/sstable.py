"""Sorted String Table: an immutable, sorted, on-disk run of key/value pairs.

File layout::

    +----------------+----------------+-----+-------------+--------------+--------+
    | data block 0   | data block 1   | ... | index block | bloom filter | footer |
    +----------------+----------------+-----+-------------+--------------+--------+

    data block   = entries... | entry_offset u32 * n | n u32 | crc32 u32
                   entry = flags u8 (1 = tombstone) | key_len u32 | value_len u32 | key | value
    index block  = per data block: first_len u32 | last_len u32 | offset u64 | size u32 | first | last
    footer (44B) = index_off u64 | index_len u32 | bloom_off u64 | bloom_len u32 |
                   entry_count u64 | meta_crc32 u32 | magic u64

A point lookup costs at most one block read: range check against the file's
min/max key, then the bloom filter, then a binary search over the in-memory
index, then a binary search inside one (cached) block.

The per-block offset array (LevelDB calls these restart points) lets that last
search jump straight to entry i and decode only ~log2(n) keys. Profiling showed
that decoding every entry of a block in Python was ~75% of read time before it.

Files are written to `<name>.tmp`, fsynced, then atomically renamed, so a
reader never sees a half-written table.
"""

from __future__ import annotations

import os
import struct
import threading
import zlib
from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Iterator

from .bloom import BloomFilter
from .common import TOMBSTONE, Value
from .errors import CorruptionError

ENTRY = struct.Struct("<BII")
INDEX_ENTRY = struct.Struct("<IIQI")
FOOTER = struct.Struct("<QIQIQIQ")
CRC = struct.Struct("<I")
COUNT = struct.Struct("<I")
MAGIC = int.from_bytes(b"PYLSMSST", "little")
FLAG_TOMBSTONE = 1


class SSTableWriter:
    def __init__(
        self,
        path: str,
        *,
        block_size: int = 4096,
        bloom_fp_rate: float | None = 0.01,
    ) -> None:
        self.path = path
        self._tmp = path + ".tmp"
        self._f = open(self._tmp, "wb")
        self.block_size = block_size
        self.bloom_fp_rate = bloom_fp_rate
        self._block = bytearray()
        self._entry_offsets: list[int] = []
        self._block_first: bytes | None = None
        self._last_key: bytes | None = None
        self._index: list[tuple[bytes, bytes, int, int]] = []
        self._keys: list[bytes] = []  # kept so the bloom filter is sized exactly
        self._offset = 0
        self.count = 0

    @property
    def estimated_size(self) -> int:
        return self._offset + len(self._block)

    def add(self, key: bytes, value: Value) -> None:
        if self._last_key is not None and key <= self._last_key:
            raise ValueError("keys must be added in strictly increasing order")
        self._entry_offsets.append(len(self._block))
        if value is TOMBSTONE:
            self._block += ENTRY.pack(FLAG_TOMBSTONE, len(key), 0)
            self._block += key
        else:
            self._block += ENTRY.pack(0, len(key), len(value))
            self._block += key
            self._block += value
        if self._block_first is None:
            self._block_first = key
        self._last_key = key
        self._keys.append(key)
        self.count += 1
        if len(self._block) >= self.block_size:
            self._flush_block()

    def _flush_block(self) -> None:
        if not self._block:
            return
        n = len(self._entry_offsets)
        self._block += struct.pack(f"<{n}I", *self._entry_offsets)
        self._block += COUNT.pack(n)
        data = bytes(self._block)
        self._f.write(data)
        self._f.write(CRC.pack(zlib.crc32(data)))
        size = len(data) + CRC.size
        assert self._block_first is not None and self._last_key is not None
        self._index.append((self._block_first, self._last_key, self._offset, size))
        self._offset += size
        self._block = bytearray()
        self._entry_offsets = []
        self._block_first = None

    def finish(self) -> int:
        """Write index, bloom filter and footer, then publish the file. Returns its size."""
        self._flush_block()
        index = bytearray()
        for first, last, off, size in self._index:
            index += INDEX_ENTRY.pack(len(first), len(last), off, size)
            index += first
            index += last
        bloom = b""
        if self.bloom_fp_rate:
            bloom = BloomFilter.build(self._keys, len(self._keys), self.bloom_fp_rate).to_bytes()
        index_off = self._offset
        bloom_off = index_off + len(index)
        meta_crc = zlib.crc32(bytes(index) + bloom)
        self._f.write(index)
        self._f.write(bloom)
        self._f.write(
            FOOTER.pack(index_off, len(index), bloom_off, len(bloom), self.count, meta_crc, MAGIC)
        )
        self._f.flush()
        os.fsync(self._f.fileno())
        self._f.close()
        os.replace(self._tmp, self.path)
        self._keys = []
        return bloom_off + len(bloom) + FOOTER.size

    def abort(self) -> None:
        if not self._f.closed:
            self._f.close()
        if os.path.exists(self._tmp):
            os.remove(self._tmp)


class SSTableReader:
    """Read-only view of one table. Index and bloom filter stay in memory."""

    def __init__(self, path: str, *, number: int = 0, block_cache_size: int = 64) -> None:
        self.path = path
        self.number = number
        self.born = 0  # creation order, set by the engine; compaction policies use it as the age
        self.refs = 0  # open scans holding this table
        self.obsolete = False  # replaced by a compaction; delete when refs hits 0
        self.bloom_negatives = 0
        self._lock = threading.Lock()
        self._cache: OrderedDict[int, tuple[bytes, tuple[int, ...]]] = OrderedDict()
        self._cache_cap = block_cache_size
        self._f = open(path, "rb")
        try:
            self._load_meta()
        except Exception:
            self._f.close()
            raise

    def _load_meta(self) -> None:
        size = os.fstat(self._f.fileno()).st_size
        if size < FOOTER.size:
            raise CorruptionError(f"{self.path}: file too small to be an SSTable")
        self._f.seek(size - FOOTER.size)
        index_off, index_len, bloom_off, bloom_len, count, meta_crc, magic = FOOTER.unpack(
            self._f.read(FOOTER.size)
        )
        if magic != MAGIC:
            raise CorruptionError(f"{self.path}: bad magic number")
        if bloom_off != index_off + index_len or bloom_off + bloom_len + FOOTER.size != size:
            raise CorruptionError(f"{self.path}: footer offsets do not add up")
        self._f.seek(index_off)
        meta = self._f.read(index_len + bloom_len)
        if zlib.crc32(meta) != meta_crc:
            raise CorruptionError(f"{self.path}: index or bloom filter checksum mismatch")

        self.file_size = size
        self.count = count
        self._first_keys: list[bytes] = []
        self._last_keys: list[bytes] = []
        self._offsets: list[int] = []
        self._sizes: list[int] = []
        pos = 0
        while pos < index_len:
            flen, llen, off, bsize = INDEX_ENTRY.unpack_from(meta, pos)
            pos += INDEX_ENTRY.size
            self._first_keys.append(meta[pos : pos + flen])
            pos += flen
            self._last_keys.append(meta[pos : pos + llen])
            pos += llen
            self._offsets.append(off)
            self._sizes.append(bsize)
        self.bloom = BloomFilter.from_bytes(meta[index_len:]) if bloom_len else None
        self.min_key = self._first_keys[0] if self._first_keys else b""
        self.max_key = self._last_keys[-1] if self._last_keys else b""

    @property
    def num_blocks(self) -> int:
        return len(self._offsets)

    def _read_block(self, i: int) -> tuple[bytes, tuple[int, ...]]:
        """The block's raw bytes plus the offset of every entry in it."""
        cached = self._cache.get(i)
        if cached is not None:
            self._cache.move_to_end(i)
            return cached
        with self._lock:
            self._f.seek(self._offsets[i])
            raw = self._f.read(self._sizes[i])
        data, (crc,) = raw[: -CRC.size], CRC.unpack(raw[-CRC.size :])
        if zlib.crc32(data) != crc:
            raise CorruptionError(f"{self.path}: block {i} checksum mismatch")
        (n,) = COUNT.unpack_from(data, len(data) - COUNT.size)
        trailer = len(data) - COUNT.size - 4 * n
        if trailer < 0:
            raise CorruptionError(f"{self.path}: block {i} has an impossible entry count")
        offsets = struct.unpack_from(f"<{n}I", data, trailer)
        block = (data, offsets)
        self._cache[i] = block
        if len(self._cache) > self._cache_cap:
            self._cache.popitem(last=False)
        return block

    @staticmethod
    def _lower_bound(data: bytes, offsets: tuple[int, ...], key: bytes) -> int:
        """Index of the first entry whose key is >= key, decoding only O(log n) keys."""
        unpack, esz = ENTRY.unpack_from, ENTRY.size
        lo, hi = 0, len(offsets)
        while lo < hi:
            mid = (lo + hi) >> 1
            off = offsets[mid]
            klen = unpack(data, off)[1]
            if data[off + esz : off + esz + klen] < key:
                lo = mid + 1
            else:
                hi = mid
        return lo

    @staticmethod
    def _entry(data: bytes, off: int) -> tuple[bytes, Value]:
        flags, klen, vlen = ENTRY.unpack_from(data, off)
        s = off + ENTRY.size
        key = data[s : s + klen]
        if flags & FLAG_TOMBSTONE:
            return key, TOMBSTONE
        return key, data[s + klen : s + klen + vlen]

    def may_contain_range(self, lo: bytes, hi: bytes) -> bool:
        return self.count > 0 and not (self.max_key < lo or self.min_key > hi)

    def get(self, key: bytes) -> Value | None:
        """The stored value, TOMBSTONE, or None when this table has no entry for key."""
        if self.count == 0 or key < self.min_key or key > self.max_key:
            return None
        if self.bloom is not None and not self.bloom.might_contain(key):
            self.bloom_negatives += 1
            return None
        i = bisect_left(self._last_keys, key)
        if i == len(self._last_keys):
            return None
        data, offsets = self._read_block(i)
        j = self._lower_bound(data, offsets, key)
        if j < len(offsets):
            k, value = self._entry(data, offsets[j])
            if k == key:
                return value
        return None

    def iter(self, start: bytes | None = None, end: bytes | None = None) -> Iterator[tuple[bytes, Value]]:
        """Entries with start <= key < end, in key order, tombstones included."""
        b = 0 if start is None else bisect_left(self._last_keys, start)
        entry = self._entry
        for i in range(b, self.num_blocks):
            if end is not None and self._first_keys[i] >= end:
                return
            data, offsets = self._read_block(i)
            j = 0 if start is None or i > b else self._lower_bound(data, offsets, start)
            for idx in range(j, len(offsets)):
                key, value = entry(data, offsets[idx])
                if end is not None and key >= end:
                    return
                yield key, value

    def close(self) -> None:
        self._cache.clear()
        if not self._f.closed:
            self._f.close()
