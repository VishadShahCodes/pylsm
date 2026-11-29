"""In-memory write buffer.

A hash map gives O(1) puts and gets. The sorted key order that flushes and
range scans need is built lazily and cached until a new key arrives.

Why not a skip list, as LevelDB uses? In CPython every step of a skip list's
node walk runs in the interpreter, while dict operations and `sorted()` (Timsort)
run in C. Writes are far more frequent than flushes, so paying one C-speed sort
per flush beats paying interpreted pointer-chasing on every put.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator

from .common import TOMBSTONE, Entry, Value

_ENTRY_OVERHEAD = 16  # rough per-entry bookkeeping cost used for flush sizing


class MemTable:
    def __init__(self) -> None:
        self._data: dict[bytes, Value] = {}
        self._sorted: list[bytes] | None = None
        self._shared = False  # an open scan holds a reference to self._data
        self.approx_bytes = 0

    def put(self, key: bytes, value: Value) -> None:
        if self._shared:
            # Copy-on-write: open scans keep the old dict as their snapshot.
            # Costs one copy per burst of writes during a scan, nothing otherwise.
            self._data = dict(self._data)
            self._shared = False
        old = self._data.get(key)
        if old is None:
            self._sorted = None  # new key: cached order is stale
            self.approx_bytes += len(key) + _ENTRY_OVERHEAD
        elif old is not TOMBSTONE:
            self.approx_bytes -= len(old)
        self._data[key] = value
        if value is not TOMBSTONE:
            self.approx_bytes += len(value)

    def get(self, key: bytes) -> Value | None:
        """The value, TOMBSTONE if deleted here, or None if this memtable has no entry."""
        return self._data.get(key)

    def __len__(self) -> int:
        return len(self._data)

    def _keys(self) -> list[bytes]:
        if self._sorted is None:
            self._sorted = sorted(self._data)
        return self._sorted

    def items(self) -> Iterator[Entry]:
        data = self._data
        for k in self._keys():
            yield k, data[k]

    def range(self, start: bytes | None, end: bytes | None) -> Iterator[Entry]:
        """A lazy snapshot of entries with start <= key < end.

        Nothing is copied up front. The sorted key list is never mutated (a new
        key builds a new list), and the dict is copied on the next write, so the
        iterator keeps seeing the state as of this call.
        """
        keys = self._keys()
        data = self._data
        self._shared = True
        i = 0 if start is None else bisect_left(keys, start)
        j = len(keys) if end is None else bisect_left(keys, end)
        return ((keys[n], data[keys[n]]) for n in range(i, j))
