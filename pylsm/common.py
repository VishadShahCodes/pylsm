"""Small shared pieces: the tombstone marker, key coercion and the k-way merge."""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Iterator


class _Tombstone:
    """Marks a deleted key. A delete is just a write of this value."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "TOMBSTONE"


TOMBSTONE = _Tombstone()

Value = bytes | _Tombstone
Entry = tuple[bytes, Value]
BytesLike = bytes | bytearray | memoryview | str


def to_bytes(x: BytesLike) -> bytes:
    """Accept bytes-like objects or str (encoded as UTF-8)."""
    if isinstance(x, bytes):
        return x
    if isinstance(x, (bytearray, memoryview)):
        return bytes(x)
    if isinstance(x, str):
        return x.encode("utf-8")
    raise TypeError(f"keys and values must be bytes or str, not {type(x).__name__}")


def merge_newest_wins(sources: Iterable[Iterable[Entry]]) -> Iterator[Entry]:
    """K-way merge of sorted iterators.

    `sources` must be ordered newest first. When several sources hold the same
    key, only the newest version is yielded. Tombstones are passed through so the
    caller decides whether to drop them.

    Runs in O(n log k) for n total entries across k sources.
    """
    heap = []
    for rank, src in enumerate(sources):
        it = iter(src)
        first = next(it, None)
        if first is not None:
            # (key, rank) is unique, so tuple comparison never reaches the iterator.
            heap.append((first[0], rank, first[1], it))
    heapq.heapify(heap)

    last_key = None
    while heap:
        key, rank, value, it = heap[0]
        nxt = next(it, None)
        if nxt is None:
            heapq.heappop(heap)
        else:
            heapq.heapreplace(heap, (nxt[0], rank, nxt[1], it))
        if key == last_key:
            continue  # an older version of a key we already emitted
        last_key = key
        yield key, value
