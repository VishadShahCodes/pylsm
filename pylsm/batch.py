from __future__ import annotations

from .common import TOMBSTONE, BytesLike, Entry, to_bytes


class WriteBatch:
    """A group of puts and deletes that is applied atomically.

    The whole batch is written to the WAL as one checksummed record, so after a
    crash either every operation in it is recovered or none is.
    """

    def __init__(self) -> None:
        self.ops: list[Entry] = []

    def put(self, key: BytesLike, value: BytesLike) -> WriteBatch:
        self.ops.append((to_bytes(key), to_bytes(value)))
        return self

    def delete(self, key: BytesLike) -> WriteBatch:
        self.ops.append((to_bytes(key), TOMBSTONE))
        return self

    def __len__(self) -> int:
        return len(self.ops)
