"""Write-ahead log.

Every write is appended here before it touches the memtable, so a crash never
loses an acknowledged write (with sync=True) and never leaves a half-applied
batch.

Record layout (little endian)::

    +-----------+------------+---------------------------------------------+
    | crc32 u32 | length u32 | payload (length bytes)                      |
    +-----------+------------+---------------------------------------------+

    payload = count u32, then `count` ops:
              op u8 (0 = put, 1 = delete) | key_len u32 | value_len u32 | key | value

A crash can leave a torn record at the end of the file. Replay stops at the
first record that is short or fails its checksum, and truncates the file there.
"""

from __future__ import annotations

import os
import struct
import zlib
from collections.abc import Sequence

from .common import TOMBSTONE, Entry

HEADER = struct.Struct("<II")  # crc32 of payload, payload length
COUNT = struct.Struct("<I")
OP = struct.Struct("<BII")  # op, key length, value length
OP_PUT = 0
OP_DELETE = 1


def encode_batch(ops: Sequence[Entry]) -> bytes:
    parts = [COUNT.pack(len(ops))]
    for key, value in ops:
        if value is TOMBSTONE:
            parts.append(OP.pack(OP_DELETE, len(key), 0))
            parts.append(key)
        else:
            parts.append(OP.pack(OP_PUT, len(key), len(value)))
            parts.append(key)
            parts.append(value)
    payload = b"".join(parts)
    return HEADER.pack(zlib.crc32(payload), len(payload)) + payload


def decode_batch(payload: bytes) -> list[Entry]:
    (count,) = COUNT.unpack_from(payload, 0)
    pos = COUNT.size
    ops: list[Entry] = []
    for _ in range(count):
        op, klen, vlen = OP.unpack_from(payload, pos)
        pos += OP.size
        key = payload[pos : pos + klen]
        pos += klen
        if op == OP_DELETE:
            ops.append((key, TOMBSTONE))
        else:
            ops.append((key, payload[pos : pos + vlen]))
            pos += vlen
    if pos != len(payload):
        raise ValueError("payload length does not match its ops")
    return ops


class WriteAheadLog:
    def __init__(self, path: str, sync: bool = False) -> None:
        self.path = path
        self.sync = sync
        self._f = open(path, "ab")

    def append(self, ops: Sequence[Entry]) -> int:
        """Append one atomic batch. Returns the number of bytes written."""
        record = encode_batch(ops)
        self._f.write(record)
        self._f.flush()  # hand the bytes to the OS: survives a process crash
        if self.sync:
            os.fsync(self._f.fileno())  # force to disk: survives a power loss
        return len(record)

    def close(self) -> None:
        if not self._f.closed:
            self._f.flush()
            os.fsync(self._f.fileno())
            self._f.close()


def replay(path: str) -> tuple[list[list[Entry]], int]:
    """Read every intact batch from a log file.

    Returns (batches, dropped_bytes). If the tail of the file is torn or
    corrupt, it is cut off so later appends start from a clean boundary.
    """
    with open(path, "rb") as f:
        data = f.read()

    batches: list[list[Entry]] = []
    pos = 0
    while pos + HEADER.size <= len(data):
        crc, length = HEADER.unpack_from(data, pos)
        start = pos + HEADER.size
        end = start + length
        if end > len(data):
            break  # torn write: header made it to disk, payload did not
        payload = data[start:end]
        if zlib.crc32(payload) != crc:
            break  # corrupt record: stop, everything after it is untrusted
        try:
            batches.append(decode_batch(payload))
        except (struct.error, ValueError):
            break
        pos = end

    dropped = len(data) - pos
    if dropped:
        with open(path, "r+b") as f:
            f.truncate(pos)
            f.flush()
            os.fsync(f.fileno())
    return batches, dropped
