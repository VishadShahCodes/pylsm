"""The database: ties the WAL, memtable, SSTables, manifest and compaction together.

Write path:  WAL append -> memtable insert -> (memtable full) flush to a new L0 table
Read path:   memtable -> L0 tables newest first -> one table per level L1..Ln
Compaction:  leveled. L0 files overlap each other; L1 and below are sorted,
             non-overlapping runs whose size limit grows by `level_size_ratio`
             per level.
Recovery:    open MANIFEST -> delete orphan files -> replay WALs that are not
             yet flushed -> flush them into L0.

Flushes and compactions run inline on the writing thread. That keeps the
engine deterministic and easy to test. The cost is a latency spike on the
write that triggers one, which the benchmarks report as p99 latency.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import os
import threading
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

from . import manifest, wal
from .batch import WriteBatch
from .common import TOMBSTONE, BytesLike, Entry, merge_newest_wins, to_bytes
from .compaction import FileView, Policy, leveled
from .errors import ClosedError
from .memtable import MemTable
from .sstable import SSTableReader, SSTableWriter

_MISSING = object()
_L0_HARD_LIMIT = 4  # times the trigger, before the default policy steps in
_MAX_COMPACTIONS_PER_FLUSH = 1000


@dataclass(frozen=True)
class Options:
    memtable_bytes: int = 4 * 1024 * 1024
    block_size: int = 4096
    bloom_fp_rate: float | None = 0.01  # None disables bloom filters
    l0_compaction_trigger: int = 4
    level1_bytes: int = 10 * 1024 * 1024
    level_size_ratio: int = 10
    target_file_bytes: int = 2 * 1024 * 1024
    max_levels: int = 7
    sync: bool = False  # fsync the WAL on every write
    block_cache_blocks: int = 256  # per table
    compaction_policy: Policy = leveled


class DB:
    """A persistent, ordered key-value store.

    >>> with DB("data") as db:
    ...     db.put(b"user:1", b"Ada")
    ...     db.get(b"user:1")
    b'Ada'
    """

    def __init__(self, path: str | os.PathLike, options: Options | None = None, **overrides) -> None:
        self.path = os.fspath(path)
        opts = options or Options()
        self.options = dataclasses.replace(opts, **overrides) if overrides else opts
        os.makedirs(self.path, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._stats: Counter = Counter()
        self._policy_state: dict = {}
        self._wal: wal.WriteAheadLog | None = None
        self._recover()

    # ------------------------------------------------------------------ files

    def _table_path(self, number: int) -> str:
        return os.path.join(self.path, f"{number:06d}.sst")

    def _wal_path(self, number: int) -> str:
        return os.path.join(self.path, f"{number:06d}.log")

    def _alloc_number(self) -> int:
        n = self._next_file
        self._next_file += 1
        return n

    def _open_table(self, number: int) -> SSTableReader:
        table = SSTableReader(
            self._table_path(number), number=number, block_cache_size=self.options.block_cache_blocks
        )
        self._tables_made += 1
        table.born = self._tables_made
        return table

    def _save_manifest(self, log_number: int | None = None) -> None:
        if log_number is not None:
            self._log_number = log_number
        state = manifest.ManifestState(
            next_file=self._next_file,
            log_number=self._log_number,
            levels=[[t.number for t in level] for level in self._levels],
        )
        manifest.save(self.path, state)

    # --------------------------------------------------------------- recovery

    def _recover(self) -> None:
        state = manifest.load(self.path) or manifest.ManifestState()
        levels = state.levels + [[] for _ in range(self.options.max_levels - len(state.levels))]
        live = {n for level in levels for n in level}

        wal_numbers: list[int] = []
        for name in os.listdir(self.path):
            stem, ext = os.path.splitext(name)
            full = os.path.join(self.path, name)
            if ext == ".tmp":
                os.remove(full)  # half-written table or manifest from a crash
            elif ext == ".sst" and stem.isdigit() and int(stem) not in live:
                os.remove(full)  # written by a flush/compaction that never committed
                self._stats["orphan_tables_removed"] += 1
            elif ext == ".log" and stem.isdigit():
                wal_numbers.append(int(stem))

        self._next_file = max([state.next_file, *(n + 1 for n in wal_numbers)])
        self._log_number = state.log_number
        self._tables_made = 0
        tables = {n: self._open_table(n) for n in sorted(live)}  # oldest first, so ages stay in order
        self._levels: list[list[SSTableReader]] = [[tables[n] for n in level] for level in levels]

        self._mem = MemTable()
        for n in sorted(wal_numbers):
            path = self._wal_path(n)
            if n < state.log_number:
                os.remove(path)  # already flushed before the crash
                continue
            batches, dropped = wal.replay(path)
            self._stats["wal_bytes_dropped"] += dropped
            for batch in batches:
                self._stats["wal_batches_recovered"] += 1
                for key, value in batch:
                    self._mem.put(key, value)

        # Persist recovered writes as an L0 table and start a clean WAL.
        self._flush()

    # ------------------------------------------------------------------ writes

    def put(self, key: BytesLike, value: BytesLike) -> None:
        self._apply([(to_bytes(key), to_bytes(value))])

    def delete(self, key: BytesLike) -> None:
        self._apply([(to_bytes(key), TOMBSTONE)])

    def write(self, batch: WriteBatch) -> None:
        """Apply every operation in `batch` atomically."""
        if batch.ops:
            self._apply(batch.ops)

    @contextmanager
    def batch(self) -> Iterator[WriteBatch]:
        """`with db.batch() as b: b.put(...)` commits on exit, discards on error."""
        b = WriteBatch()
        yield b
        self.write(b)

    def _apply(self, ops: Sequence[Entry]) -> None:
        with self._lock:
            self._check_open()
            assert self._wal is not None
            self._stats["wal_bytes_written"] += self._wal.append(ops)
            for key, value in ops:
                self._mem.put(key, value)
                self._stats["user_bytes_written"] += len(key) + (0 if value is TOMBSTONE else len(value))
            self._stats["writes"] += len(ops)
            if self._mem.approx_bytes >= self.options.memtable_bytes:
                self._flush()

    # ------------------------------------------------------------------- reads

    def get(self, key: BytesLike, default=None):
        key = to_bytes(key)
        with self._lock:
            self._check_open()
            self._stats["reads"] += 1
            value = self._lookup(key)
        if value is None or value is TOMBSTONE:
            return default
        return value

    def _lookup(self, key: bytes):
        value = self._mem.get(key)
        if value is not None:
            return value
        for table in self._levels[0]:  # newest first; files may overlap
            value = table.get(key)
            if value is not None:
                return value
        for level in self._levels[1:]:  # at most one candidate file per level
            table = _find_table(level, key)
            if table is not None:
                value = table.get(key)
                if value is not None:
                    return value
        return None

    def __getitem__(self, key: BytesLike) -> bytes:
        value = self.get(key, _MISSING)
        if value is _MISSING:
            raise KeyError(key)
        return value

    def __setitem__(self, key: BytesLike, value: BytesLike) -> None:
        self.put(key, value)

    def __delitem__(self, key: BytesLike) -> None:
        self.delete(key)

    def __contains__(self, key: BytesLike) -> bool:
        return self.get(key, _MISSING) is not _MISSING

    def scan(
        self, start: BytesLike | None = None, end: BytesLike | None = None
    ) -> Iterator[tuple[bytes, bytes]]:
        """Yield (key, value) for start <= key < end in key order.

        The scan sees a consistent snapshot taken when iteration begins. Tables
        it reads are pinned, so a compaction running meanwhile cannot delete them.
        """
        lo = None if start is None else to_bytes(start)
        hi = None if end is None else to_bytes(end)
        with self._lock:
            self._check_open()
            sources: list = [self._mem.range(lo, hi)]
            pinned: list[SSTableReader] = []
            for i, level in enumerate(self._levels):
                tables = [t for t in level if _overlaps(t, lo, hi)]
                pinned.extend(tables)
                if i == 0:
                    sources.extend(t.iter(lo, hi) for t in tables)
                elif tables:
                    sources.append(itertools.chain.from_iterable(t.iter(lo, hi) for t in tables))
            for t in pinned:
                t.refs += 1
        try:
            for key, value in merge_newest_wins(sources):
                if value is not TOMBSTONE:
                    yield key, value
        finally:
            with self._lock:
                for t in pinned:
                    self._unref(t)

    def keys(self, start=None, end=None) -> Iterator[bytes]:
        return (k for k, _ in self.scan(start, end))

    # ----------------------------------------------------------- flush/compact

    def flush(self) -> None:
        """Write the memtable to a new L0 table now."""
        with self._lock:
            self._check_open()
            if len(self._mem):
                self._flush()

    def _flush(self) -> None:
        if len(self._mem):
            number = self._alloc_number()
            writer = SSTableWriter(
                self._table_path(number),
                block_size=self.options.block_size,
                bloom_fp_rate=self.options.bloom_fp_rate,
            )
            for key, value in self._mem.items():
                writer.add(key, value)
            self._stats["table_bytes_written"] += writer.finish()
            self._levels[0].insert(0, self._open_table(number))
            self._stats["flushes"] += 1

        # Commit point: the table is live and every older WAL is obsolete.
        new_log = self._alloc_number()
        self._save_manifest(log_number=new_log)
        if self._wal is not None:
            self._wal.close()
        self._wal = wal.WriteAheadLog(self._wal_path(new_log), sync=self.options.sync)
        self._mem = MemTable()
        for name in os.listdir(self.path):
            stem, ext = os.path.splitext(name)
            if ext == ".log" and stem.isdigit() and int(stem) < new_log:
                os.remove(os.path.join(self.path, name))
        self._maybe_compact()

    def _level_limit(self, level: int) -> int:
        return self.options.level1_bytes * self.options.level_size_ratio ** (level - 1)

    def _level_bytes(self, level: int) -> int:
        return sum(t.file_size for t in self._levels[level])

    def _overlapping(self, level: int, lo: bytes, hi: bytes) -> list[SSTableReader]:
        return [t for t in self._levels[level] if t.may_contain_range(lo, hi)]

    def _maybe_compact(self) -> None:
        for _ in range(_MAX_COMPACTIONS_PER_FLUSH):
            task = self._pick_compaction()
            if task is None:
                return
            self._compact(*task)

    def _pick_compaction(self):
        """Ask the policy what to merge, then add every file the merge needs to stay correct."""
        trigger, last = self.options.l0_compaction_trigger, self.options.max_levels - 1
        policy = self.options.compaction_policy
        if len(self._levels[0]) >= trigger * _L0_HARD_LIMIT:
            policy = leveled  # reads check every L0 file, so never let them pile up without end
        limits = [trigger, *(self._level_limit(i) for i in range(1, last)), math.inf]
        choice = policy(self._views(), limits, self._policy_state)
        if choice is None:
            return None
        level, picked = choice
        files = self._levels[level] if 0 <= level < last else []
        index = {i for i in picked if 0 <= i < len(files)}
        if not index:
            return None
        if level == 0:
            index = self._close_over_older(index)
        upper = [files[i] for i in sorted(index)]
        lo, hi = min(t.min_key for t in upper), max(t.max_key for t in upper)
        return level, upper, self._overlapping(level + 1, lo, hi)

    def _views(self) -> list[list[FileView]]:
        views = []
        for i, level in enumerate(self._levels):
            files = []
            for t in level:
                below = self._overlapping(i + 1, t.min_key, t.max_key) if i + 1 < len(self._levels) else ()
                overlap = sum(u.file_size for u in below)
                age = self._tables_made - t.born + 1
                files.append(FileView(t.file_size, overlap, age, t.min_key, t.max_key))
            views.append(files)
        return views

    def _close_over_older(self, index: set[int]) -> set[int]:
        """Grow an L0 selection until no older file it overlaps is left behind.

        Reads trust L0 over L1. Moving a newer value down past an older one in L0 would
        bring the older value back.
        """
        files, index = self._levels[0], set(index)
        for i in range(len(files)):  # newest first, so one pass is enough
            older = files[i]
            if any(k < i and older.may_contain_range(files[k].min_key, files[k].max_key) for k in index):
                index.add(i)
        return index

    def _compact(self, level: int, upper: list[SSTableReader], lower: list[SSTableReader]) -> None:
        out_level = level + 1
        inputs = upper + lower
        lo = min(t.min_key for t in inputs)
        hi = max(t.max_key for t in inputs)
        # A tombstone can be dropped only if no deeper level could still hold
        # an older value it is hiding.
        drop_tombstones = not any(
            self._overlapping(lvl, lo, hi) for lvl in range(out_level + 1, self.options.max_levels)
        )
        sources = [t.iter() for t in upper]  # newest first
        if lower:
            sources.append(itertools.chain.from_iterable(t.iter() for t in lower))

        outputs = self._write_run(merge_newest_wins(sources), drop_tombstones)

        upper_ids = {id(t) for t in upper}
        lower_ids = {id(t) for t in lower}
        self._levels[level] = [t for t in self._levels[level] if id(t) not in upper_ids]
        kept = [t for t in self._levels[out_level] if id(t) not in lower_ids]
        self._levels[out_level] = sorted(kept + outputs, key=lambda t: t.min_key)
        self._save_manifest()  # commit point

        for t in inputs:
            t.obsolete = True
            if t.refs == 0:
                self._delete_table(t)
        self._stats["compactions"] += 1
        self._stats["compaction_bytes_read"] += sum(t.file_size for t in inputs)

    def _write_run(self, entries: Iterator[Entry], drop_tombstones: bool) -> list[SSTableReader]:
        outputs: list[SSTableReader] = []
        writer: SSTableWriter | None = None
        number = 0
        try:
            for key, value in entries:
                if value is TOMBSTONE and drop_tombstones:
                    continue
                if writer is None:
                    number = self._alloc_number()
                    writer = SSTableWriter(
                        self._table_path(number),
                        block_size=self.options.block_size,
                        bloom_fp_rate=self.options.bloom_fp_rate,
                    )
                writer.add(key, value)
                if writer.estimated_size >= self.options.target_file_bytes:
                    self._stats["table_bytes_written"] += writer.finish()
                    outputs.append(self._open_table(number))
                    writer = None
            if writer is not None:
                self._stats["table_bytes_written"] += writer.finish()
                outputs.append(self._open_table(number))
                writer = None
        except BaseException:
            if writer is not None:
                writer.abort()
            for t in outputs:
                self._delete_table(t)
            raise
        return outputs

    def compact(self) -> None:
        """Flush, then merge every table into one sorted run on the deepest used level.

        Afterwards the store holds no tombstones and no duplicate versions.
        """
        with self._lock:
            self._check_open()
            if len(self._mem):
                self._flush()
            inputs = [t for level in self._levels for t in level]
            if not inputs:
                return
            target = max(1, max(i for i, level in enumerate(self._levels) if level))
            sources = [t.iter() for t in self._levels[0]]
            for level in self._levels[1:]:
                if level:
                    sources.append(itertools.chain.from_iterable(t.iter() for t in level))
            outputs = self._write_run(merge_newest_wins(sources), drop_tombstones=True)
            self._levels = [[] for _ in range(self.options.max_levels)]
            self._levels[target] = outputs
            self._save_manifest()
            for t in inputs:
                t.obsolete = True
                if t.refs == 0:
                    self._delete_table(t)
            self._stats["compactions"] += 1
            self._stats["compaction_bytes_read"] += sum(t.file_size for t in inputs)

    def _unref(self, table: SSTableReader) -> None:
        table.refs -= 1
        if table.refs == 0 and table.obsolete:
            self._delete_table(table)

    def _delete_table(self, table: SSTableReader) -> None:
        table.close()
        try:
            os.remove(table.path)
        except FileNotFoundError:
            pass

    # ------------------------------------------------------------------- misc

    def stats(self) -> dict:
        with self._lock:
            levels = [
                {"level": i, "files": len(level), "bytes": sum(t.file_size for t in level)}
                for i, level in enumerate(self._levels)
                if level
            ]
            s = dict(self._stats)
            user = s.get("user_bytes_written", 0)
            disk = s.get("wal_bytes_written", 0) + s.get("table_bytes_written", 0)
            s.update(
                memtable_entries=len(self._mem),
                memtable_bytes=self._mem.approx_bytes,
                levels=levels,
                bloom_negatives=sum(t.bloom_negatives for level in self._levels for t in level),
                write_amplification=round(disk / user, 2) if user else 0.0,
            )
            return s

    def _check_open(self) -> None:
        if self._closed:
            raise ClosedError("database is closed")

    def close(self) -> None:
        """Close files. Unflushed writes stay in the WAL and are replayed on the next open."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._wal is not None:
                self._wal.close()
            for level in self._levels:
                for t in level:
                    t.close()

    def __enter__(self) -> DB:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _find_table(level: list[SSTableReader], key: bytes) -> SSTableReader | None:
    """Binary search a sorted, non-overlapping level for the file that may hold key."""
    lo, hi = 0, len(level)
    while lo < hi:
        mid = (lo + hi) // 2
        if level[mid].max_key < key:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(level) and level[lo].min_key <= key:
        return level[lo]
    return None


def _overlaps(t: SSTableReader, lo: bytes | None, hi: bytes | None) -> bool:
    if t.count == 0:
        return False
    if lo is not None and t.max_key < lo:
        return False
    return not (hi is not None and t.min_key >= hi)
