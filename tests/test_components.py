import os
import random

import pytest

from pylsm import wal
from pylsm.bloom import BloomFilter
from pylsm.common import TOMBSTONE, merge_newest_wins
from pylsm.errors import CorruptionError
from pylsm.memtable import MemTable
from pylsm.sstable import SSTableReader, SSTableWriter

# ---------------------------------------------------------------- bloom filter

def test_bloom_has_no_false_negatives():
    keys = [f"key-{i}".encode() for i in range(5000)]
    bf = BloomFilter.build(keys, len(keys), 0.01)
    assert all(k in bf for k in keys)


def test_bloom_false_positive_rate_is_near_target():
    keys = [f"key-{i}".encode() for i in range(10000)]
    bf = BloomFilter.build(keys, len(keys), 0.01)
    probes = [f"other-{i}".encode() for i in range(20000)]
    fp = sum(p in bf for p in probes) / len(probes)
    assert fp < 0.02  # target 1%, allow sampling noise


def test_bloom_roundtrip():
    bf = BloomFilter.build([b"a", b"b"], 2, 0.01)
    again = BloomFilter.from_bytes(bf.to_bytes())
    assert b"a" in again and b"b" in again
    assert again.num_bits == bf.num_bits and again.num_hashes == bf.num_hashes


# -------------------------------------------------------------------- memtable

def test_memtable_sorted_iteration_and_range():
    m = MemTable()
    for k in [b"c", b"a", b"b", b"e", b"d"]:
        m.put(k, k.upper())
    m.put(b"b", TOMBSTONE)
    assert [k for k, _ in m.items()] == [b"a", b"b", b"c", b"d", b"e"]
    assert list(m.range(b"b", b"d")) == [(b"b", TOMBSTONE), (b"c", b"C")]
    assert m.get(b"b") is TOMBSTONE
    assert m.get(b"zz") is None


def test_memtable_range_is_a_snapshot():
    m = MemTable()
    for k in [b"a", b"b", b"c"]:
        m.put(k, b"old")
    it = m.range(None, None)
    assert next(it) == (b"a", b"old")
    m.put(b"b", b"new")  # overwrite after the scan started
    m.put(b"bb", b"new")  # brand-new key after the scan started
    assert list(it) == [(b"b", b"old"), (b"c", b"old")]
    assert m.get(b"b") == b"new"


def test_memtable_size_accounting_on_overwrite():
    m = MemTable()
    m.put(b"k", b"x" * 100)
    before = m.approx_bytes
    m.put(b"k", b"y" * 10)
    assert m.approx_bytes == before - 90


# --------------------------------------------------------------------- merging

def test_merge_newest_wins_and_keeps_tombstones():
    newest = [(b"a", b"new"), (b"c", TOMBSTONE)]
    oldest = [(b"a", b"old"), (b"b", b"old"), (b"c", b"old")]
    assert list(merge_newest_wins([newest, oldest])) == [
        (b"a", b"new"),
        (b"b", b"old"),
        (b"c", TOMBSTONE),
    ]


# ------------------------------------------------------------------------- WAL

def test_wal_replay_roundtrip(tmp_path):
    path = str(tmp_path / "1.log")
    log = wal.WriteAheadLog(path)
    log.append([(b"a", b"1")])
    log.append([(b"b", b"2"), (b"a", TOMBSTONE)])
    log.close()
    batches, dropped = wal.replay(path)
    assert dropped == 0
    assert batches == [[(b"a", b"1")], [(b"b", b"2"), (b"a", TOMBSTONE)]]


def test_wal_torn_tail_is_truncated(tmp_path):
    path = str(tmp_path / "1.log")
    log = wal.WriteAheadLog(path)
    log.append([(b"a", b"1")])
    log.append([(b"b", b"2" * 50)])
    log.close()
    size = os.path.getsize(path)
    with open(path, "r+b") as f:
        f.truncate(size - 7)  # simulate a crash in the middle of the 2nd record
    batches, dropped = wal.replay(path)
    assert batches == [[(b"a", b"1")]]
    assert dropped > 0
    # The file was cut back to the last good record, so appends work again.
    log = wal.WriteAheadLog(path)
    log.append([(b"c", b"3")])
    log.close()
    assert wal.replay(path)[0] == [[(b"a", b"1")], [(b"c", b"3")]]


def test_wal_corrupt_record_stops_replay(tmp_path):
    path = str(tmp_path / "1.log")
    log = wal.WriteAheadLog(path)
    for i in range(3):
        log.append([(f"k{i}".encode(), b"v")])
    log.close()
    data = bytearray(open(path, "rb").read())
    record_len = len(data) // 3
    data[record_len + 10] ^= 0xFF  # flip a byte inside record 2
    open(path, "wb").write(bytes(data))
    batches, _ = wal.replay(path)
    assert batches == [[(b"k0", b"v")]]


# -------------------------------------------------------------------- SSTables

def _build_table(path, entries, **kw):
    w = SSTableWriter(path, **kw)
    for k, v in entries:
        w.add(k, v)
    w.finish()
    return SSTableReader(path)


def test_sstable_point_lookups_and_iteration(tmp_path):
    entries = [(f"key-{i:05d}".encode(), f"value-{i}".encode()) for i in range(0, 3000, 2)]
    entries[10] = (entries[10][0], TOMBSTONE)
    t = _build_table(str(tmp_path / "1.sst"), entries, block_size=512)
    assert t.num_blocks > 10
    for k, v in entries:
        assert t.get(k) == v if v is not TOMBSTONE else t.get(k) is TOMBSTONE
    assert t.get(b"key-00001") is None  # between two keys
    assert t.get(b"zzz") is None  # past the end
    assert list(t.iter()) == entries
    assert list(t.iter(b"key-00100", b"key-00110")) == [
        (f"key-{i:05d}".encode(), f"value-{i}".encode()) for i in range(100, 110, 2)
    ]
    t.close()


def test_sstable_rejects_unsorted_keys(tmp_path):
    w = SSTableWriter(str(tmp_path / "1.sst"))
    w.add(b"b", b"1")
    with pytest.raises(ValueError):
        w.add(b"a", b"1")
    w.abort()
    assert not os.listdir(tmp_path)


def test_sstable_detects_block_corruption(tmp_path):
    path = str(tmp_path / "1.sst")
    _build_table(path, [(b"a", b"1" * 100), (b"b", b"2" * 100)]).close()
    data = bytearray(open(path, "rb").read())
    data[20] ^= 0xFF  # inside the first data block
    open(path, "wb").write(bytes(data))
    t = SSTableReader(path)
    with pytest.raises(CorruptionError):
        t.get(b"a")
    t.close()


def test_sstable_detects_footer_corruption(tmp_path):
    path = str(tmp_path / "1.sst")
    _build_table(path, [(b"a", b"1")]).close()
    data = bytearray(open(path, "rb").read())
    data[-1] ^= 0xFF  # magic number
    open(path, "wb").write(bytes(data))
    with pytest.raises(CorruptionError):
        SSTableReader(path)


def test_sstable_bloom_skips_absent_keys(tmp_path):
    rng = random.Random(7)
    entries = sorted((rng.randbytes(12), b"v") for _ in range(2000))
    t = _build_table(str(tmp_path / "1.sst"), entries)
    for _ in range(1000):
        t.get(rng.randbytes(12))
    assert t.bloom_negatives > 950
    t.close()
