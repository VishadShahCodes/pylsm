import itertools
import random

import pytest

from pylsm import DB, ClosedError, WriteBatch

# Tiny thresholds so a few thousand writes exercise flushes and multi-level compaction.
SMALL = {
    "memtable_bytes": 4 * 1024,
    "block_size": 256,
    "l0_compaction_trigger": 3,
    "level1_bytes": 16 * 1024,
    "level_size_ratio": 4,
    "target_file_bytes": 4 * 1024,
}


def test_put_get_delete(tmp_path):
    with DB(tmp_path) as db:
        db.put(b"a", b"1")
        db.put("b", "2")  # str is accepted and stored as UTF-8
        assert db.get(b"a") == b"1"
        assert db[b"b"] == b"2"
        db.put(b"a", b"3")
        assert db.get(b"a") == b"3"
        db.delete(b"a")
        assert db.get(b"a") is None
        assert db.get(b"a", b"default") == b"default"
        assert b"a" not in db and b"b" in db
        with pytest.raises(KeyError):
            db[b"a"]


def test_empty_value_is_not_a_delete(tmp_path):
    with DB(tmp_path, **SMALL) as db:
        db.put(b"k", b"")
        db.flush()
        assert db.get(b"k") == b""
        assert b"k" in db


def test_scan_order_range_and_tombstones(tmp_path):
    with DB(tmp_path, **SMALL) as db:
        for i in range(500):
            db.put(f"k{i:04d}", f"v{i}")
        for i in range(0, 500, 3):
            db.delete(f"k{i:04d}")
        expected = [(f"k{i:04d}".encode(), f"v{i}".encode()) for i in range(500) if i % 3]
        assert list(db.scan()) == expected
        assert list(db.scan(b"k0100", b"k0110")) == [e for e in expected if b"k0100" <= e[0] < b"k0110"]
        assert list(db.keys(b"k0490")) == [e[0] for e in expected if e[0] >= b"k0490"]


def test_atomic_batch(tmp_path):
    with DB(tmp_path) as db:
        db.put(b"x", b"old")
        with db.batch() as b:
            b.put(b"a", b"1").put(b"b", b"2").delete(b"x")
        assert (db.get(b"a"), db.get(b"b"), db.get(b"x")) == (b"1", b"2", None)

        with pytest.raises(RuntimeError), db.batch() as b:
            b.put(b"never", b"1")
            raise RuntimeError("abort")
        assert db.get(b"never") is None

        wb = WriteBatch()
        wb.put(b"c", b"3")
        db.write(wb)
        assert db.get(b"c") == b"3"


def test_persistence_across_reopen(tmp_path):
    with DB(tmp_path, **SMALL) as db:
        for i in range(2000):
            db.put(f"key{i}", f"val{i}")
        db.delete(b"key5")
    with DB(tmp_path, **SMALL) as db:
        assert db.get(b"key1999") == b"val1999"
        assert db.get(b"key5") is None
        assert sum(1 for _ in db.scan()) == 1999


def test_flush_and_compaction_build_levels(tmp_path):
    with DB(tmp_path, **SMALL) as db:
        for i in range(20000):
            db.put(f"key{i:06d}", "x" * 20)
        s = db.stats()
        assert s["flushes"] > 10
        assert s["compactions"] > 3
        assert max(lvl["level"] for lvl in s["levels"]) >= 2
        # L0 must stay under the trigger after each write completes.
        l0 = next((lvl["files"] for lvl in s["levels"] if lvl["level"] == 0), 0)
        assert l0 < SMALL["l0_compaction_trigger"]


def test_levels_below_zero_do_not_overlap(tmp_path):
    with DB(tmp_path, **SMALL) as db:
        rng = random.Random(1)
        for _ in range(15000):
            db.put(rng.randbytes(6), b"v" * 16)
        for level in db._levels[1:]:
            for a, b in itertools.pairwise(level):
                assert a.max_key < b.min_key


def test_randomized_against_dict_model(tmp_path):
    """Random puts, overwrites and deletes must always agree with a plain dict."""
    rng = random.Random(42)
    model = {}
    keys = [f"k{i:05d}".encode() for i in range(3000)]
    db = DB(tmp_path, **SMALL)
    for step in range(30000):
        k = rng.choice(keys)
        r = rng.random()
        if r < 0.65:
            v = rng.randbytes(rng.randint(0, 40))
            db.put(k, v)
            model[k] = v
        elif r < 0.85:
            db.delete(k)
            model.pop(k, None)
        else:
            assert db.get(k) == model.get(k)
        if step % 7000 == 6999:  # reopen now and then: exercises recovery mid-workload
            db.close()
            db = DB(tmp_path, **SMALL)
    assert list(db.scan()) == sorted(model.items())
    db.compact()
    assert list(db.scan()) == sorted(model.items())
    db.close()


def test_full_compaction_removes_tombstones_and_versions(tmp_path):
    with DB(tmp_path, **SMALL) as db:
        for round_ in range(3):
            for i in range(1000):
                db.put(f"k{i:04d}", f"v{round_}")
        for i in range(500):
            db.delete(f"k{i:04d}")
        db.compact()
        tables = [t for level in db._levels for t in level]
        assert sum(t.count for t in tables) == 500  # only live keys remain on disk
        assert db.get(b"k0999") == b"v2"


def test_scan_survives_concurrent_compaction(tmp_path):
    with DB(tmp_path, **SMALL) as db:
        for i in range(3000):
            db.put(f"k{i:05d}", "v")
        it = db.scan()
        first = [next(it) for _ in range(10)]
        for i in range(3000, 9000):  # forces flushes + compactions mid-scan
            db.put(f"k{i:05d}", "v")
        rest = list(it)
        # The scan sees the snapshot from when it started.
        assert len(first) + len(rest) == 3000


def test_use_after_close_raises(tmp_path):
    db = DB(tmp_path)
    db.close()
    with pytest.raises(ClosedError):
        db.put(b"a", b"1")


def test_bloom_filter_can_be_disabled(tmp_path):
    with DB(tmp_path, bloom_fp_rate=None, **SMALL) as db:
        for i in range(2000):
            db.put(f"k{i}", "v")
        assert db.get(b"k1500") == b"v"
        assert db.get(b"missing") is None
        assert db.stats()["bloom_negatives"] == 0
