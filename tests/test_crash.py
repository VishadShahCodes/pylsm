"""Crash-recovery tests.

The strongest ones run the writer in a separate process and kill it with
os._exit, which skips close(), flushes, finally blocks and atexit handlers:
the closest a test can get to pulling the plug.
"""

import os
import subprocess
import sys
import textwrap

from pylsm import DB
from pylsm.sstable import SSTableWriter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run_and_crash(path, body):
    script = textwrap.dedent(
        f"""
        import os, sys
        sys.path.insert(0, {ROOT!r})
        from pylsm import DB
        db = DB({str(path)!r}, sync=True, memtable_bytes=8192, l0_compaction_trigger=3,
                level1_bytes=32768, target_file_bytes=8192)
        """
    ) + textwrap.dedent(body) + "\nos._exit(1)\n"
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 1, proc.stderr


def test_acknowledged_writes_survive_process_crash(tmp_path):
    _run_and_crash(
        tmp_path,
        """
        for i in range(2000):
            db.put(f"k{i:05d}", f"v{i}")
        db.delete("k00042")
        """,
    )
    with DB(tmp_path) as db:
        assert db.get(b"k01999") == b"v1999"
        assert db.get(b"k00042") is None
        assert sum(1 for _ in db.scan()) == 1999


def test_crash_with_only_wal_data(tmp_path):
    _run_and_crash(tmp_path, "db.put('only', 'in-the-wal')\n")
    with DB(tmp_path) as db:
        assert db.get(b"only") == b"in-the-wal"
        assert db.stats()["wal_batches_recovered"] == 1


def test_batch_is_all_or_nothing_after_torn_write(tmp_path):
    with DB(tmp_path) as db:
        db.put(b"before", b"1")
        with db.batch() as b:
            for i in range(50):
                b.put(f"batch{i}", "x" * 20)
        wal_files = [f for f in os.listdir(tmp_path) if f.endswith(".log")]
    assert len(wal_files) == 1
    path = os.path.join(tmp_path, wal_files[0])
    with open(path, "r+b") as f:  # tear the batch record in half
        f.truncate(os.path.getsize(path) - 300)
    with DB(tmp_path) as db:
        assert db.get(b"before") == b"1"
        assert not any(k.startswith(b"batch") for k in db.keys())  # noqa: SIM118 (DB is not a dict)
        assert db.stats()["wal_bytes_dropped"] > 0


def test_uncommitted_table_is_discarded(tmp_path):
    """A table written by a flush that crashed before the manifest update is an orphan."""
    with DB(tmp_path) as db:
        db.put(b"a", b"1")
    orphan = os.path.join(tmp_path, "999999.sst")
    w = SSTableWriter(orphan)
    w.add(b"ghost", b"boo")
    w.finish()
    open(os.path.join(tmp_path, "000123.sst.tmp"), "wb").write(b"half written")
    with DB(tmp_path) as db:
        assert db.get(b"ghost") is None
        assert db.get(b"a") == b"1"
        assert db.stats()["orphan_tables_removed"] == 1
    assert not os.path.exists(orphan)
    assert not any(f.endswith(".tmp") for f in os.listdir(tmp_path))


def test_repeated_crashes_lose_nothing(tmp_path):
    for round_ in range(4):
        _run_and_crash(
            tmp_path,
            f"""
            for i in range(800):
                db.put(f"r{round_}-{{i:04d}}", "v" * 20)
            """,
        )
    with DB(tmp_path) as db:
        assert sum(1 for _ in db.scan()) == 4 * 800
