# PyLSM

[![CI](https://github.com/VishadShahCodes/pylsm/actions/workflows/ci.yml/badge.svg)](https://github.com/VishadShahCodes/pylsm/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

A crash-safe **LSM-tree key-value store** written from scratch in pure Python, with no
dependencies. It has the same architecture as LevelDB, RocksDB and Cassandra's storage
engine: a write-ahead log, an in-memory memtable, immutable SSTables with bloom filters,
and leveled compaction. It's tested against process crashes and benchmarked against SQLite.

It also includes an experiment in improving itself: a small language model on a laptop
[rewrites the compaction rule](#searching-for-a-better-compaction-rule), and a simulator and the
real engine judge the result. The best rule cuts the longest write pause by 61% on 500,000 keys.

```python
from pylsm import DB

with DB("data") as db:
    db.put(b"user:1", b"Ada")
    db["user:2"] = "Grace"            # str works too (stored as UTF-8)
    db.get(b"user:1")                 # b'Ada'
    db.delete(b"user:2")

    with db.batch() as b:             # atomic: all or nothing, even across a crash
        b.put(b"acct:a", b"90").put(b"acct:b", b"110")

    for key, value in db.scan(b"acct:", b"acct;"):   # ordered range scan
        print(key, value)
```

## Architecture

```mermaid
flowchart LR
    W[put / delete / batch] --> WAL[(Write-ahead log<br/>CRC32 per record)]
    WAL --> M[MemTable<br/>hash map + lazy sort]
    M -- "full (4 MB)" --> L0[L0 SSTables<br/>may overlap]
    L0 -- "4 files" --> L1[L1: sorted, non-overlapping<br/>10 MB]
    L1 -- "over limit" --> L2[L2: 100 MB]
    L2 --> Ln[... x10 per level]
    R[get] -.-> M -.-> L0 -.-> L1 -.-> L2
    MF[(MANIFEST<br/>atomic rename)] --- L0 & L1 & L2
```

| Component | File | What it does |
|---|---|---|
| Write-ahead log | [`wal.py`](pylsm/wal.py) | Every batch is one length-prefixed, CRC32-checked record. Replay stops at the first torn or corrupt record and truncates there. |
| MemTable | [`memtable.py`](pylsm/memtable.py) | Buffers writes in a dict and sorts lazily for flushes and scans. |
| SSTable | [`sstable.py`](pylsm/sstable.py) | 4 KB checksummed data blocks, each with an entry-offset array for binary search, plus a sparse index, a bloom filter and a fixed footer. Written to `.tmp`, fsynced, then atomically renamed. |
| Bloom filter | [`bloom.py`](pylsm/bloom.py) | Optimal `m`/`k` for a 1% false-positive target, using Kirsch-Mitzenmacher double hashing over one BLAKE2b digest. |
| Manifest | [`manifest.py`](pylsm/manifest.py) | Lists the live tables per level and the oldest WAL still needed. Replacing it atomically is the commit point for every flush and compaction. |
| Compaction rules | [`compaction.py`](pylsm/compaction.py) | Decide which files to merge next. `leveled` is the default; `evolved` came out of the search. |
| Engine | [`db.py`](pylsm/db.py) | Read and write paths, compaction, snapshot scans, recovery and stats. |

### Design decisions

- **Leveled compaction.** L0 files overlap and are merged into L1 once there are 4 of them. From L1 down, each level is one sorted run of 2 MB files with a size limit 10 times the level above it. A point read checks at most one file per level, found by binary search. Each compaction picks its file round-robin across the key space, so no range starves.
- **The rule chooses, the engine keeps it correct.** A compaction rule is a plain function that names files to merge. The engine then adds every other file the merge needs, so a poor rule can make PyLSM slow but can't make it return wrong data.
- **Tombstones are dropped only when safe.** A delete marker is discarded during compaction only if no deeper level could still hold an older value it hides. Dropping it earlier would bring deleted data back.
- **K-way merge.** Flushes, compactions and scans all share one heap merge, `O(n log k)`, where the newest source wins.
- **Snapshot scans.** A scan pins the tables it reads with reference counts. A compaction running at the same time can retire those files but can't delete them until the scan finishes. The memtable is shared copy-on-write: the first write after a scan starts copies the dict, so the scan keeps its snapshot and nothing is copied up front.
- **Crash safety by construction.** No file is ever modified in place. Tables and the manifest are written to temp files, fsynced and renamed. On open, the engine deletes `.tmp` files and any table the manifest doesn't list, then replays every WAL at or above the manifest's `log_number`.
- **Inline flush and compaction.** Work runs on the writing thread, so behaviour is deterministic and testable. The cost shows up as tail latency, measured below.

## Correctness

61 tests run in CI on Linux, Windows and macOS with Python 3.10 to 3.13.

- **Real process crashes.** A child process writes with `sync=True` and is killed with `os._exit(1)`, which skips `close()`, `finally` blocks and buffer flushes. On reopen every acknowledged write is present. One test does this four times in a row.
- **Torn writes.** The WAL is cut in the middle of a 50-operation batch. Recovery keeps earlier records and drops the whole batch, never half of it.
- **Bit flips.** Corrupting a data block, the index or the footer raises `CorruptionError` instead of returning wrong data.
- **Model-based testing.** 30,000 random puts, overwrites, deletes and reads, with reopens mid-run, are checked step by step against a plain Python `dict`, then again after a full compaction.
- **Hostile compaction rules.** Rules that pick files at random, pick nonsense or never stop are run against the same `dict` check, and reads stay correct.
- **Structural checks.** Levels below L0 never overlap, L0 stays under its trigger, and a full compaction leaves no tombstones and no stale versions on disk.

```bash
pip install -e ".[dev]"
pytest -q
```

## Benchmarks

`python benchmarks/bench.py` writes 500,000 keys with 100-byte values. It compares against
SQLite (B-tree, WAL mode) with the same durability: every write goes to the OS without an
fsync, one write per call. Full output is in [`benchmarks/results/`](benchmarks/results/).

| Workload | PyLSM | PyLSM (no bloom) | SQLite |
|---|---:|---:|---:|
| Sequential writes (ops/s) | 28,600 | 37,066 | 21,340 |
| Random writes (ops/s) | **21,915** | 41,653 | 11,784 |
| Random reads, key exists (ops/s) | 39,441 | 23,026 | 93,937 |
| Random reads, key missing (ops/s) | 71,348 | 21,423 | 102,463 |
| Range scans of 100 keys (scans/s) | 3,929 | 6,415 | 18,427 |
| Random-write p99 latency (µs) | **53** | 27 | 225 |
| Random-write worst case (ms) | 3,645 | 1,345 | 37 |
| Write amplification | 4.6 | 4.6 | n/a |

Windows 11, Python 3.13.7, SQLite 3.50. Results vary by roughly ±10% between runs.

![Throughput chart](benchmarks/results/throughput.png)

**What the numbers say**

- **Random writes are about 1.9× faster than SQLite**, at a lower p99 latency. That's the LSM trade-off: a write is an append plus a dict insert, while a B-tree updates a page in place. All of PyLSM is interpreted Python, and SQLite is C.
- **Bloom filters make missing-key reads 3.3× faster** (71k vs 21k ops/s) and hits 1.7× faster, because L0 files that don't hold the key are skipped without a disk read. The cost shows in the write columns: filters are rebuilt in Python on every flush and compaction, and write amplification is 4.6, which roughly halves write throughput. Moving `BloomFilter.build` to C would recover most of that.
- **SQLite wins reads and scans.** Its B-tree lookup and cursor are compiled C, and a PyLSM scan has to merge the memtable, every overlapping L0 file and one run per level.
- **Inline compaction costs tail latency.** p99 stays at 53 µs, but the worst write waited 3.6 s while a cascade of compactions ran. The `evolved` rule below shortens that wait, and a background compaction thread would remove most of it.

**Profiling-driven fixes.** [`benchmarks/results/profile_read_hit.txt`](benchmarks/results/profile_read_hit.txt) holds the cProfile output.

| Change | Before | After |
|---|---:|---:|
| Per-block entry-offset index, so a lookup binary-searches raw bytes instead of decoding the whole block | 0.451 s / 20k gets | 0.272 s (**1.66×**) |
| Lazy, copy-on-write memtable snapshot for scans, instead of copying the memtable tail per scan | 446 scans/s | 3,929 scans/s (**8.8×**) |

On the 500k-key run the read-path fix shows up as about +10%, because block reads from the OS now dominate.

## Searching for a better compaction rule

The weak spot above is the longest pause: one unlucky write waits while many merges run in a row.
[`evolve/`](evolve/) looks for a rule that avoids this, following the idea of DeepMind's FunSearch
and AlphaEvolve at laptop scale.

1. `qwen3:8b`, running locally in Ollama, reads the best rules so far and writes a new one.
2. The code is checked against a short list of allowed Python, then run in a separate process with a time limit.
3. A simulator replays 8 write patterns and scores rewriting, longest pause, read cost and disk use.
4. A plain number tuner adjusts the constants of good rules. The best survive to the next round.

The search sees only the training workloads. The winner is picked on a second set and scored once on
a third, held-out set.

### On the real engine

500,000 random writes with PyLSM's default sizes, median of 3 runs:

| Rule | Longest pause | Bytes written per byte stored | Writes/s | Reads/s |
|---|---:|---:|---:|---:|
| `leveled` (default) | 2,459 ms | 4.61 | 33,157 | 57,073 |
| Least overlap first (as in RocksDB) | 2,330 ms | 4.54 | 33,366 | 58,029 |
| Paced, written by hand | 1,193 ms | 4.67 | 33,024 | 57,860 |
| **`evolved`** | **955 ms** | 4.74 | 32,644 | 56,914 |

The longest pause here is shorter than in the SQLite table because these runs are from a different
session; compare rows only within a table.

It isn't free. Over five smaller workloads (200,000 keys, quarter-size tables), `evolved` compared
with the default gave:

- longest pause **28% shorter** on average
- tenth-longest pause **81% longer**, because the work is spread over more, smaller pauses
- 4% more rewriting, 3% fewer writes/s and 5% fewer reads/s

That's why `leveled` is still the default. To switch:

```python
from pylsm import DB, Options
from pylsm.compaction import evolved

db = DB("data", Options(compaction_policy=evolved))
```

### Did the language model help?

Only a little, and not reliably. The same search was run three times with the model and three times
with number tuning alone. Lower is better, and 1.0 is PyLSM's default (simulator, held-out workloads):

| Run | With the model | Tuning only |
|---|---:|---:|
| 0 | **0.716** | 0.732 |
| 1 | 0.725 | 0.725 |
| 2 | 0.724 | 0.725 |

The model found something clearly better once in three runs. Most of the gain comes from the idea of
pacing the work, which was written by hand (0.734), and from fair measurement. `evolved` is the
winner of run 0, with its unused lines removed.

**Limits.** The simulator overstates the gain: it predicted a pause about 70% shorter, and the engine
delivered 61% on the large run and 28% on the small ones. Three runs are too few to say how often
the model helps. All timings are from one laptop.

```bash
pip install -e ".[dev,evolve]"
python -m evolve.search --start paced --rounds 60 --seed 0              # needs Ollama with qwen3:8b
python -m evolve.search --start paced --rounds 55 --seed 0 --no-model   # the comparison
python -m evolve.finalists                                              # pick on validation, score on held-out
python -m evolve.repeats                                                # the table above
python benchmarks/policies.py --full --n 500000                         # the real engine
```

## Run it

```bash
git clone https://github.com/VishadShahCodes/pylsm.git
cd pylsm
pip install -e .
python -m pylsm ./data          # interactive shell: put / get / del / scan / stats / compact
```

```
pylsm> put city Ahmedabad
OK
pylsm> put lang Python
OK
pylsm> scan
city = Ahmedabad
lang = Python
(2 keys)
pylsm> flush
OK
pylsm> stats
{
  "writes": 2,
  "flushes": 1,
  "levels": [{ "level": 0, "files": 1, ... }],
  ...
}
```

## Possible next steps

- Run flush and compaction on a background thread with an immutable memtable, to cut write tail latency.
- Rewrite bloom-filter construction and the merge loop in Rust (PyO3) or Cython; they dominate write cost.
- Add prefix compression inside data blocks and an optional per-block compression codec.
- Add a small SQL layer (`CREATE TABLE`, point `SELECT`) on top of the KV API.

## License

MIT. Built by [Vishad Shah](https://github.com/VishadShahCodes).
