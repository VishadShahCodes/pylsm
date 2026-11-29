"""Benchmark PyLSM against SQLite (the stdlib's B-tree engine).

    python benchmarks/bench.py                # 500k keys, writes results to benchmarks/results/
    python benchmarks/bench.py --n 20000      # quicker run

Fairness notes
* Both engines get one write per call, durable to the OS but not fsynced:
  PyLSM with sync=False, SQLite in WAL mode with synchronous=OFF and autocommit.
* SQLite uses a `WITHOUT ROWID` table keyed by the BLOB, the closest layout to a KV store.
* Same keys, values and access order for both engines, fixed random seed.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import platform
import pstats
import random
import shutil
import sqlite3
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pylsm import DB  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


class PyLSMEngine:
    name = "PyLSM"

    def __init__(self, path: str, **opts) -> None:
        self.db = DB(path, **opts)

    def put(self, k: bytes, v: bytes) -> None:
        self.db.put(k, v)

    def get(self, k: bytes):
        return self.db.get(k)

    def scan(self, start: bytes, count: int) -> int:
        n = 0
        for _ in self.db.scan(start):
            n += 1
            if n == count:
                break
        return n

    def close(self) -> None:
        self.db.close()


class SQLiteEngine:
    name = "SQLite"

    def __init__(self, path: str) -> None:
        self.conn = sqlite3.connect(os.path.join(path, "kv.sqlite"), isolation_level=None)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=OFF")
        self.conn.execute("CREATE TABLE kv (k BLOB PRIMARY KEY, v BLOB) WITHOUT ROWID")

    def put(self, k: bytes, v: bytes) -> None:
        self.conn.execute("INSERT OR REPLACE INTO kv VALUES (?, ?)", (k, v))

    def get(self, k: bytes):
        row = self.conn.execute("SELECT v FROM kv WHERE k = ?", (k,)).fetchone()
        return row[0] if row else None

    def scan(self, start: bytes, count: int) -> int:
        rows = self.conn.execute("SELECT k, v FROM kv WHERE k >= ? ORDER BY k LIMIT ?", (start, count))
        return sum(1 for _ in rows)

    def close(self) -> None:
        self.conn.close()


def timed_writes(engine, keys, value):
    lat = []
    t0 = time.perf_counter()
    for k in keys:
        s = time.perf_counter_ns()
        engine.put(k, value)
        lat.append(time.perf_counter_ns() - s)
    elapsed = time.perf_counter() - t0
    lat.sort()
    return {
        "ops_per_sec": len(keys) / elapsed,
        "p50_us": lat[len(lat) // 2] / 1000,
        "p99_us": lat[int(len(lat) * 0.99)] / 1000,
        "max_ms": lat[-1] / 1e6,
    }


def timed(fn, ops):
    t0 = time.perf_counter()
    fn()
    return {"ops_per_sec": ops / (time.perf_counter() - t0)}


def run(n: int, value_size: int, seed: int) -> dict:
    rng = random.Random(seed)
    keys = [f"user{i:012d}".encode() for i in range(n)]
    shuffled = keys[:]
    rng.shuffle(shuffled)
    value = rng.randbytes(value_size)
    reads = rng.sample(keys, min(n, 50_000))
    # Absent keys that sort *between* stored keys, so the min/max range check
    # cannot reject them and the bloom filter is what gets measured.
    missing = [k + b"x" for k in rng.sample(keys, len(reads))]
    scan_starts = rng.sample(keys, 1000)

    results: dict = {}
    configs = [
        ("PyLSM", lambda p: PyLSMEngine(p)),
        ("PyLSM (no bloom)", lambda p: PyLSMEngine(p, bloom_fp_rate=None)),
        ("SQLite", lambda p: SQLiteEngine(p)),
    ]
    for label, make in configs:
        print(f"\n== {label}")
        r: dict = {}
        tmp = tempfile.mkdtemp(prefix="pylsm-bench-")
        try:
            os.makedirs(os.path.join(tmp, "seq"))
            e = make(os.path.join(tmp, "seq"))
            r["fill_seq"] = timed_writes(e, keys, value)
            e.close()
            print(f"fill_seq      {r['fill_seq']['ops_per_sec']:>10,.0f} ops/s")

            os.makedirs(os.path.join(tmp, "rand"))
            e = make(os.path.join(tmp, "rand"))
            r["fill_random"] = timed_writes(e, shuffled, value)
            print(
                f"fill_random   {r['fill_random']['ops_per_sec']:>10,.0f} ops/s"
                f"   p99 {r['fill_random']['p99_us']:.0f} us"
            )
            if isinstance(e, PyLSMEngine):
                s = e.db.stats()
                r["write_amplification"] = s["write_amplification"]
                r["levels"] = s["levels"]
                r["compactions"] = s.get("compactions", 0)

            assert all(e.get(k) == value for k in reads[:200])
            r["read_hit"] = timed(lambda e=e: [e.get(k) for k in reads], len(reads))
            print(f"read_hit      {r['read_hit']['ops_per_sec']:>10,.0f} ops/s")
            assert all(e.get(k) is None for k in missing[:200])
            r["read_miss"] = timed(lambda e=e: [e.get(k) for k in missing], len(missing))
            print(f"read_miss     {r['read_miss']['ops_per_sec']:>10,.0f} ops/s")
            r["scan_100"] = timed(lambda e=e: [e.scan(k, 100) for k in scan_starts], len(scan_starts))
            print(f"scan_100      {r['scan_100']['ops_per_sec']:>10,.0f} scans/s")
            e.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        results[label] = r
    return results


def profile_reads(n: int, value_size: int) -> str:
    tmp = tempfile.mkdtemp(prefix="pylsm-prof-")
    try:
        db = DB(tmp)
        rng = random.Random(1)
        keys = [f"user{i:012d}".encode() for i in range(n)]
        for k in keys:
            db.put(k, b"x" * value_size)
        sample = rng.sample(keys, min(n, 20_000))
        prof = cProfile.Profile()
        prof.enable()
        for k in sample:
            db.get(k)
        prof.disable()
        db.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out = io.StringIO()
    pstats.Stats(prof, stream=out).sort_stats("tottime").print_stats(8)
    # Keep the report free of local directory names.
    return out.getvalue().replace(os.path.dirname(HERE) + os.sep, "")


def write_report(results: dict, args, profile: str) -> None:
    outdir = os.path.join(HERE, "results")
    os.makedirs(outdir, exist_ok=True)
    meta = {
        "n": args.n,
        "value_size": args.value_size,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "sqlite": sqlite3.sqlite_version,
    }
    with open(os.path.join(outdir, "results.json"), "w") as f:
        json.dump({"meta": meta, "results": results}, f, indent=2)
    with open(os.path.join(outdir, "profile_read_hit.txt"), "w") as f:
        f.write(profile)

    rows = [
        ("Sequential writes", "fill_seq", "ops/s"),
        ("Random writes", "fill_random", "ops/s"),
        ("Random reads (key exists)", "read_hit", "ops/s"),
        ("Random reads (key missing)", "read_miss", "ops/s"),
        ("Range scans (100 keys)", "scan_100", "scans/s"),
    ]
    engines = list(results)
    lines = ["| Workload | " + " | ".join(engines) + " |", "|---" * (len(engines) + 1) + "|"]
    for title, key, unit in rows:
        cells = [f"{results[e][key]['ops_per_sec']:,.0f}" for e in engines]
        lines.append(f"| {title} ({unit}) | " + " | ".join(cells) + " |")
    lines.append(
        "| Random-write p99 latency (us) | "
        + " | ".join(f"{results[e]['fill_random']['p99_us']:,.0f}" for e in engines)
        + " |"
    )
    lines.append(
        "| Random-write worst case (ms) | "
        + " | ".join(f"{results[e]['fill_random']['max_ms']:,.1f}" for e in engines)
        + " |"
    )
    table = "\n".join(lines)
    with open(os.path.join(outdir, "results.md"), "w") as f:
        f.write(
            f"{args.n:,} keys, {args.value_size}-byte values, Python {meta['python']}, "
            f"SQLite {meta['sqlite']}, {meta['platform']}\n\n{table}\n"
        )
    print("\n" + table)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping chart")
        return
    labels = [r[0].replace(" (", "\n(") for r in rows]
    colors = {"PyLSM": "#2563eb", "PyLSM (no bloom)": "#93c5fd", "SQLite": "#9ca3af"}
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    width = 0.8 / len(engines)
    for i, e in enumerate(engines):
        vals = [results[e][r[1]]["ops_per_sec"] for r in rows]
        xs = [j + (i - (len(engines) - 1) / 2) * width for j in range(len(rows))]
        ax.bar(xs, vals, width, label=e, color=colors.get(e))
    ax.set_xticks(range(len(rows)), labels, fontsize=8)
    ax.set_ylabel("operations per second")
    ax.set_title(f"PyLSM vs SQLite, {args.n:,} keys, {args.value_size}-byte values")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "throughput.png"))
    print(f"chart written to {os.path.join(outdir, 'throughput.png')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500_000)
    ap.add_argument("--value-size", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    results = run(args.n, args.value_size, args.seed)
    profile = profile_reads(min(args.n, 50_000), args.value_size)
    write_report(results, args, profile)


if __name__ == "__main__":
    main()
