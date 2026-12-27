"""Compare compaction policies on the real engine (the search itself uses a simulator).

    python benchmarks/policies.py                       # quarter-size tables, five workloads
    python benchmarks/policies.py --full --n 500000     # PyLSM's default sizes, random writes only

Every policy gets the same keys in the same order. Policies take turns, and each number is the
median over the repeats, so a slow moment on the machine does not favour one of them.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evolve.baselines import min_overlap, paced  # noqa: E402
from evolve.workloads import hot_range, moving_hotspot, ordered, skewed, uniform  # noqa: E402
from pylsm import DB  # noqa: E402
from pylsm.compaction import evolved, leveled  # noqa: E402

POLICIES = {"leveled": leveled, "min overlap": min_overlap, "paced": paced, "evolved": evolved}
WORKLOADS = {
    "uniform": uniform,
    "skewed": skewed,
    "ordered": ordered,
    "hot range": hot_range,
    "moving hotspot": moving_hotspot,
}


def uniform_wide(rng, n):
    """Every key once, in random order: the same load as fill_random in bench.py."""
    return rng.permutation(n)


# A quarter of PyLSM's default sizes, so that a short run still fills several levels.
SIZES = {"memtable_bytes": 1 << 20, "level1_bytes": 10 << 18, "target_file_bytes": 1 << 19}


def run(policy, sizes: dict, keys: list[bytes], reads: list[bytes]) -> dict[str, float]:
    value, clock = os.urandom(100), time.perf_counter_ns
    folder = tempfile.mkdtemp(prefix="pylsm-policy-")
    try:
        with DB(folder, compaction_policy=policy, **sizes) as db:
            slowest, stalled, began = [0] * 10, 0, clock()
            for k in keys:
                t = clock()
                db.put(k, value)
                t = clock() - t
                if t > 100_000_000:
                    stalled += 1
                if t > slowest[0]:
                    slowest[0] = t
                    slowest.sort()
            wrote = clock() - began
            stats = db.stats()
            began = clock()
            for k in reads:
                db.get(k)
            read = clock() - began
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return {
        "worst_write_ms": slowest[-1] / 1e6,
        "tenth_worst_write_ms": slowest[0] / 1e6,
        "writes_over_100ms": stalled,
        "writes_per_s": len(keys) / wrote * 1e9,
        "reads_per_s": len(reads) / read * 1e9,
        "write_amp": stats["write_amplification"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=250_000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--full", action="store_true", help="default table sizes, random writes only")
    ap.add_argument("--only", nargs="*", choices=list(POLICIES), default=list(POLICIES))
    args = ap.parse_args()
    sizes = {} if args.full else SIZES
    workloads = {"uniform": uniform_wide} if args.full else WORKLOADS
    results: dict = {}
    for name, make in workloads.items():
        rng = np.random.default_rng(900)
        ids = np.asarray(make(rng, args.n))
        keys = [b"%016d" % k for k in ids.tolist()]
        reads = [b"%016d" % k for k in rng.choice(ids, 20_000).tolist()]
        rows: dict = {p: [] for p in args.only}
        for r in range(args.repeats):
            order = args.only
            for p in order[r % len(order) :] + order[: r % len(order)]:
                rows[p].append(run(POLICIES[p], sizes, keys, reads))
        results[name] = {
            p: {k: round(statistics.median(x[k] for x in v), 2) for k in v[0]} for p, v in rows.items()
        }
        for p, v in results[name].items():
            print(f"{name:15} {p:12}", "  ".join(f"{k} {x:,.1f}" for k, x in v.items()), flush=True)
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    report = {"n": args.n, "repeats": args.repeats, "sizes": sizes or "defaults", "results": results}
    with open(os.path.join(folder, "policies_full.json" if args.full else "policies.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
