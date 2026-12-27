"""One number per policy: how its costs compare with PyLSM's default. 1.0 is equal, lower is better."""

import math

import numpy as np

from pylsm.compaction import leveled

from .simulator import Simulator
from .workloads import HELD_OUT, TRAIN, VALIDATION, generate

# How much each cost matters. Fixed before the search started.
IMPORTANCE = {"write_amp": 0.4, "worst_pause": 0.3, "read_checks": 0.2, "space_amp": 0.1}
SETS = {"train": TRAIN, "validation": VALIDATION, "held_out": HELD_OUT}
_cache: dict = {}


def prepared(which: str):
    if which not in _cache:
        loads = [generate(w) for w in SETS[which]]
        _cache[which] = loads, [run(leveled, w) for w in loads]
    return _cache[which]


def run(policy, workload) -> dict[str, float]:
    """Play one workload, checking read cost at five moments so a policy cannot tidy up just for the end."""
    _, keys, sample, shape = workload
    sim, reads = Simulator(policy, shape), []
    for part, probe in zip(np.array_split(keys, 5), np.array_split(sample, 5), strict=True):
        sim.write(part)
        reads.append(sim.read_cost(np.concatenate([probe, part[:: max(1, len(part) // 800)]])))
    space = sim.metrics()["space_amp"]
    sim.settle()
    return sim.metrics() | {"space_amp": space} | {"read_checks": sum(reads) / len(reads)}


def evaluate(policy, which: str = "train") -> dict:
    loads, base = prepared(which)
    rows, logs = {}, []
    for w, b in zip(loads, base, strict=True):
        m = run(policy, w)
        logs.append(sum(k * math.log(m[name] / b[name]) for name, k in IMPORTANCE.items()))
        rows[w[0]] = {name: round(m[name], 2) for name in m} | {"score": round(math.exp(logs[-1]), 4)}
    return {"score": math.exp(sum(logs) / len(logs)), "workloads": rows}
