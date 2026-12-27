"""A fast model of PyLSM's file layout, for scoring thousands of policy decisions a second.

It tracks which keys are in which file but stores no values, and follows the same rules as
the engine: flush, L0 closure, merge with overlapping files, split at the target size. The
final numbers in the README come from the real engine, not from here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pylsm.compaction import FileView, Policy, leveled

ENTRY_BYTES = 129  # 16-byte key, 100-byte value, headers and bloom filter
L0_HARD_LIMIT = 4


@dataclass(frozen=True)
class Shape:
    """Table sizes counted in entries; the defaults are PyLSM's, shrunk 16 times."""

    memtable: int = 2000
    file: int = 1000
    l0_trigger: int = 4
    level1: int = 5000
    ratio: int = 10
    levels: int = 6


class File:
    __slots__ = ("keys", "max", "min", "number", "size")

    def __init__(self, keys: np.ndarray, number: int):
        self.keys, self.number = keys, number
        self.min, self.max = int(keys[0]), int(keys[-1])
        self.size = len(keys) * ENTRY_BYTES


def merge(runs: list[np.ndarray]) -> np.ndarray:
    """Sorted unique keys. A stable sort is quick here because the input is already in sorted runs."""
    keys = np.concatenate(runs)
    keys.sort(kind="stable")
    return keys[np.concatenate(([True], keys[1:] != keys[:-1]))]


class PolicyError(Exception):
    """The policy returned something that is not a valid choice."""


class Simulator:
    def __init__(self, policy: Policy, shape: Shape = Shape()):
        self.policy, self.shape, self.state = policy, shape, {}
        self.levels: list[list[File]] = [[] for _ in range(shape.levels)]
        self.next = 0
        self.user = self.written = self.worst_pause = 0
        self.pauses: list[int] = []
        s = shape
        self.limits = [
            s.l0_trigger,
            *(s.level1 * s.ratio**i * ENTRY_BYTES for i in range(s.levels - 2)),
            math.inf,
        ]

    def _file(self, keys) -> File:
        self.next += 1
        return File(keys, self.next)

    def write(self, keys: np.ndarray) -> None:
        """Fill and flush one memtable at a time."""
        for i in range(0, len(keys), self.shape.memtable):
            chunk = keys[i : i + self.shape.memtable]
            self.user += len(chunk)
            f = self._file(np.unique(chunk))
            self.levels[0].insert(0, f)
            before = self.written
            self.written += len(f.keys)
            for _ in range(200):
                if not self._step():
                    break
            self.pauses.append(self.written - before)

    def settle(self) -> None:
        """Do whatever work the policy left undone, so that putting it off is not free."""
        self.policy, self.state = leveled, {}
        while self._step():
            pass

    def _overlapping(self, level, lo, hi):
        return [f for f in self.levels[level] if f.max >= lo and f.min <= hi]

    def views(self):
        out = []
        for i, level in enumerate(self.levels):
            if i + 1 < len(self.levels) and self.levels[i + 1]:
                sizes = np.array([0, *(f.size for f in self.levels[i + 1])]).cumsum()
                lows = np.array([f.min for f in self.levels[i + 1]])
                highs = np.array([f.max for f in self.levels[i + 1]])
                a = np.searchsorted(highs, [f.min for f in level], "left")
                b = np.searchsorted(lows, [f.max for f in level], "right")
                over = (sizes[np.maximum(b, a)] - sizes[a]).tolist() if level else []
            else:
                over = [0] * len(level)
            out.append(
                [
                    FileView(f.size, o, self.next + 1 - f.number, f.min, f.max)
                    for f, o in zip(level, over, strict=True)
                ]
            )
        return out

    def _step(self) -> bool:
        policy = self.policy
        if len(self.levels[0]) >= self.shape.l0_trigger * L0_HARD_LIMIT:
            policy = leveled
        choice = policy(self.views(), list(self.limits), self.state)
        if choice is None:
            return False
        try:
            level, picked = choice
            level, picked = int(level), {int(i) for i in picked}
        except (TypeError, ValueError) as e:
            raise PolicyError(f"expected None or (level, [indexes]), got {choice!r:.80}") from e
        if not 0 <= level < len(self.levels) - 1:
            raise PolicyError(f"level {level} does not exist or has nothing below it")
        files = self.levels[level]
        picked = {i for i in picked if 0 <= i < len(files)}
        if not picked:
            return False
        if level == 0:
            for i, old in enumerate(files):
                if any(k < i and old.max >= files[k].min and old.min <= files[k].max for k in picked):
                    picked.add(i)
        upper = [files[i] for i in sorted(picked)]
        lower = self._overlapping(level + 1, min(f.min for f in upper), max(f.max for f in upper))
        merged = merge([f.keys for f in upper + lower])
        n = self.shape.file
        new = [self._file(merged[i : i + n]) for i in range(0, len(merged), n)]
        self.written += len(merged)
        gone = {id(f) for f in upper + lower}
        self.levels[level] = [f for f in files if id(f) not in gone]
        kept = [f for f in self.levels[level + 1] if id(f) not in gone]
        self.levels[level + 1] = sorted(kept + new, key=lambda f: f.min)
        return True

    def read_cost(self, keys: np.ndarray) -> float:
        """Average number of files checked per point read (each check costs a bloom filter lookup)."""
        checks, todo = 0, np.asarray(keys)
        for i, level in enumerate(self.levels):
            groups = [[f] for f in level] if i == 0 else ([level] if level else [])
            for files in groups:
                if not len(todo):
                    break
                j = np.searchsorted([f.max for f in files], todo)
                inside = j < len(files)
                inside[inside] = np.array([f.min for f in files])[j[inside]] <= todo[inside]
                checks += int(inside.sum())
                found = np.zeros(len(todo), bool)
                found[inside] = np.isin(todo[inside], np.concatenate([f.keys for f in files]))
                todo = todo[~found]
        return checks / len(keys)

    def metrics(self) -> dict[str, float]:
        stored = sum(len(f.keys) for level in self.levels for f in level)
        live = len(np.unique(np.concatenate([f.keys for level in self.levels for f in level])))
        return {
            "write_amp": 1 + self.written / self.user,  # the 1 is the write-ahead log
            "worst_pause": max(self.pauses) / self.shape.memtable,
            "space_amp": stored / live,
        }
