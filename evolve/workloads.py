"""Write patterns to test policies on.

The search only ever sees TRAIN. VALIDATION picks the winner among its best ideas. HELD_OUT
is used once, at the end, for the reported numbers.
"""

import numpy as np

from .simulator import Shape


def uniform(rng, n, space=60_000):
    return rng.integers(0, space, n)


def skewed(rng, n, space=60_000, a=1.1):
    """A few keys get most of the updates, scattered across the key space."""
    rank = np.minimum(rng.zipf(a, n), space) - 1
    return rng.permutation(space)[rank]


def ordered(rng, n, late=0.05):
    """Mostly increasing keys, like timestamps, with some late arrivals."""
    keys = np.arange(n)
    slow = rng.random(n) < late
    return np.where(slow, np.maximum(0, keys - rng.integers(0, n // 4, n)), keys)


def hot_range(rng, n, space=60_000):
    """Load everything once, then keep updating one busy tenth of the keys."""
    load = rng.permutation(space)[: n // 2]
    start = rng.integers(0, space * 9 // 10)
    rest = n - len(load)
    busy = start + rng.integers(0, space // 10, rest)
    return np.concatenate([load, np.where(rng.random(rest) < 0.9, busy, rng.integers(0, space, rest))])


def moving_hotspot(rng, n, space=80_000):
    """The busy area drifts across the key space."""
    centre = np.linspace(0.1, 0.9, n) * space
    return np.clip(centre + rng.normal(0, space / 25, n), 0, space - 1).astype(int)


def mixed(rng, n):
    """Alternates between random and ordered phases."""
    parts = [
        uniform(rng, n // 4),
        ordered(rng, n // 4) + 60_000,
        skewed(rng, n // 4),
        ordered(rng, n // 4) + 90_000,
    ]
    return np.concatenate(parts)


SMALL = Shape(memtable=1000, file=500, level1=2500, ratio=8)

TRAIN = [
    ("uniform", uniform, 1, 120_000, Shape()),
    ("skewed", skewed, 2, 120_000, Shape()),
    ("ordered", ordered, 3, 100_000, Shape()),
    ("hot_range", hot_range, 4, 120_000, Shape()),
    ("uniform_small", uniform, 5, 70_000, SMALL),
    ("skewed_small", skewed, 6, 70_000, SMALL),
    ("ordered_small", ordered, 7, 70_000, SMALL),
    ("hot_range_small", hot_range, 8, 70_000, SMALL),
]

VALIDATION = [
    ("uniform", uniform, 51, 130_000, Shape()),
    ("skewed", skewed, 52, 130_000, Shape()),
    ("ordered", ordered, 53, 130_000, Shape()),
    ("hot_range", hot_range, 54, 130_000, Shape()),
    ("uniform_wide", lambda r, n: uniform(r, n, 200_000), 55, 130_000, Shape()),
    ("ordered_small", ordered, 56, 90_000, SMALL),
    ("uniform_small", uniform, 57, 90_000, SMALL),
]

# New random seeds, two patterns the search never saw, and a different database shape.
HELD_OUT = [
    ("uniform", uniform, 101, 160_000, Shape()),
    ("skewed", skewed, 102, 160_000, Shape()),
    ("ordered", ordered, 103, 140_000, Shape()),
    ("hot_range", hot_range, 104, 160_000, Shape()),
    ("moving_hotspot", moving_hotspot, 105, 160_000, Shape()),
    ("mixed", mixed, 106, 160_000, Shape()),
    ("uniform_other_shape", uniform, 107, 140_000, Shape(memtable=1500, file=600, level1=4000, ratio=6)),
    ("mixed_other_shape", mixed, 108, 140_000, Shape(memtable=3000, file=1500, level1=8000, ratio=8)),
]


def generate(entry):
    name, make, seed, n, shape = entry
    rng = np.random.default_rng(seed)
    keys = np.asarray(make(rng, n))
    return name, keys, rng.choice(keys, 4000), shape
