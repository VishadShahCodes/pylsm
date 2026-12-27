"""Hand-written policies to beat. Without these, "better than before" would mean little."""

from pathlib import Path

from pylsm.compaction import leveled

from .sandbox import compile_policy


def _by(score):
    def pick(levels, limits, state):
        if len(levels[0]) >= limits[0]:
            return 0, range(len(levels[0]))
        for level in range(1, len(levels) - 1):
            files = levels[level]
            if sum(f.size for f in files) > limits[level]:
                return level, [min(range(len(files)), key=lambda i: score(files[i]))]
        return None

    return pick


# RocksDB's default choice (kMinOverlappingRatio): the file that is cheapest to push down.
min_overlap = _by(lambda f: f.overlap / f.size)
oldest_first = _by(lambda f: -f.age)
largest_first = _by(lambda f: -f.size)

PACED = (Path(__file__).parent / "paced.py").read_text(encoding="utf-8")
paced = compile_policy(PACED)

BASELINES = {
    "leveled (PyLSM default)": leveled,
    "min overlap (RocksDB style)": min_overlap,
    "oldest first": oldest_first,
    "largest first": largest_first,
    "paced (hand-written)": paced,
}
