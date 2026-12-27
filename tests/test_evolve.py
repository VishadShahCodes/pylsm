"""The search tools: rejecting unsafe code, and a simulator that matches the real engine."""

import json
import random
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from evolve.baselines import BASELINES, min_overlap, paced  # noqa: E402
from evolve.sandbox import Rejected, check, compile_policy  # noqa: E402
from evolve.search import SEED, extract, nudge  # noqa: E402
from evolve.simulator import Shape, Simulator, merge  # noqa: E402
from pylsm import DB  # noqa: E402
from pylsm.compaction import evolved, leveled  # noqa: E402

BODY = "def pick(levels, limits, state):\n    "


@pytest.mark.parametrize(
    "code",
    [
        "import os\n" + BODY + "return None",
        BODY + "return ().__class__.__bases__",
        BODY + "return open('x')",
        BODY + "return '{0.a}'.format(state)",
        BODY + "return __import__('os')",
        "print(1)\n" + BODY + "return None",
        "x = 1",
        "def pick(:",
    ],
)
def test_unsafe_code_never_runs(code):
    with pytest.raises((Rejected, NameError)):
        compile_policy(code)([], [], {})


def test_ordinary_policies_are_accepted():
    assert compile_policy(SEED)([[], []], [4, 1], {}) is None
    check(BODY + "return min(range(3), key=lambda i: math.log(i + 1)), [0]")


def test_extract_takes_the_last_policy_and_ignores_math_import():
    answer = "Idea\n```python\nimport math\ndef pick(a, b, c):\n    return None\n```\nDone"
    assert extract(answer) == "def pick(a, b, c):\n    return None\n"
    with pytest.raises(Rejected):
        extract("no code here")


def test_nudge_changes_numbers_only():
    rng = random.Random(1)
    code = BODY + "return (1, [0]) if len(levels) > 7 else None"
    changed = {nudge(code, rng) for _ in range(30)}
    assert len(changed) > 2
    assert all(c.replace("\n", "").startswith("def pick") and "(1, [0])" in c for c in changed)


def test_merge_matches_numpy_unique():
    rng = np.random.default_rng(0)
    runs = [np.unique(rng.integers(0, 500, 200)) for _ in range(5)]
    assert np.array_equal(merge(runs), np.unique(np.concatenate(runs)))


def test_every_baseline_keeps_all_keys_in_the_simulator():
    keys = np.random.default_rng(2).integers(0, 20_000, 60_000)
    shape = Shape(memtable=1000, file=500, level1=2500, ratio=5)
    for policy in BASELINES.values():
        sim = Simulator(policy, shape)
        sim.write(keys)
        stored = np.unique(np.concatenate([f.keys for level in sim.levels for f in level]))
        assert np.array_equal(stored, np.unique(keys))
        for level in sim.levels[1:]:
            assert all(a.max < b.min for a, b in zip(level, level[1:], strict=False))


def test_readable_version_decides_exactly_like_the_program_the_search_found():
    results = Path(__file__).parent.parent / "evolve" / "results.json"
    found = compile_policy(json.loads(results.read_text(encoding="utf-8"))["evolved with the model"]["code"])
    memory: dict = {}

    def both(levels, limits, state):
        a, b = evolved(levels, limits, state), found(levels, limits, memory)
        assert (a and (a[0], list(a[1]))) == (b and (b[0], list(b[1])))
        return a

    rng = np.random.default_rng(11)
    for keys in (rng.integers(0, 60_000, 90_000), np.arange(60_000), rng.zipf(1.2, 60_000) % 50_000):
        memory.clear()
        sim = Simulator(both, Shape(memtable=1000, file=500, level1=2500, ratio=6))
        sim.write(keys)
        assert len(sim.pauses) >= 60


@pytest.mark.parametrize(
    "policy", [leveled, min_overlap, paced, evolved], ids=["leveled", "min_overlap", "paced", "evolved"]
)
def test_simulator_agrees_with_the_real_engine(tmp_path, policy):
    """Same writes, same policy: total rewriting should come out nearly the same."""
    value, n = b"v" * 100, 40_000
    entry = 9 + 16 + 100 + 5  # header, key, value, offset and checksum
    shape = Shape(memtable=1000, file=500, level1=2500, ratio=5)
    keys = np.random.default_rng(4).integers(0, 15_000, n)
    options = {
        "memtable_bytes": 1_000_000_000,  # flushed by hand below, to match the simulator exactly
        "target_file_bytes": shape.file * entry,
        "level1_bytes": shape.level1 * entry,
        "level_size_ratio": shape.ratio,
        "compaction_policy": policy,
    }
    sim = Simulator(policy, shape)
    sim.write(keys)
    with DB(tmp_path, **options) as db:
        for i, k in enumerate(keys.tolist(), 1):
            db.put(b"%016d" % k, value)
            if i % shape.memtable == 0:
                db.flush()
        on_disk = entry + 2  # plus index and bloom filter
        rewritten = db.stats()["table_bytes_written"] / on_disk
        real_levels = [sum(t.count for t in level) for level in db._levels[:5]]
    sim_levels = [sum(len(f.keys) for f in level) for level in sim.levels[:5]]
    assert rewritten == pytest.approx(sim.written, rel=0.05)
    assert real_levels == pytest.approx(sim_levels, abs=2 * shape.file)
