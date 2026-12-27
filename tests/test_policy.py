"""The engine must stay correct whatever a compaction policy decides."""

import random

import pytest

from pylsm import DB
from pylsm.compaction import evolved, leveled

SMALL = {
    "memtable_bytes": 2 * 1024,
    "block_size": 256,
    "l0_compaction_trigger": 3,
    "level1_bytes": 8 * 1024,
    "level_size_ratio": 3,
    "target_file_bytes": 2 * 1024,
}


def never(levels, limits, state):
    return None


def nonsense(levels, limits, state):
    """Bad levels and indexes, repeated requests."""
    state["n"] = state.get("n", 0) + 1
    return [(99, [0]), (-1, [0]), (0, [50]), (1, []), (len(levels) - 1, [0]), None][state["n"] % 6]


def newest_l0_only(levels, limits, state):
    """The dangerous one: pushes new data down past older files in L0."""
    return (0, [0]) if len(levels[0]) >= 2 else None


def chaos(seed):
    rng = random.Random(seed)

    def pick(levels, limits, state):
        choices = [i for i in range(len(levels) - 1) if levels[i]]
        if not choices or rng.random() < 0.3:
            return None
        level = rng.choice(choices)
        n = len(levels[level])
        return level, rng.sample(range(n), rng.randint(1, n))

    return pick


@pytest.mark.parametrize(
    "policy",
    [leveled, evolved, never, nonsense, newest_l0_only, chaos(1), chaos(2), chaos(3)],
    ids=lambda p: p.__name__,
)
def test_any_policy_keeps_the_data_correct(tmp_path, policy):
    rng, model = random.Random(7), {}
    options = dict(SMALL, compaction_policy=policy)
    db = DB(tmp_path, **options)
    for step in range(6000):
        key = f"k{rng.randrange(400):04d}".encode()
        if rng.random() < 0.25:
            db.delete(key)
            model.pop(key, None)
        else:
            value = f"{step}-{'x' * rng.randrange(20)}".encode()
            db.put(key, value)
            model[key] = value
        if step % 1500 == 1499:
            assert dict(db.scan()) == model
            assert all(db.get(k) == v for k, v in model.items())
            db.close()
            db = DB(tmp_path, **options)
    assert dict(db.scan()) == model
    for level in db._levels[1:]:
        assert all(a.max_key < b.min_key for a, b in zip(level, level[1:], strict=False))
    db.close()


def test_newest_table_has_age_one_even_after_reopening(tmp_path):
    """Paced policies rely on this to notice that new data has arrived."""
    options = dict(SMALL, compaction_policy=never)
    for _ in range(2):
        with DB(tmp_path, **options) as db:
            for i in range(300):
                db.put(f"k{i:05d}", "v" * 30)
            db.flush()
            ages = [f.age for f in db._views()[0]]
            assert ages[0] == 1 and ages == sorted(ages)


def test_l0_cannot_pile_up_forever(tmp_path):
    with DB(tmp_path, **dict(SMALL, compaction_policy=never)) as db:
        for i in range(8000):
            db.put(f"k{i % 1000:05d}", "v" * 30)
            assert len(db._levels[0]) <= SMALL["l0_compaction_trigger"] * 4


def test_leveled_merges_every_l0_file_at_the_trigger(tmp_path):
    with DB(tmp_path, **SMALL) as db:
        for i in range(5000):
            db.put(f"k{i % 700:05d}", "v" * 30)
        assert len(db._levels[0]) < SMALL["l0_compaction_trigger"]
