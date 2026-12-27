"""Compaction policies: which files to merge next.

A policy is a function ``pick(levels, limits, state)``:

    levels[i]   files in level i. In level 0 the newest comes first and files may overlap.
                Deeper levels are sorted by key and never overlap.
    limits[0]   number of level-0 files that should trigger a compaction
    limits[i]   size limit of level i in bytes; the last level has no limit
    state       a dict the policy may use to remember things between calls
    returns     None to stop, or (level, [file indexes]) to merge those files one level down

A policy only chooses. The engine works out which other files must join the merge for reads
to stay correct, so a poor policy can make the database slow but cannot make it wrong.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class FileView:
    size: int  # bytes
    overlap: int  # bytes in the next level that would be rewritten along with this file
    age: int  # 1 for the table written last, 2 for the one before it, and so on
    min: object  # smallest key; keys can be compared with each other
    max: object  # largest key


Choice = tuple[int, Sequence[int]] | None
Policy = Callable[[list[list[FileView]], list[float], dict], Choice]


def leveled(levels: list[list[FileView]], limits: list[float], state: dict) -> Choice:
    """PyLSM's default. Merge all of L0 at the trigger, then go round-robin through each full level."""
    if len(levels[0]) >= limits[0]:
        return 0, range(len(levels[0]))
    for level in range(1, len(levels) - 1):
        files = levels[level]
        if sum(f.size for f in files) > limits[level]:
            last = state.get(level)
            i = next((i for i, f in enumerate(files) if last is None or f.min > last), 0)
            state[level] = files[i].max
            return level, [i]
    return None


def evolved(levels: list[list[FileView]], limits: list[float], state: dict) -> Choice:
    """Found by the search in evolve/: spread the work out, so no single write waits for a long cascade.

    Each flush starts a round with an allowance of about six memtables of rewriting. Within a
    round, merge from the fullest level whose cheapest file still fits the allowance.
    This is the winning program from evolve/results.json with its unused lines removed;
    tests/test_evolve.py checks that both make the same decisions.
    """
    newest = levels[0]
    if newest and newest[0].age == 1:  # new data was just flushed, so a new round starts
        state["spent"] = 0
        state["unit"] = max(f.size for f in newest)
    spent, unit = state.get("spent", 0), state.get("unit", 1)
    allowance = 6 * unit + max(0, unit - spent)

    if len(newest) >= limits[0]:
        cost = sum(f.size for f in newest) + max(f.overlap for f in newest)
        if spent == 0 or spent + cost <= allowance:
            state["spent"] = spent + cost
            return 0, range(len(newest))

    fullest, choice, cost = 0.605, None, 0  # start well before a level is full
    for level in range(1, len(levels) - 1):
        files = levels[level]
        full = sum(f.size for f in files) / limits[level]
        if files and full > fullest:
            i = min(range(len(files)), key=lambda i: (files[i].overlap / files[i].size, files[i].age))
            price = files[i].size + files[i].overlap
            if spent + price <= allowance or full > 2:
                fullest, choice, cost = full, (level, [i]), price
    if choice and (spent + cost <= allowance or fullest > 3):
        state["spent"] = spent + cost
        return choice
    return None
