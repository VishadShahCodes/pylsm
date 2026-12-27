"""The search: ask a local language model for a better policy, test it, keep the best, repeat.

    python -m evolve.search --rounds 150        (needs Ollama with qwen3:8b)

This follows the idea behind DeepMind's FunSearch and AlphaEvolve at laptop scale. Every
attempt is saved to evolve/runs/, including the failures.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .baselines import PACED
from .sandbox import Judge, Rejected

RUNS = Path(__file__).parent / "runs"
OLLAMA = "http://127.0.0.1:11434/api/chat"

RULES = """You design compaction policies for an LSM-tree database. Write one Python function:

def pick(levels, limits, state):
    # levels[i]: list of files in level i. Each file f has
    #   f.size     bytes
    #   f.overlap  bytes in level i+1 that must be rewritten if f is merged down
    #   f.age      how long ago it was written (bigger = older)
    #   f.min, f.max   smallest and largest key (only compare them, no arithmetic)
    # levels[0] is newest first and its files overlap each other. Other levels are sorted by key.
    # limits[0]: normal number of level-0 files before merging (4). limits[i]: size limit of level i in bytes.
    # Right after new data arrives, levels[0][0].age == 1. After any merge it is larger. So
    # age == 1 tells you a new round has started, for example to reset a work counter in state.
    # state: a dict you can use to remember things between calls.
    # Return None to stop, or (level, [indexes]) to merge those files into level+1.
    # The last level cannot be merged.

After each flush of new data, pick is called again and again until it returns None.
Costs, all lower is better (weight): write_amp = total bytes rewritten (0.4), worst_pause = most work done
between two flushes (0.3), read_checks = files checked per read, so extra level-0 files hurt (0.2),
space_amp (0.1). If level 0 reaches 16 files the default policy is forced to run.
The score is relative to the default policy: 1.0 is equal, lower is better.

Only plain Python: no imports, no classes, no try, no f-strings. math.log and math.sqrt are available.
Useful builtins like min, max, sum, sorted, len, range and enumerate are available."""

IDEAS = [
    "Make the amount of work per round depend on how far behind the levels are.",
    "Decide when to merge level 0 from how much of level 1 it would rewrite.",
    "Merge two or three neighbouring files together when they rewrite the same files below.",
    "A file with little or no overlap can move down almost for free. Use quiet rounds for those.",
    "Let a level go over its limit for a while when every available merge is expensive.",
    "Combine file age and overlap, so files that are still being updated wait.",
    "Treat level 1 differently from deeper levels.",
    "Prepare for the next level-0 merge by making level 1 smaller beforehand.",
    "Carry unused work allowance over to later rounds.",
    "Remove whatever does not help, then improve one thing.",
    "Combine the best idea of each policy into one.",
    "Try a clearly different strategy from policy A.",
]

SEED = """def pick(levels, limits, state):
    if len(levels[0]) >= limits[0]:
        return 0, list(range(len(levels[0])))
    for level in range(1, len(levels) - 1):
        files = levels[level]
        if sum(f.size for f in files) > limits[level]:
            return level, [min(range(len(files)), key=lambda i: files[i].overlap / files[i].size)]
    return None
"""


def describe(entry: dict) -> str:
    rows = [
        f"  {name}: " + ", ".join(f"{k} {v}" for k, v in m.items()) for name, m in entry["workloads"].items()
    ]
    return f"Score {entry['score']:.4f}\n" + "\n".join(rows) + f"\n```python\n{entry['code'].strip()}\n```"


def prompt(parent: dict, other: dict | None, idea: str) -> str:
    text = f"{RULES}\n\nCurrent policy A:\n{describe(parent)}\n"
    if other:
        text += f"\nPolicy B, for ideas:\n{describe(other)}\n"
    return text + (
        f"\nWrite a new policy that scores lower than A. Direction to try: {idea}\n"
        "In one sentence say what you change, then give the complete function in one ```python block."
    )


class Panel:
    """Several judges, so many variations can be scored at the same time."""

    def __init__(self, size: int):
        self.judges = [Judge(timeout=15) for _ in range(size)]
        self.pool = ThreadPoolExecutor(size)
        self.count = 0

    def score(self, code: str) -> dict:
        self.count += 1
        return self.judges[0].score(code)

    def score_many(self, codes: list[str]) -> list[dict | None]:
        def one(judge, code):
            try:
                return judge.score(code)
            except Rejected:
                return None

        self.count += len(codes)
        return list(self.pool.map(one, self.judges, codes))

    def close(self) -> None:
        for j in self.judges:
            j.close()


def nudge(code: str, rng: random.Random) -> str | None:
    """Change one or two of the numbers inside a policy."""
    tree = ast.parse(code)
    numbers = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float) and n.value not in (0, 1)
    ]
    if not numbers:
        return None
    for n in rng.sample(numbers, min(len(numbers), rng.choice([1, 1, 2]))):
        if isinstance(n.value, int):
            n.value = max(1, n.value + rng.choice([-2, -1, 1, 2]))
        else:
            n.value = float(f"{n.value * rng.choice([0.6, 0.8, 0.9, 1.1, 1.25, 1.6]):.3g}")
    return ast.unparse(tree) + "\n"


def tune(entry: dict, panel: Panel, rng: random.Random, batches: int) -> dict:
    """The model finds the idea, this finds the constants."""
    best = entry
    for _ in range(batches):
        codes = [c for c in (nudge(best["code"], rng) for _ in panel.judges) if c]
        if not codes:
            break
        for code, result in zip(codes, panel.score_many(codes), strict=True):
            if result and result["score"] < best["score"] - 1e-6:
                best = {**best, "code": code, **result, "tuned_from": entry["score"]}
    return best


def ask(messages: list[dict], model: str, temperature: float, seed: int) -> str:
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "messages": messages,
        "options": {
            "temperature": temperature,
            "seed": seed,
            "num_ctx": 8192,
            "num_predict": 1300,
        },
    }
    req = urllib.request.Request(OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=240) as r:
        return json.loads(r.read())["message"]["content"]


def extract(answer: str) -> str:
    blocks = [b for b in re.findall(r"```(?:python)?\s*\n(.*?)```", answer, re.S) if "def pick" in b]
    if not blocks:
        raise Rejected("no code block with pick")
    lines = [ln for ln in blocks[-1].splitlines() if not re.match(r"\s*(import|from)\s+math\b", ln)]
    return "\n".join(lines).strip() + "\n"


def propose(row: dict, parent: dict, other: dict | None, args, temperature: float, panel: Panel) -> None:
    """One attempt by the model, with a second chance if the code fails."""
    chat = [{"role": "user", "content": prompt(parent, other, row["idea"])}]
    settings = args.model, temperature, args.seed * 10_000 + row["round"]
    answer = ask(chat, *settings)
    try:
        row["code"] = extract(answer)
        row |= panel.score(row["code"])
    except Rejected as e:
        row["first_error"] = str(e)[:300]
        chat += [
            {"role": "assistant", "content": answer},
            {"role": "user", "content": f"That failed: {e}. Give the complete corrected function."},
        ]
        row["code"] = extract(ask(chat, *settings))
        row |= panel.score(row["code"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--minutes", type=float, default=1e9)
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", choices=["simple", "paced"], default="simple", help="policy to start from")
    ap.add_argument("--no-model", action="store_true", help="control run: only tune numbers")
    ap.add_argument("--judges", type=int, default=8, help="policies to score at the same time")
    args = ap.parse_args()
    RUNS.mkdir(exist_ok=True)
    log = RUNS / f"{args.start}_{'control' if args.no_model else 'model'}_{args.seed}.jsonl"
    rng, panel, began = random.Random(args.seed), Panel(args.judges), time.time()

    # Tune the starting policy first, so later gains have to come from new ideas.
    code = SEED if args.start == "simple" else PACED
    first = {"round": 0, "code": code, **panel.score(code)}
    print(f"start {first['score']:.4f}", flush=True)
    first = tune(first, panel, rng, batches=40)
    best = first["score"]
    print(f"start, tuned {best:.4f}", flush=True)
    # Three separate groups, so one early lucky idea does not take over the whole search.
    groups = [[first] for _ in range(3)]
    with log.open("w", encoding="utf-8") as out:
        out.write(json.dumps(first) + "\n")
        for n in range(1, args.rounds + 1):
            if time.time() - began > args.minutes * 60:
                break
            if n % 30 == 0:  # the weakest group restarts from the best policy found anywhere
                groups.sort(key=lambda g: g[0]["score"])
                groups[-1] = [groups[0][0]]
            group = groups[n % 3]
            parent = group[min(int(rng.expovariate(0.9)), len(group) - 1)]
            others = [e for g in groups for e in g[:4] if e["code"] != parent["code"]]
            row = {"round": n, "group": n % 3, "parent": parent["round"], "idea": rng.choice(IDEAS)}
            other, temperature = rng.choice(others) if others else None, rng.choice([0.6, 0.8, 1.0])
            try:
                if args.no_model:
                    row |= {"idea": None, "code": parent["code"], "score": parent["score"]}
                    row["workloads"] = parent["workloads"]
                else:
                    propose(row, parent, other, args, temperature, panel)
                row["untuned_score"] = row["score"]
                if row["score"] < parent["score"] * 1.08:
                    row = tune(row, panel, rng, batches=12)
                if round(row["score"], 6) not in {round(e["score"], 6) for e in group}:
                    group.append(row)
                    group.sort(key=lambda e: e["score"])
                    del group[12:]
                if row["score"] < best - 1e-6:
                    best = row["score"]
                    print(f"round {n}: {best:.4f}  ({(row['idea'] or 'tuning')[:60]})", flush=True)
            except (Rejected, OSError, KeyError) as e:
                row["error"] = str(e)[:300]
            row |= {"seconds": round(time.time() - began, 1), "scored": panel.count}
            out.write(json.dumps(row) + "\n")
            out.flush()
    panel.close()
    print(f"best {best:.4f}, {time.time() - began:.0f}s, {panel.count} policies scored")


if __name__ == "__main__":
    main()
