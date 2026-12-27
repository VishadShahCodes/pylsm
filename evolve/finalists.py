"""Pick the winner on validation workloads, then report it once on the held-out ones.

    python -m evolve.finalists

Writes all numbers, and the code of the finalists, to evolve/results.json.
"""

import json
from pathlib import Path

from .baselines import BASELINES
from .sandbox import Judge, Rejected, compile_policy
from .scoring import evaluate

HERE = Path(__file__).parent
TOP = 15


def best_of(name: str, judge: Judge, seed: int | str = "*") -> dict | None:
    """The best policy of one kind of run ("model" or "control"), chosen on validation."""
    rows = [
        {**json.loads(line), "run": f.stem}
        for f in sorted((HERE / "runs").glob(f"paced_{name}_{seed}.jsonl"))
        for line in f.read_text(encoding="utf-8").splitlines()
    ]
    rows = [r for r in rows if "score" in r and (r["round"] > 0 or name == "control")]
    distinct = {round(r["score"], 6): r for r in sorted(rows, key=lambda r: -r["round"])}
    best = None
    for r in sorted(distinct.values(), key=lambda r: r["score"])[:TOP]:
        try:
            r["validation"] = judge.score(r["code"], "validation")["score"]
        except Rejected:
            continue
        if best is None or r["validation"] < best["validation"]:
            best = r
    return best


def main() -> None:
    judge = Judge(timeout=60)
    found = {
        "paced, numbers tuned (no model)": best_of("control", judge, 0),
        "evolved with the model": best_of("model", judge, 0),
    }
    judge.close()
    out = {}
    policies = {name: (p, None) for name, p in BASELINES.items()}
    policies |= {name: (compile_policy(r["code"]), r) for name, r in found.items() if r}
    for name, (policy, row) in policies.items():
        out[name] = {
            "train": round(evaluate(policy, "train")["score"], 4),
            "validation": round(evaluate(policy, "validation")["score"], 4),
            "held_out": evaluate(policy, "held_out"),
        }
        if row:
            out[name] |= {k: row.get(k) for k in ("run", "round", "idea", "code")}
        print(
            f"{name:36} train {out[name]['train']:.4f}  validation {out[name]['validation']:.4f}"
            f"  held out {out[name]['held_out']['score']:.4f}"
        )
    (HERE / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
